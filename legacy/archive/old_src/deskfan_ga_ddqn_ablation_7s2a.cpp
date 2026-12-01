#include "ga_ddqn_core.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <atomic>
#include <thread>
#include <mutex>
#include <map>
#include <set>

// ============================================================================
//  GA+DDQN 7-state / 2-action structural ablation (PRE-RANK)
//
//  Final logical states:
//    s1 = StopCrowding          <- old S03
//    s2 = StopDiversity        <- old S09
//    s3 = StopMargin           <- old S16
//    s4 = ContinuationPenalty  <- old S18
//    s5 = StopAmbiguity        <- old S26
//    s6 = SecondStopPeak       <- old S27
//    s7 = StopOffsetToBest     <- old S28
//
//  Final logical actions:
//    A1 = Phenotype Path Relinking <- old action 6
//    A2 = Subassembly Defer         <- old action 7
//
//  Important:
//    - The DDQN network input is REALLY 7 dimensions here.
//      The legacy 36-state pool is only used as a calculator; the selected
//      seven features are compacted into positions [0..6] before the network.
//    - The DDQN output is 2 actions for FULL7 / state ablations.
//    - This executable does NOT read any *_ranked.csv.
//    - It is intended as the pre-rank structural ablation requested on 2026-09-30.
// ============================================================================

using namespace std;
namespace fs = std::filesystem;

static constexpr int FINAL_STATE_DIM = 7;
static const array<int, FINAL_STATE_DIM> FINAL_OLD_IDS = {3, 9, 16, 18, 26, 27, 28};
static const array<const char*, FINAL_STATE_DIM> FINAL_STATE_NAMES = {
    "s1_StopCrowding",
    "s2_StopDiversity",
    "s3_StopMargin",
    "s4_ContinuationPenalty",
    "s5_StopAmbiguity",
    "s6_SecondStopPeak",
    "s7_StopOffsetToBest"
};

static constexpr int OLD_A1_ID = 6;  // 1-based in legacy core: phenotype path relinking
static constexpr int OLD_A2_ID = 7;  // 1-based in legacy core: subassembly defer

// -----------------------------------------------------------------------------
// Convert the legacy 36-feature state pool into the final 7D network input.
// Removed states stay at 0, so every DDQN state-ablation config has exactly the
// same 7D network architecture.
// -----------------------------------------------------------------------------
StateVec packFinal7(const StateVec& legacy, int nA) {
    StateVec out{};
    out.fill(0.0f);
    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        const int oldId = FINAL_OLD_IDS[j];
        out[j] = legacy[stateOffset(oldId, nA)];
    }
    return out;
}

string logicalStateSet(const GroupMask& m) {
    ostringstream os;
    bool first = true;
    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        if (!m[FINAL_OLD_IDS[j] - 1]) continue;
        if (!first) os << '+';
        os << 's' << (j + 1);
        first = false;
    }
    return first ? "NONE" : os.str();
}

string logicalActionSet(const AblationConfig& cfg) {
    if (cfg.ctrl == Control::GA_ONLY) return "NONE";
    if (cfg.actions.size() == 1) {
        if (cfg.actions[0] == OLD_A1_ID) return "A1";
        if (cfg.actions[0] == OLD_A2_ID) return "A2";
    }
    if (cfg.actions.size() == 2) return "A1+A2";
    return "CUSTOM";
}

inline string state7LogRow(const StateVec& s) {
    ostringstream os;
    os << fixed << setprecision(6);
    for (int j = 0; j < FINAL_STATE_DIM; ++j) os << ',' << s[j];
    return os.str();
}

// -----------------------------------------------------------------------------
// runOnce specialized for the true final architecture:
//   network input = 7
//   action output = cfg action count (2 for proposed, 1 for fixed-action controls)
// -----------------------------------------------------------------------------
RunResult runOnce7s2a(const Params& p0, unsigned seed,
                      const AblationConfig& cfg,
                      vector<string>& stateLog) {
    Params p = p0;

    vector<int> actMap;  // network output index -> legacy action id (0-based)
    if (!cfg.actions.empty()) {
        for (int id : cfg.actions) {
            if (id != OLD_A1_ID && id != OLD_A2_ID)
                throw runtime_error(cfg.name + ": only final A1/A2 are allowed");
            actMap.push_back(id - 1);
        }
    } else {
        actMap = {OLD_A1_ID - 1, OLD_A2_ID - 1};
    }

    p.n_actions = static_cast<int>(actMap.size());
    if (p.n_actions < 1 || p.n_actions > 2)
        throw runtime_error(cfg.name + ": action count must be 1 or 2");

    if (!cfg.randWeights.empty() && cfg.randWeights.size() != actMap.size())
        throw runtime_error(cfg.name + ": randWeights size mismatch");

    const auto tic = chrono::high_resolution_clock::now();
    mt19937 g(seed);
    mt19937 logRng(seed ^ 0x9E3779B9u);
    uniform_real_distribution<double> U(0.0, 1.0);

    const size_t budget = static_cast<size_t>(p.max_decode_calls);
    const bool useDDQN = (cfg.ctrl == Control::DDQN);

    unique_ptr<DDQNAgent> ddqn;
    if (useDDQN) {
        lock_guard<mutex> lk(gTorchInitMutex);
        torch::manual_seed(static_cast<int64_t>(seed));
        ddqn = make_unique<DDQNAgent>(
            FINAL_STATE_DIM,                         // TRUE 7D input
            p.n_actions,                            // 2D output for A1+A2
            torch::Device(torch::kCPU),
            p.replay_capacity,
            p.batch_size,
            cfg.gammaOverride >= 0 ? cfg.gammaOverride : p.gamma,
            p.learning_rate,
            p.target_sync_steps,
            p.normalize_input,
            p.hidden
        );
    }

    RunResult r;
    r.seed = seed;

    size_t calls = 0;
    auto budgetLeft = [&] { return calls < budget; };
    auto progress = [&] {
        return (std::min)(1.0, static_cast<double>(calls) / budget);
    };
    auto decile = [&] {
        return (std::min)(9, static_cast<int>(10.0 * calls / budget));
    };

    vector<int> base(NP);
    iota(base.begin(), base.end(), 1);

    vector<Individual> pop;
    pop.reserve(p.pop_size);

    double gbestF = -numeric_limits<double>::infinity();
    Individual gbest;
    size_t lastImproveCall = 0;

    OperatorHistory opHist;
    opHist.window = p.gain_window;
    double neutralRate = 0.0;

    auto tryUpdateBest = [&](const Individual& x) {
        if (x.dec.F > gbestF) {
            gbestF = x.dec.F;
            gbest = x;
            lastImproveCall = calls;
            r.best_found_call = calls;
            if (!r.nfe_to_t1 && gbestF >= p.target_f1) r.nfe_to_t1 = calls;
            if (!r.nfe_to_t2 && gbestF >= p.target_f2) r.nfe_to_t2 = calls;
        }
    };

    while (static_cast<int>(pop.size()) < p.pop_size && budgetLeft()) {
        vector<int> chr = base;
        shuffle(chr.begin(), chr.end(), g);
        Individual x = evaluateChromosome(chr, calls);
        if (!x.dec.valid) continue;
        tryUpdateBest(x);
        pop.push_back(std::move(x));
    }

    if (static_cast<int>(pop.size()) != p.pop_size)
        throw runtime_error("initial population cannot be generated within budget");

    vector<double> history{gbestF};
    int gen = 0;

    while (budgetLeft()) {
        ++gen;

        const double epsilon = (std::max)(
            p.epsilon_min,
            p.epsilon0 * pow(p.epsilon_eta, p.epsilon_horizon * progress())
        );

        const PopStats ps = calcPopStats(pop);
        const double lookback =
            history[static_cast<size_t>((std::max)(0, static_cast<int>(history.size()) - 10))];

        Individual elite = *max_element(
            pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) {
                return a.dec.F < b.dec.F;
            });

        auto makeCtx = [&]() {
            StateContext ctx;
            ctx.pop = &pop;
            ctx.popStats = &ps;
            ctx.prm = &p;
            ctx.neutralRate = neutralRate;
            ctx.globalBest = &gbest;
            ctx.globalBestF = gbestF;
            ctx.bestLookback = lookback;
            ctx.progress = progress();
            ctx.stagnation = (std::min)(
                1.0, static_cast<double>(calls - lastImproveCall) / budget);
            ctx.opHist = &opHist;
            ctx.actMap = &actMap;
            return ctx;
        };

        // ---------------- GA offspring ----------------
        vector<Individual> offspring;
        vector<StateVec> states;
        offspring.reserve(p.pop_size - 1);
        states.reserve(p.pop_size - 1);

        vector<pair<uint64_t, double>> seen;
        if (p.dedupe) seen.push_back({prefixMask(elite.dec), elite.dec.F});

        auto isDup = [&](const Individual& c) {
            const uint64_t m = prefixMask(c.dec);
            for (const auto& z : seen)
                if (z.first == m && fabs(z.second - c.dec.F) <= 1e-9)
                    return true;
            return false;
        };

        while (static_cast<int>(offspring.size()) < p.pop_size - 1 && budgetLeft()) {
            const int ia = tournamentSelect(pop, g, p.tour_k);
            const int ib = tournamentSelect(pop, g, p.tour_k);

            vector<int> c1 = pop[ia].chromosome;
            vector<int> c2 = pop[ib].chromosome;

            if (U(g) < p.pc) {
                auto ch = orderCrossover(pop[ia].chromosome, pop[ib].chromosome, g);
                c1 = std::move(ch.first);
                c2 = std::move(ch.second);
            }

            if (U(g) < p.pm) singleInsertionMutation(c1, g);
            if (U(g) < p.pm) singleInsertionMutation(c2, g);

            for (int k = 0; k < 2; ++k) {
                if (static_cast<int>(offspring.size()) >= p.pop_size - 1 || !budgetLeft())
                    break;

                Individual child = evaluateChromosome(k == 0 ? c1 : c2, calls);
                if (!child.dec.valid) continue;

                child.parentBestF = (std::max)(pop[ia].dec.F, pop[ib].dec.F);
                tryUpdateBest(child);

                if (p.dedupe) {
                    if (isDup(child) && budgetLeft()) {
                        vector<int> chr = base;
                        shuffle(chr.begin(), chr.end(), g);
                        Individual imm = evaluateChromosome(chr, calls);
                        if (imm.dec.valid) {
                            tryUpdateBest(imm);
                            child = std::move(imm);
                        }
                    }
                    seen.push_back({prefixMask(child.dec), child.dec.F});
                }

                if (useDDQN) {
                    const StateVec legacy =
                        buildState(child, makeCtx(), cfg.mask, p.xi);
                    states.push_back(packFinal7(legacy, p.n_actions));
                }

                offspring.push_back(std::move(child));
            }
        }

        // ---------------- local operator layer ----------------
        if (cfg.ctrl != Control::GA_ONLY) {
            vector<int> actions(offspring.size(), 0);
            vector<char> greedy(offspring.size(), 0);

            if (useDDQN) {
                actions = ddqn->selectActionsBatch(states, epsilon, g, greedy);
            } else if (!cfg.randWeights.empty()) {
                discrete_distribution<int> A(
                    cfg.randWeights.begin(), cfg.randWeights.end());
                for (auto& a : actions) a = A(g);
            } else {
                uniform_int_distribution<int> A(0, p.n_actions - 1);
                for (auto& a : actions) a = A(g);
            }

            int nApplied = 0;
            int nNeutral = 0;

            for (size_t i = 0; i < offspring.size(); ++i) {
                if (!budgetLeft()) break;
                if (p.p_ls < 1.0 && U(g) >= p.p_ls) continue;

                Individual& x = offspring[i];
                const int j = actions[i];     // network output 0/1
                const int a = actMap[j];      // legacy action 5/6
                const int dcl = decile();

                const double Fbefore = x.dec.F;
                const double gbestBefore = gbestF;

                if (useDDQN && cfg.logStates && U(logRng) < p.log_prob) {
                    ostringstream os;
                    const int logicalAction = (a == OLD_A1_ID - 1) ? 1 : 2;
                    os << cfg.name << ',' << seed << ','
                       << fixed << setprecision(4) << progress()
                       << ',' << logicalAction << ',' << static_cast<int>(greedy[i]);
                    os << state7LogRow(states[i]);
                    stateLog.push_back(os.str());
                }

                Individual cand =
                    evaluateChromosome(applyAction(x, a, p, g, &gbest), calls);

                double reward = p.r_invalid;
                bool improved = false;
                double gain = 0.0;
                ++nApplied;

                if (cand.dec.valid) {
                    gain = (cand.dec.F - Fbefore) / (fabs(Fbefore) + p.xi);
                    if (fabs(cand.dec.F - Fbefore) <= 1e-12) ++nNeutral;

                    cand.parentBestF = x.parentBestF;

                    reward = (cand.dec.F - Fbefore) / (fabs(Fbefore) + p.xi);
                    if (p.reward_mode == 1 && reward < 0.0) reward = 0.0;

                    if (cand.dec.F > gbestBefore) reward += p.kappa;

                    improved = (cand.dec.F > Fbefore);
                    tryUpdateBest(cand);
                    if (improved) x = std::move(cand);
                }

                opHist.record(a, improved, gain);
                ++r.act_used[dcl][a];
                if (improved) ++r.act_imp[dcl][a];

                if (useDDQN) {
                    const StateVec legacyNs =
                        buildState(x, makeCtx(), cfg.mask, p.xi);
                    const StateVec ns = packFinal7(legacyNs, p.n_actions);

                    ddqn->remember(states[i], j, static_cast<float>(reward), ns);
                    ddqn->trainOneBatch(g);
                }
            }

            if (nApplied > 0)
                neutralRate = static_cast<double>(nNeutral) / nApplied;
        }

        vector<Individual> next;
        next.reserve(p.pop_size);
        next.push_back(std::move(elite));
        for (auto& x : offspring) next.push_back(std::move(x));
        pop = std::move(next);

        history.push_back(gbestF);
    }

    r.best_fitness = gbestF;
    r.best_chromosome = gbest.chromosome;
    r.best_dec = gbest.dec;
    r.decode_calls = calls;
    r.generations = gen;
    r.time_sec =
        chrono::duration<double>(chrono::high_resolution_clock::now() - tic).count();

    return r;
}

// -----------------------------------------------------------------------------
// 20 requested structural ablation configs
// -----------------------------------------------------------------------------
vector<AblationConfig> buildFinalAblationConfigs() {
    vector<AblationConfig> c;
    const vector<int> A12{OLD_A1_ID, OLD_A2_ID};

    auto addDDQN = [&](const string& name, const GroupMask& mask, bool log = false) {
        AblationConfig cf;
        cf.name = name;
        cf.mask = mask;
        cf.ctrl = Control::DDQN;
        cf.actions = A12;
        cf.logStates = log;
        c.push_back(std::move(cf));
    };

    // 01-02: complete / no state
    addDDQN("FULL7_DDQN", maskOf(vector<int>(
        FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end())), true);
    addDDQN("NO_STATE_DDQN", maskNone());

    // 03-09: single-state
    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        ostringstream n;
        n << "ONLY_S" << (j + 1);
        addDDQN(n.str(), maskOf({FINAL_OLD_IDS[j]}));
    }

    // 10-16: leave-one-out
    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        vector<int> ids;
        for (int k = 0; k < FINAL_STATE_DIM; ++k)
            if (k != j) ids.push_back(FINAL_OLD_IDS[k]);

        ostringstream n;
        n << "DROP_S" << (j + 1);
        addDDQN(n.str(), maskOf(ids));
    }

    // 17: A1 only
    {
        AblationConfig cf;
        cf.name = "A1_ONLY";
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;  // one action => deterministic A1
        cf.actions = {OLD_A1_ID};
        c.push_back(std::move(cf));
    }

    // 18: A2 only
    {
        AblationConfig cf;
        cf.name = "A2_ONLY";
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;  // one action => deterministic A2
        cf.actions = {OLD_A2_ID};
        c.push_back(std::move(cf));
    }

    // 19: random 50/50 A1/A2
    {
        AblationConfig cf;
        cf.name = "RANDOM_50";
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;
        cf.actions = A12;
        cf.randWeights = {0.5, 0.5};
        c.push_back(std::move(cf));
    }

    // 20: GA only
    {
        AblationConfig cf;
        cf.name = "GA_ONLY";
        cf.mask = maskNone();
        cf.ctrl = Control::GA_ONLY;
        c.push_back(std::move(cf));
    }

    return c;
}

// -----------------------------------------------------------------------------
// Fixed PRE-RANK settings currently shown in the latest meeting architecture.
// This executable intentionally does not read ranked CSV.
// -----------------------------------------------------------------------------
Params makePreRankParams(int budget) {
    Params p;

    p.pop_size = 100;
    p.max_decode_calls = budget;

    // GA / operator base
    p.pc = 0.70;
    p.pm = 0.20;
    p.tour_k = 4;
    p.delta_s = 5;
    p.delta_M = 8;
    p.ell_max = 3;
    p.dedupe = true;

    // final DDQN structure
    p.n_actions = 2;
    p.hidden = 64;
    p.learning_rate = 0.003;
    p.gamma = 0.5;
    p.batch_size = 32;
    p.replay_capacity = 5000;
    p.target_sync_steps = 100;
    p.p_ls = 0.75;

    // current epsilon schedule retained for pre-rank structural screening
    p.epsilon0 = 1.0;
    p.epsilon_min = 0.05;
    p.epsilon_horizon = 50.0;

    // meeting architecture: no global-best reward bonus, positive improvement only
    p.kappa = 0.0;
    p.reward_mode = 1;

    // legacy invalid-candidate penalty; A1/A2 usually still decode valid permutations
    p.r_invalid = -0.5;

    return p;
}

// -----------------------------------------------------------------------------
// CSV helpers
// -----------------------------------------------------------------------------
struct Stored {
    string config;
    string control;
    unsigned seed = 0;
    double F = 0.0;
    int kStar = 0;
    size_t conv = 0;
    size_t decodes = 0;
    int gens = 0;
    double sec = 0.0;
    string states;
    string actions;
};

string keyOf(const string& c, unsigned s) {
    return c + "#" + to_string(s);
}

vector<string> splitCsv(const string& line) {
    vector<string> f;
    string x;
    stringstream ss(line);
    while (getline(ss, x, ',')) f.push_back(x);
    return f;
}

string joinInts(const vector<int>& v) {
    ostringstream os;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ' ';
        os << v[i];
    }
    return os.str();
}

void ensureHeader(const string& path, const string& header) {
    if (fs::exists(path) && fs::file_size(path) > 0) return;
    ofstream o(path);
    o << header << '\n';
}

map<string, Stored> loadExistingRuns(const string& path) {
    map<string, Stored> out;
    ifstream in(path);
    if (!in) return out;

    string line;
    getline(in, line); // header

    while (getline(in, line)) {
        if (line.empty()) continue;
        const auto f = splitCsv(line);
        if (f.size() < 12) continue;

        try {
            Stored r;
            r.config = f[0];
            r.control = f[1];
            r.seed = static_cast<unsigned>(stoul(f[2]));
            r.F = stod(f[3]);
            r.kStar = stoi(f[4]);
            r.conv = static_cast<size_t>(stoull(f[5]));
            r.decodes = static_cast<size_t>(stoull(f[6]));
            r.gens = stoi(f[7]);
            r.sec = stod(f[8]);
            r.states = f[9];
            r.actions = f[10];
            out[keyOf(r.config, r.seed)] = r;
        } catch (...) {
            // ignore malformed partial line
        }
    }
    return out;
}

void appendRun(const string& path, const Stored& s,
               const RunResult& r) {
    ofstream o(path, ios::app);
    o << s.config << ','
      << s.control << ','
      << s.seed << ','
      << fixed << setprecision(10) << s.F << ','
      << s.kStar << ','
      << s.conv << ','
      << s.decodes << ','
      << s.gens << ','
      << setprecision(3) << s.sec << ','
      << s.states << ','
      << s.actions << ','
      << joinInts(r.best_chromosome) << ','
      << joinInts(r.best_dec.seq)
      << '\n';
}

void appendActionRows(const string& path, const string& cfg,
                      unsigned seed, const RunResult& r) {
    ofstream o(path, ios::app);
    for (int d = 0; d < 10; ++d) {
        o << cfg << ',' << seed << ',' << d
          << ',' << r.act_used[d][OLD_A1_ID - 1]
          << ',' << r.act_used[d][OLD_A2_ID - 1]
          << ',' << r.act_imp[d][OLD_A1_ID - 1]
          << ',' << r.act_imp[d][OLD_A2_ID - 1]
          << '\n';
    }
}

void appendStateLog(const string& path, const vector<string>& rows) {
    if (rows.empty()) return;
    ofstream o(path, ios::app);
    for (const auto& s : rows) o << s << '\n';
}

void writeSummary(const string& path,
                  const vector<AblationConfig>& configs,
                  const vector<unsigned>& seeds,
                  const map<string, Stored>& all) {
    ofstream o(path);
    o << "Config,Control,NStates,States,Actions,N,Mean,STD,Median,Best,Worst,MeanConvCall,MeanTime\n";

    for (const auto& cfg : configs) {
        vector<const Stored*> rr;
        for (unsigned s : seeds) {
            auto it = all.find(keyOf(cfg.name, s));
            if (it != all.end()) rr.push_back(&it->second);
        }
        if (rr.empty()) continue;

        vector<double> f;
        f.reserve(rr.size());
        double meanConv = 0.0, meanTime = 0.0;
        for (auto p : rr) {
            f.push_back(p->F);
            meanConv += static_cast<double>(p->conv);
            meanTime += p->sec;
        }

        const double n = static_cast<double>(f.size());
        const double mean = accumulate(f.begin(), f.end(), 0.0) / n;

        double ss = 0.0;
        for (double x : f) ss += (x - mean) * (x - mean);
        const double sd = f.size() > 1 ? sqrt(ss / (n - 1.0)) : 0.0;

        sort(f.begin(), f.end());
        const double med = (f.size() % 2)
            ? f[f.size() / 2]
            : 0.5 * (f[f.size() / 2 - 1] + f[f.size() / 2]);

        const int nStates = static_cast<int>(count(cfg.mask.begin(), cfg.mask.end(), true));

        o << cfg.name << ','
          << controlName(cfg.ctrl) << ','
          << nStates << ','
          << logicalStateSet(cfg.mask) << ','
          << logicalActionSet(cfg) << ','
          << rr.size() << ','
          << fixed << setprecision(10)
          << mean << ',' << sd << ',' << med << ','
          << f.back() << ',' << f.front() << ','
          << setprecision(2) << meanConv / n << ','
          << setprecision(3) << meanTime / n
          << '\n';
    }
}

void writeParamsFile(const string& path, const Params& p) {
    ofstream o(path);
    o << "EXPERIMENT=GA_DDQN_7STATE_2ACTION_PRERANK_ABLATION\n";
    o << "NETWORK_INPUT_DIM=7\n";
    o << "NETWORK_ACTION_DIM=2 (FULL7)\n";
    o << "STATE_MAPPING=s1:S03,s2:S09,s3:S16,s4:S18,s5:S26,s6:S27,s7:S28\n";
    o << "ACTION_MAPPING=A1:oldA6_PathRelink,A2:oldA7_SubassemblyDefer\n";
    o << "pop_size=" << p.pop_size << '\n';
    o << "pc=" << p.pc << '\n';
    o << "pm=" << p.pm << '\n';
    o << "tour_k=" << p.tour_k << '\n';
    o << "delta_s=" << p.delta_s << '\n';
    o << "delta_M=" << p.delta_M << '\n';
    o << "ell_max=" << p.ell_max << '\n';
    o << "dedupe=" << static_cast<int>(p.dedupe) << '\n';
    o << "hidden=" << p.hidden << '\n';
    o << "lr=" << p.learning_rate << '\n';
    o << "gamma=" << p.gamma << '\n';
    o << "batch=" << p.batch_size << '\n';
    o << "replay=" << p.replay_capacity << '\n';
    o << "target_sync=" << p.target_sync_steps << '\n';
    o << "eps0=" << p.epsilon0 << '\n';
    o << "eps_min=" << p.epsilon_min << '\n';
    o << "eps_horizon=" << p.epsilon_horizon << '\n';
    o << "p_ls=" << p.p_ls << '\n';
    o << "kappa=" << p.kappa << '\n';
    o << "reward_mode=" << p.reward_mode << '\n';
    o << "r_invalid=" << p.r_invalid << '\n';
    o << "budget=" << p.max_decode_calls << '\n';
}

// -----------------------------------------------------------------------------
// Main
//
// Usage:
//   deskfan_ga_ddqn_ablation_7s2a.exe valid40 8 10000 <output_dir>
//
// Default output:
//   results\DP_minus010\ablation_7s2a_prerank
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    const string seedSet = (argc >= 2) ? argv[1] : "valid40";
    const int threads = (argc >= 3) ? (std::max)(1, stoi(argv[2])) : 8;
    const int budget = (argc >= 4) ? stoi(argv[3]) : 10000;
    const string outDir = (argc >= 5)
        ? argv[4]
        : "results\\DP_minus010\\ablation_7s2a_prerank";

    vector<unsigned> seeds;
    if (seedSet == "valid40") {
        for (unsigned s = 2001; s <= 2040; ++s) seeds.push_back(s);
    } else if (seedSet == "valid20") {
        for (unsigned s = 2001; s <= 2020; ++s) seeds.push_back(s);
    } else if (seedSet == "tune10") {
        for (unsigned s = 1001; s <= 1010; ++s) seeds.push_back(s);
    } else {
        cerr << "seed set must be valid40 / valid20 / tune10\n";
        return 1;
    }

    fs::create_directories(outDir);

    const string prefix =
        (fs::path(outDir) / ("gaddqn_ablation7s2a_B" + to_string(budget))).string();

    const string runsFile = prefix + "_runs.csv";
    const string summaryFile = prefix + "_summary.csv";
    const string actionsFile = prefix + "_actions.csv";
    const string statelogFile = prefix + "_statelog.csv";
    const string paramsFile = prefix + "_params.txt";

    ensureHeader(
        runsFile,
        "Config,Control,Seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec,States,Actions,Chromosome,DecodedSeq"
    );
    ensureHeader(
        actionsFile,
        "Config,Seed,Decile,Used_A1,Used_A2,Improved_A1,Improved_A2"
    );

    {
        ostringstream h;
        h << "Config,Seed,Progress,Action,Greedy";
        for (int j = 0; j < FINAL_STATE_DIM; ++j)
            h << ',' << FINAL_STATE_NAMES[j];
        ensureHeader(statelogFile, h.str());
    }

    Params p = makePreRankParams(budget);
    writeParamsFile(paramsFile, p);

    vector<AblationConfig> configs = buildFinalAblationConfigs();

    // Decoder caches must be built before worker threads.
    (void)fastTables();
    {
        vector<int> v(NP);
        iota(v.begin(), v.end(), 1);
        (void)decodePermutation(v);
    }

    auto stored = loadExistingRuns(runsFile);

    struct Job {
        int cfg = 0;
        unsigned seed = 0;
    };

    vector<Job> jobs;
    for (int c = 0; c < static_cast<int>(configs.size()); ++c) {
        for (unsigned s : seeds) {
            if (!stored.count(keyOf(configs[c].name, s)))
                jobs.push_back({c, s});
        }
    }

    cout << "GA+DDQN FINAL STRUCTURAL ABLATION (PRE-RANK)\n";
    cout << "STATE_DIM=7  ACTION_DIM=2\n";
    cout << "A1=PhenotypePathRelinking(old a6), A2=SubassemblyDefer(old a7)\n";
    cout << "SEEDS=" << seedSet << "(" << seeds.size() << ")"
         << "  CONFIGS=" << configs.size()
         << "  RUNS=" << configs.size() * seeds.size()
         << "  TODO=" << jobs.size()
         << "  NFE=" << budget
         << "  THREADS=" << threads << "\n";
    cout << "OUTPUT=" << outDir << "\n\n";

    for (const auto& cfg : configs) {
        cout << left << setw(18) << cfg.name
             << " states=" << setw(22) << logicalStateSet(cfg.mask)
             << " actions=" << logicalActionSet(cfg)
             << " control=" << controlName(cfg.ctrl)
             << '\n';
    }
    cout << right << flush;

    atomic<size_t> next{0};
    atomic<int> done{0};
    mutex ioMutex;
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            const size_t idx = next.fetch_add(1);
            if (idx >= jobs.size()) return;

            const Job job = jobs[idx];
            const AblationConfig& cfg = configs[job.cfg];

            vector<string> slog;
            RunResult r;

            try {
                r = runOnce7s2a(p, job.seed, cfg, slog);
            } catch (const exception& e) {
                lock_guard<mutex> lk(ioMutex);
                cerr << "[ERROR] " << cfg.name
                     << " seed=" << job.seed
                     << " : " << e.what() << '\n';
                continue;
            }

            Stored s;
            s.config = cfg.name;
            s.control = controlName(cfg.ctrl);
            s.seed = job.seed;
            s.F = r.best_fitness;
            s.kStar = r.best_dec.kStar;
            s.conv = r.best_found_call;
            s.decodes = r.decode_calls;
            s.gens = r.generations;
            s.sec = r.time_sec;
            s.states = logicalStateSet(cfg.mask);
            s.actions = logicalActionSet(cfg);

            {
                lock_guard<mutex> lk(ioMutex);

                // Write auxiliary logs first; runs row last = resume commit marker.
                appendActionRows(actionsFile, cfg.name, job.seed, r);
                appendStateLog(statelogFile, slog);
                appendRun(runsFile, s, r);

                stored[keyOf(cfg.name, job.seed)] = s;

                const int d = ++done;
                const double elapsed =
                    chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                const double eta =
                    d > 0 ? elapsed / d * static_cast<double>(jobs.size() - d) : 0.0;

                cout << left << setw(18) << cfg.name
                     << right << " seed=" << setw(4) << job.seed
                     << " F=" << fixed << setprecision(4) << s.F
                     << " k*=" << setw(2) << s.kStar
                     << " gen=" << setw(4) << s.gens
                     << " time=" << setprecision(1) << s.sec << "s"
                     << " [" << d << '/' << jobs.size()
                     << " ETA=" << setprecision(1) << eta / 60.0 << "m]\n"
                     << flush;
            }
        }
    };

    vector<thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    writeSummary(summaryFile, configs, seeds, stored);

    cout << "\nDONE\n"
         << "Runs   : " << runsFile << '\n'
         << "Summary: " << summaryFile << '\n'
         << "Actions: " << actionsFile << '\n'
         << "StateLog: " << statelogFile << '\n'
         << "Params : " << paramsFile << '\n';

    return 0;
}
