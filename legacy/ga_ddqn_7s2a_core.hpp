#pragma once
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

// Optional search-status states (v4): appended after s1..s7 only when present in cfg.mask
//   S05 = stagnation (NFE since last gbest improvement / budget)
//   S19 = recent gbest progress ((gbest - gbest 10 generations ago) / |gbest|)
static const array<int, 2> EXTRA_OLD_IDS = {5, 19};

// Reward modes (Params::reward_mode)
//   0 raw      r = dF/|F| (+ kappa if new gbest)
//   1 clip     r = max(0, dF/|F|) (+ kappa)
//   2 extreme  r = max of the last EXT_W clipped rewards of the same action (Fialho et al. extreme-value credit)
//   3 novelty  r = clip, doubled when the accepted candidate has a stop set not present in the parent population
static constexpr int EXT_W = 50;

static constexpr int OLD_A1_ID = 6;  // 1-based in legacy core: phenotype path relinking
static constexpr int OLD_A2_ID = 7;  // 1-based in legacy core: subassembly defer

// Per-decode best-so-far trace (formal runs). nullptr = off; recording only, the search is unchanged.
inline thread_local vector<double>* tl_bestByNfe = nullptr;

// -----------------------------------------------------------------------------
// Convert the legacy 36-feature state pool into the final 7D network input.
// Removed states stay at 0, so every DDQN state-ablation config has exactly the
// same 7D network architecture.
// -----------------------------------------------------------------------------
StateVec packFinal7(const StateVec& legacy, int nA, const GroupMask& mask) {
    StateVec out{};
    out.fill(0.0f);
    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        const int oldId = FINAL_OLD_IDS[j];
        out[j] = legacy[stateOffset(oldId, nA)];
    }
    int k = FINAL_STATE_DIM;                       // extras appended only if switched on
    for (int id : EXTRA_OLD_IDS)
        if (mask[id - 1]) out[k++] = legacy[stateOffset(id, nA)];
    return out;
}

// ---------------- v5 compact state set ----------------
//   slot 0  REL  = |D(x)| / k*(x): share of x's removed (non-hazard) parts that gbest keeps.
//                REL = 0 means A1 (path relinking) has nothing to move and falls back to a swap.
//   slot 1  S28  = stop offset to gbest  0.5 + (k*_x - k*_gbest) / (2 NP)
//   slot 2  S05  = stagnation (NFE since last gbest improvement / budget)
static constexpr int V5_DIM = 3;
inline double relOf(const Individual& x, const Individual* gb) {
    if (!gb || !x.dec.valid || x.dec.kStar <= 0) return 0.0;
    const auto sel = relinkSet(x, gb);
    return static_cast<double>(count(sel.begin(), sel.end(), 1)) / x.dec.kStar;
}
StateVec packV5(const StateVec& legacy, int nA, const AblationConfig& cfg,
                const Individual& x, const Individual* gb) {
    StateVec out{};
    out.fill(0.0f);
    if (cfg.useRel) out[0] = static_cast<float>(relOf(x, gb));
    if (cfg.mask[28 - 1]) out[1] = legacy[stateOffset(28, nA)];
    if (cfg.mask[5 - 1])  out[2] = legacy[stateOffset(5, nA)];
    return out;
}

inline int inputDimOf(const GroupMask& mask) {
    int d = FINAL_STATE_DIM;                       // FULL7 / DROP / NO_STATE keep the original 7-D input
    for (int id : EXTRA_OLD_IDS) if (mask[id - 1]) ++d;
    return d;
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
    for (int id : EXTRA_OLD_IDS) {
        if (!m[id - 1]) continue;
        if (!first) os << '+';
        os << 'S' << setw(2) << setfill('0') << id << setfill(' ');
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
            cfg.stateSet == 1 ? V5_DIM : inputDimOf(cfg.mask),   // v5: 3-D; else 7-D (+ S05/S19)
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
    double traceBest = -numeric_limits<double>::infinity();
    auto evalChr = [&](const vector<int>& chr) {
        Individual x = evaluateChromosome(chr, calls);
        if (tl_bestByNfe) {
            if (x.dec.valid && x.dec.F > traceBest) traceBest = x.dec.F;
            tl_bestByNfe->push_back(traceBest);   // one point per decoder call
        }
        return x;
    };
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
    array<deque<double>, 2> extHist;   // reward_mode 2: recent clipped rewards per network action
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
        Individual x = evalChr(chr);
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

                Individual child = evalChr(k == 0 ? c1 : c2);
                if (!child.dec.valid) continue;

                child.parentBestF = (std::max)(pop[ia].dec.F, pop[ib].dec.F);
                tryUpdateBest(child);

                if (p.dedupe) {
                    if (isDup(child) && budgetLeft()) {
                        vector<int> chr = base;
                        shuffle(chr.begin(), chr.end(), g);
                        Individual imm = evalChr(chr);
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
                    states.push_back(cfg.stateSet == 1
                        ? packV5(legacy, p.n_actions, cfg, child, &gbest)
                        : packFinal7(legacy, p.n_actions, cfg.mask));
                }

                offspring.push_back(std::move(child));
            }
        }

        // ---------------- local operator layer ----------------
        if (cfg.ctrl != Control::GA_ONLY) {
            // stop sets present in the parent population (reward_mode 3)
            unordered_set<uint64_t> popStopSets;
            if (p.reward_mode == 3)
                for (const auto& y : pop) popStopSets.insert(prefixMask(y.dec));
            vector<int> actions(offspring.size(), 0);
            vector<char> greedy(offspring.size(), 0);

            if (useDDQN) {
                actions = ddqn->selectActionsBatch(states, epsilon, g, greedy);
            } else if (cfg.ruleRel) {                  // hand-crafted rule: A2 iff A1 cannot move anything
                for (size_t i = 0; i < offspring.size(); ++i) {
                    const int want = (relOf(offspring[i], &gbest) <= 0.0) ? OLD_A2_ID - 1 : OLD_A1_ID - 1;
                    actions[i] = (actMap.size() > 1 && actMap[1] == want) ? 1 : 0;
                }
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
                    evalChr(applyAction(x, a, p, g, &gbest));

                double reward = p.r_invalid;
                bool improved = false;
                double gain = 0.0;
                ++nApplied;

                if (cand.dec.valid) {
                    gain = (cand.dec.F - Fbefore) / (fabs(Fbefore) + p.xi);
                    if (fabs(cand.dec.F - Fbefore) <= 1e-12) ++nNeutral;

                    cand.parentBestF = x.parentBestF;

                    reward = (cand.dec.F - Fbefore) / (fabs(Fbefore) + p.xi);
                    if (p.reward_mode >= 1 && reward < 0.0) reward = 0.0;
                    improved = (cand.dec.F > Fbefore);

                    if (p.reward_mode == 2) {              // extreme-value credit per action
                        auto& h = extHist[j];
                        h.push_back(reward);
                        if (static_cast<int>(h.size()) > EXT_W) h.pop_front();
                        reward = *max_element(h.begin(), h.end());
                    } else if (p.reward_mode == 3) {       // novelty: new stop set found
                        if (improved && !popStopSets.count(prefixMask(cand.dec))) reward *= 2.0;
                    }

                    if (cand.dec.F > gbestBefore) reward += p.kappa;

                    tryUpdateBest(cand);
                    if (improved) x = std::move(cand);
                }

                opHist.record(a, improved, gain);
                ++r.act_used[dcl][a];
                if (improved) ++r.act_imp[dcl][a];

                if (useDDQN) {
                    const StateVec legacyNs =
                        buildState(x, makeCtx(), cfg.mask, p.xi);
                    const StateVec ns = cfg.stateSet == 1
                        ? packV5(legacyNs, p.n_actions, cfg, x, &gbest)
                        : packFinal7(legacyNs, p.n_actions, cfg.mask);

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
