#include "ga_ddqn_7s2a_core.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <atomic>
#include <thread>
#include <mutex>
#include <map>

using namespace std;
namespace fs = std::filesystem;

// ============================================================================
//  FINAL 7-state / 2-action ablation using Stage-2 RANK 1.
//
//  This executable refuses to invent parameters:
//  it reads row 1 of gaddqn_7s2a_stage2_B20000_ranked.csv,
//  freezes that exact parameter set, then runs all structural ablations.
// ============================================================================

vector<string> splitCsv(const string& line) {
    vector<string> f;
    string x;
    stringstream ss(line);
    while (getline(ss, x, ',')) f.push_back(x);
    return f;
}

map<string,int> headerIndex(const vector<string>& h) {
    map<string,int> idx;
    for (int i = 0; i < static_cast<int>(h.size()); ++i) idx[h[i]] = i;
    return idx;
}

Params loadRank1(const string& rankedCsv, int budget, string& sourceKey) {
    ifstream in(rankedCsv);
    if (!in) throw runtime_error("cannot open ranked csv: " + rankedCsv);

    string hline, line;
    if (!getline(in, hline) || !getline(in, line))
        throw runtime_error("ranked csv has no data row: " + rankedCsv);

    const auto h = splitCsv(hline);
    const auto f = splitCsv(line);
    const auto I = headerIndex(h);

    auto need = [&](const string& n) -> const string& {
        auto it = I.find(n);
        if (it == I.end() || it->second >= static_cast<int>(f.size()))
            throw runtime_error("ranked csv missing column: " + n);
        return f[it->second];
    };

    if (stoi(need("Rank")) != 1)
        throw runtime_error("first ranked row is not Rank=1");

    if (stoi(need("N")) < 10)
        throw runtime_error("Rank 1 is not based on all 10 tuning seeds");

    Params p;
    sourceKey = need("ConfigKey");

    p.pc = stod(need("pc"));
    p.pm = stod(need("pm"));
    p.tour_k = stoi(need("tour_k"));

    p.delta_s = stoi(need("delta_s"));
    p.delta_M = stoi(need("delta_M"));
    p.ell_max = stoi(need("ell_max"));

    p.kappa = stod(need("kappa"));
    p.r_invalid = stod(need("r_invalid"));
    p.gamma = stod(need("gamma"));
    p.learning_rate = stod(need("lr"));

    p.batch_size = static_cast<size_t>(stoull(need("batch")));
    p.replay_capacity = static_cast<size_t>(stoull(need("replay")));
    p.target_sync_steps = stoi(need("target_sync"));
    p.hidden = stoi(need("hidden"));

    p.epsilon0 = stod(need("eps0"));
    p.epsilon_min = stod(need("eps_min"));
    p.epsilon_horizon = stod(need("eps_horizon"));
    p.p_ls = stod(need("p_ls"));
    p.dedupe = stoi(need("dedupe")) != 0;
    p.reward_mode = stoi(need("reward_mode"));

    p.n_actions = 2;
    p.max_decode_calls = budget;

    return p;
}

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

    addDDQN(
        "FULL7_DDQN",
        maskOf(vector<int>(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end())),
        true
    );
    addDDQN("NO_STATE_DDQN", maskNone());

    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        addDDQN(
            "ONLY_S" + to_string(j + 1),
            maskOf({FINAL_OLD_IDS[j]})
        );
    }

    for (int j = 0; j < FINAL_STATE_DIM; ++j) {
        vector<int> ids;
        for (int k = 0; k < FINAL_STATE_DIM; ++k)
            if (k != j) ids.push_back(FINAL_OLD_IDS[k]);

        addDDQN(
            "DROP_S" + to_string(j + 1),
            maskOf(ids)
        );
    }

    {
        AblationConfig cf;
        cf.name = "A1_ONLY";
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;
        cf.actions = {OLD_A1_ID};
        c.push_back(std::move(cf));
    }

    {
        AblationConfig cf;
        cf.name = "A2_ONLY";
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;
        cf.actions = {OLD_A2_ID};
        c.push_back(std::move(cf));
    }

    {
        AblationConfig cf;
        cf.name = "RANDOM_50";
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;
        cf.actions = A12;
        cf.randWeights = {0.5, 0.5};
        c.push_back(std::move(cf));
    }

    {
        AblationConfig cf;
        cf.name = "GA_ONLY";
        cf.mask = maskNone();
        cf.ctrl = Control::GA_ONLY;
        c.push_back(std::move(cf));
    }

    return c;
}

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
    getline(in, line);

    while (getline(in, line)) {
        if (line.empty()) continue;
        const auto f = splitCsv(line);
        if (f.size() < 11) continue;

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
        } catch (...) {}
    }

    return out;
}

void appendRun(const string& path, const Stored& s, const RunResult& r) {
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

    o << "Config,Control,NStates,States,Actions,N,Mean,STD,Median,Best,Worst,"
         "FailLT371,T1Hits,T2Hits,MeanConvCall,MeanTime\n";

    for (const auto& cfg : configs) {
        vector<const Stored*> rr;

        for (unsigned s : seeds) {
            auto it = all.find(keyOf(cfg.name, s));
            if (it != all.end()) rr.push_back(&it->second);
        }

        if (rr.empty()) continue;

        vector<double> f;
        f.reserve(rr.size());

        double meanConv = 0.0;
        double meanTime = 0.0;
        int fail = 0, t1 = 0, t2 = 0;

        for (auto p : rr) {
            f.push_back(p->F);
            meanConv += static_cast<double>(p->conv);
            meanTime += p->sec;
            if (p->F < 371.0) ++fail;
            if (p->F >= 373.0) ++t1;
            if (p->F >= 373.7) ++t2;
        }

        const double n = static_cast<double>(f.size());
        const double mean = accumulate(f.begin(), f.end(), 0.0) / n;

        double ss = 0.0;
        for (double x : f) ss += (x - mean) * (x - mean);
        const double sd = f.size() > 1 ? sqrt(ss / (n - 1.0)) : 0.0;

        sort(f.begin(), f.end());
        const double med = f.size() % 2
            ? f[f.size()/2]
            : 0.5 * (f[f.size()/2 - 1] + f[f.size()/2]);

        const int nStates =
            static_cast<int>(count(cfg.mask.begin(), cfg.mask.end(), true));

        o << cfg.name << ','
          << controlName(cfg.ctrl) << ','
          << nStates << ','
          << logicalStateSet(cfg.mask) << ','
          << logicalActionSet(cfg) << ','
          << rr.size() << ','
          << fixed << setprecision(10)
          << mean << ',' << sd << ',' << med << ','
          << f.back() << ',' << f.front() << ','
          << fail << ',' << t1 << ',' << t2 << ','
          << setprecision(2) << meanConv / n << ','
          << setprecision(3) << meanTime / n
          << '\n';
    }
}

void writeParamsFile(const string& path,
                     const Params& p,
                     const string& rankedCsv,
                     const string& sourceKey) {
    ofstream o(path);
    o << "SOURCE_RANKED=" << rankedCsv << '\n';
    o << "SOURCE_CONFIG_KEY=" << sourceKey << '\n';
    o << "NETWORK_INPUT_DIM=7\n";
    o << "NETWORK_ACTION_DIM=2\n";
    o << "STATE_MAPPING=s1:S03,s2:S09,s3:S16,s4:S18,s5:S26,s6:S27,s7:S28\n";
    o << "ACTION_MAPPING=A1:oldA6_PathRelink,A2:oldA7_SubassemblyDefer\n";
    o << "pc=" << p.pc << '\n';
    o << "pm=" << p.pm << '\n';
    o << "tour_k=" << p.tour_k << '\n';
    o << "delta_s=" << p.delta_s << '\n';
    o << "delta_M=" << p.delta_M << '\n';
    o << "ell_max=" << p.ell_max << '\n';
    o << "dedupe=" << static_cast<int>(p.dedupe) << '\n';
    o << "gamma=" << p.gamma << '\n';
    o << "lr=" << p.learning_rate << '\n';
    o << "batch=" << p.batch_size << '\n';
    o << "replay=" << p.replay_capacity << '\n';
    o << "target_sync=" << p.target_sync_steps << '\n';
    o << "hidden=" << p.hidden << '\n';
    o << "eps0=" << p.epsilon0 << '\n';
    o << "eps_min=" << p.epsilon_min << '\n';
    o << "eps_horizon=" << p.epsilon_horizon << '\n';
    o << "p_ls=" << p.p_ls << '\n';
    o << "kappa=" << p.kappa << '\n';
    o << "r_invalid=" << p.r_invalid << '\n';
    o << "reward_mode=" << p.reward_mode << '\n';
    o << "budget=" << p.max_decode_calls << '\n';
}

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    if (argc < 2) {
        cerr << "Usage:\n"
             << "  deskfan_ga_ddqn_ablation_7s2a_rank1.exe "
             << "<stage2_ranked.csv> [valid40] [threads=8] [budget=10000] [outDir]\n";
        return 1;
    }

    const string rankedCsv = argv[1];
    const string seedSet = (argc >= 3) ? argv[2] : "valid40";
    const int threads = (argc >= 4) ? (std::max)(1, stoi(argv[3])) : 8;
    const int budget = (argc >= 5) ? stoi(argv[4]) : 10000;
    const string outDir = (argc >= 6)
        ? argv[5]
        : "results\\DP_minus010\\ablation_7s2a_rank1";

    vector<unsigned> seeds;
    if (seedSet == "valid40") {
        for (unsigned s = 2001; s <= 2040; ++s) seeds.push_back(s);
    } else if (seedSet == "valid20") {
        for (unsigned s = 2001; s <= 2020; ++s) seeds.push_back(s);
    } else {
        cerr << "seed set must be valid40 or valid20\n";
        return 1;
    }

    string sourceKey;
    Params p;
    try {
        p = loadRank1(rankedCsv, budget, sourceKey);
    } catch (const exception& e) {
        cerr << "[RANK1 LOAD ERROR] " << e.what() << '\n';
        return 1;
    }

    fs::create_directories(outDir);

    const string prefix =
        (fs::path(outDir) / ("gaddqn_ablation7s2a_rank1_B" + to_string(budget))).string();

    const string runsFile = prefix + "_runs.csv";
    const string summaryFile = prefix + "_summary.csv";
    const string actionsFile = prefix + "_actions.csv";
    const string statelogFile = prefix + "_statelog.csv";
    const string paramsFile = prefix + "_params.txt";

    ensureHeader(
        runsFile,
        "Config,Control,Seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec,"
        "States,Actions,Chromosome,DecodedSeq"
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

    writeParamsFile(paramsFile, p, rankedCsv, sourceKey);

    vector<AblationConfig> configs = buildFinalAblationConfigs();

    (void)fastTables();
    {
        vector<int> v(NP);
        iota(v.begin(), v.end(), 1);
        (void)decodePermutation(v);
    }

    auto stored = loadExistingRuns(runsFile);

    struct Job { int cfg; unsigned seed; };
    vector<Job> jobs;

    for (int c = 0; c < static_cast<int>(configs.size()); ++c) {
        for (unsigned s : seeds) {
            if (!stored.count(keyOf(configs[c].name, s)))
                jobs.push_back({c, s});
        }
    }

    cout << "FINAL 7S2A RANK-1 ABLATION\n"
         << "Rank source=" << rankedCsv << '\n'
         << "Rank1 key=" << sourceKey << '\n'
         << "STATE_DIM=7 ACTION_DIM=2\n"
         << "gamma=" << p.gamma
         << " lr=" << p.learning_rate
         << " batch=" << p.batch_size
         << " replay=" << p.replay_capacity
         << " sync=" << p.target_sync_steps
         << " hidden=" << p.hidden
         << " eps0=" << p.epsilon0
         << " epsMin=" << p.epsilon_min
         << " epsH=" << p.epsilon_horizon
         << " pLS=" << p.p_ls
         << " kappa=" << p.kappa
         << '\n'
         << "Configs=" << configs.size()
         << " Seeds=" << seeds.size()
         << " Runs=" << configs.size() * seeds.size()
         << " TODO=" << jobs.size()
         << " NFE=" << budget
         << " Threads=" << threads << '\n'
         << "Output=" << outDir << "\n\n";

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

                appendActionRows(actionsFile, cfg.name, job.seed, r);
                appendStateLog(statelogFile, slog);
                appendRun(runsFile, s, r);  // resume commit marker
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
                     << " [" << d << '/' << jobs.size()
                     << " ETA=" << setprecision(1) << eta / 60.0 << "m]\n"
                     << flush;
            }
        }
    };

    vector<thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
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
