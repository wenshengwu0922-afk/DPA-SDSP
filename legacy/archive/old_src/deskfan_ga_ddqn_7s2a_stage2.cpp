#include "ga_ddqn_7s2a_core.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <atomic>
#include <thread>
#include <mutex>
#include <map>
#include <set>

using namespace std;
namespace fs = std::filesystem;

// ============================================================================
//  FINAL 7-state / 2-action Stage-2 tuning
//
//  Architecture is FIXED:
//    states  = {s1..s7} = old {S03,S09,S16,S18,S26,S27,S28}
//    actions = {A1,A2}  = old {a6,a7}
//
//  Stage-1 winner is FROZEN:
//    pc=.9, pm=.5, tour=4, delta_s=1, delta_M=20, ell=3,
//    r_invalid=-.1, dedupe=true
//
//  Stage-2 search space intentionally follows the previous DDQN7 Stage-2 space,
//  so the only major change is the final architecture itself.
//  reward_mode is fixed to ORIGINAL (0), matching the selected T2 candidate.
//
//  Default:
//    151 configs x seeds 1001..1010 x B=20000
// ============================================================================

struct TuneRow {
    string key;
    unsigned seed = 0;
    double F = 0.0;
    int kStar = 0;
    size_t conv = 0;
    size_t decodes = 0;
    int gens = 0;
    double sec = 0.0;
};

static const string PARAM_HDR =
    "pc,pm,tour_k,delta_s,delta_M,ell_max,kappa,r_invalid,gamma,lr,batch,replay,"
    "target_sync,hidden,eps0,eps_min,eps_horizon,p_ls,dedupe,reward_mode";

string paramCols(const Params& p) {
    ostringstream os;
    os << p.pc << ',' << p.pm << ',' << p.tour_k << ','
       << p.delta_s << ',' << p.delta_M << ',' << p.ell_max << ','
       << p.kappa << ',' << p.r_invalid << ','
       << p.gamma << ',' << p.learning_rate << ','
       << p.batch_size << ',' << p.replay_capacity << ','
       << p.target_sync_steps << ',' << p.hidden << ','
       << p.epsilon0 << ',' << p.epsilon_min << ',' << p.epsilon_horizon << ','
       << p.p_ls << ',' << static_cast<int>(p.dedupe) << ','
       << p.reward_mode;
    return os.str();
}

Params stage1Winner(int budget) {
    Params p;

    // Stage-1 rank 1, DP=-0.10
    p.pop_size = 100;
    p.max_decode_calls = budget;

    p.pc = 0.9;
    p.pm = 0.5;
    p.tour_k = 4;

    p.delta_s = 1;
    p.delta_M = 20;
    p.ell_max = 3;

    p.r_invalid = -0.10;
    p.dedupe = true;

    // Defaults below are only an anchor; Stage 2 overwrites DDQN-specific fields.
    p.kappa = 0.10;
    p.gamma = 0.30;
    p.learning_rate = 5e-4;
    p.batch_size = 64;
    p.replay_capacity = 50000;
    p.target_sync_steps = 200;
    p.hidden = 32;
    p.epsilon0 = 0.5;
    p.epsilon_min = 0.20;
    p.epsilon_horizon = 25.0;
    p.p_ls = 0.10;

    p.reward_mode = 0;  // ORIGINAL reward fixed for this Stage-2 rerun
    p.n_actions = 2;    // final architecture

    return p;
}

struct Space7S2A {
    vector<double> eps_horizon {50.0, 100.0, 150.0, 200.0, 300.0};
    vector<double> eps_min     {0.01, 0.02, 0.05, 0.10};
    vector<double> eps0        {0.5, 1.0};
    vector<double> p_ls        {0.25, 0.50, 0.75, 1.00};
    vector<double> lr          {1e-4, 3e-4, 1e-3, 3e-3};
    vector<double> gamma       {0.0, 0.5, 0.9, 0.99};
    vector<int>    target_sync {100, 500, 1000};
    vector<int>    replay      {5000, 20000};
    vector<int>    batch       {32, 64};
    vector<double> kappa       {0.0, 0.1, 0.5};
    vector<int>    hidden      {64, 128};
};

template<class T>
T pick(const vector<T>& v, mt19937& g) {
    uniform_int_distribution<size_t> D(0, v.size() - 1);
    return v[D(g)];
}

vector<Params> buildStage2Grid(int maxConfigs, int budget) {
    const Space7S2A S;
    const Params base = stage1Winner(budget);

    vector<Params> out;
    set<string> keys;

    auto add = [&](Params p) {
        p.max_decode_calls = budget;
        p.n_actions = 2;
        p.reward_mode = 0;
        if (keys.insert(p.key()).second)
            out.push_back(std::move(p));
    };

    // Anchor 0: Stage-1 winner DDQN settings
    add(base);

    // Anchor 1: previous Stage-2 T1
    {
        Params p = base;
        p.gamma = 0.0;
        p.learning_rate = 3e-4;
        p.batch_size = 64;
        p.replay_capacity = 20000;
        p.target_sync_steps = 500;
        p.hidden = 64;
        p.epsilon0 = 1.0;
        p.epsilon_min = 0.01;
        p.epsilon_horizon = 200.0;
        p.p_ls = 1.0;
        p.kappa = 0.10;
        add(p);
    }

    // Anchor 2: previous selected T2 candidate
    {
        Params p = base;
        p.gamma = 0.5;
        p.learning_rate = 3e-3;
        p.batch_size = 64;
        p.replay_capacity = 20000;
        p.target_sync_steps = 1000;
        p.hidden = 128;
        p.epsilon0 = 0.5;
        p.epsilon_min = 0.05;
        p.epsilon_horizon = 100.0;
        p.p_ls = 1.0;
        p.kappa = 0.10;
        add(p);
    }

    // Anchor 3: previous Stage-2 T3
    {
        Params p = base;
        p.gamma = 0.5;
        p.learning_rate = 3e-4;
        p.batch_size = 32;
        p.replay_capacity = 20000;
        p.target_sync_steps = 100;
        p.hidden = 128;
        p.epsilon0 = 0.5;
        p.epsilon_min = 0.02;
        p.epsilon_horizon = 50.0;
        p.p_ls = 1.0;
        p.kappa = 0.10;
        add(p);
    }

    // Deterministic random grid; every rerun constructs the exact same config list.
    mt19937 g(20260930u);
    int guard = 0;
    while (static_cast<int>(out.size()) < maxConfigs && guard++ < maxConfigs * 100) {
        Params p = base;
        p.epsilon_horizon = pick(S.eps_horizon, g);
        p.epsilon_min = pick(S.eps_min, g);
        p.epsilon0 = pick(S.eps0, g);
        p.p_ls = pick(S.p_ls, g);
        p.learning_rate = pick(S.lr, g);
        p.gamma = pick(S.gamma, g);
        p.target_sync_steps = pick(S.target_sync, g);
        p.replay_capacity = static_cast<size_t>(pick(S.replay, g));
        p.batch_size = static_cast<size_t>(pick(S.batch, g));
        p.kappa = pick(S.kappa, g);
        p.hidden = pick(S.hidden, g);
        add(p);
    }

    if (static_cast<int>(out.size()) != maxConfigs)
        throw runtime_error("failed to construct requested number of unique configs");

    return out;
}

vector<string> splitCsv(const string& line) {
    vector<string> f;
    string x;
    stringstream ss(line);
    while (getline(ss, x, ',')) f.push_back(x);
    return f;
}

void ensureHeader(const string& path, const string& header) {
    if (fs::exists(path) && fs::file_size(path) > 0) return;
    ofstream o(path);
    o << header << '\n';
}

map<string, TuneRow> loadExisting(const string& path) {
    map<string, TuneRow> out;
    ifstream in(path);
    if (!in) return out;

    string line;
    getline(in, line);

    while (getline(in, line)) {
        if (line.empty()) continue;
        auto f = splitCsv(line);
        if (f.size() < 8) continue;

        try {
            TuneRow r;
            r.key = f[0];
            r.seed = static_cast<unsigned>(stoul(f[1]));
            r.F = stod(f[2]);
            r.kStar = stoi(f[3]);
            r.conv = static_cast<size_t>(stoull(f[4]));
            r.decodes = static_cast<size_t>(stoull(f[5]));
            r.gens = stoi(f[6]);
            r.sec = stod(f[7]);
            out[r.key + "#" + to_string(r.seed)] = r;
        } catch (...) {
            // Ignore malformed partial line.
        }
    }
    return out;
}

void appendRun(const string& path, const Params& p, const TuneRow& r) {
    ofstream o(path, ios::app);
    o << r.key << ',' << r.seed << ','
      << fixed << setprecision(10) << r.F << ','
      << r.kStar << ',' << r.conv << ',' << r.decodes << ','
      << r.gens << ',' << setprecision(3) << r.sec << ','
      << paramCols(p) << '\n';
}

struct Agg {
    Params p;
    string key;
    int n = 0;
    double mean = 0.0;
    double sd = 0.0;
    double median = 0.0;
    double best = 0.0;
    double worst = 0.0;
    int fail = 0;
    int t1hits = 0;
    int t2hits = 0;
    double meanConv = 0.0;
    double meanTime = 0.0;
};

vector<Agg> aggregateComplete(const vector<Params>& configs,
                              const vector<unsigned>& seeds,
                              const map<string, TuneRow>& rows) {
    vector<Agg> a;

    for (const auto& p : configs) {
        const string key = p.key();
        vector<TuneRow> rr;

        for (unsigned s : seeds) {
            auto it = rows.find(key + "#" + to_string(s));
            if (it != rows.end()) rr.push_back(it->second);
        }

        if (rr.size() != seeds.size()) continue; // rank only complete configs

        vector<double> f;
        f.reserve(rr.size());

        Agg z;
        z.p = p;
        z.key = key;
        z.n = static_cast<int>(rr.size());

        for (const auto& r : rr) {
            f.push_back(r.F);
            z.meanConv += static_cast<double>(r.conv);
            z.meanTime += r.sec;
            if (r.F < 371.0) ++z.fail;
            if (r.F >= 373.0) ++z.t1hits;
            if (r.F >= 373.7) ++z.t2hits;
        }

        z.mean = accumulate(f.begin(), f.end(), 0.0) / f.size();

        double ss = 0.0;
        for (double x : f) ss += (x - z.mean) * (x - z.mean);
        z.sd = f.size() > 1 ? sqrt(ss / (f.size() - 1)) : 0.0;

        sort(f.begin(), f.end());
        z.median = f.size() % 2
            ? f[f.size()/2]
            : 0.5 * (f[f.size()/2 - 1] + f[f.size()/2]);
        z.worst = f.front();
        z.best = f.back();

        z.meanConv /= rr.size();
        z.meanTime /= rr.size();

        a.push_back(std::move(z));
    }

    // Primary ranking = tuning-seed mean.
    // Deterministic tie-breakers: worst descending, SD ascending.
    sort(a.begin(), a.end(), [](const Agg& x, const Agg& y) {
        if (fabs(x.mean - y.mean) > 1e-12) return x.mean > y.mean;
        if (fabs(x.worst - y.worst) > 1e-12) return x.worst > y.worst;
        return x.sd < y.sd;
    });

    return a;
}

void writeRanked(const string& rankedPath,
                 const string& summaryPath,
                 const vector<Agg>& a) {
    const string hdr =
        "Rank,ConfigKey,N,Mean,STD,Median,Best,Worst,FailLT371,T1Hits,T2Hits,"
        "MeanConvCall,MeanTime," + PARAM_HDR;

    ofstream ranked(rankedPath);
    ranked << hdr << '\n';

    ofstream summary(summaryPath);
    summary << hdr << '\n';

    for (size_t i = 0; i < a.size(); ++i) {
        const auto& z = a[i];
        ostringstream row;
        row << (i + 1) << ',' << z.key << ',' << z.n << ','
            << fixed << setprecision(10)
            << z.mean << ',' << z.sd << ',' << z.median << ','
            << z.best << ',' << z.worst << ','
            << z.fail << ',' << z.t1hits << ',' << z.t2hits << ','
            << setprecision(2) << z.meanConv << ','
            << setprecision(3) << z.meanTime << ','
            << paramCols(z.p);

        ranked << row.str() << '\n';
        summary << row.str() << '\n';
    }
}

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    const int maxConfigs = (argc >= 2) ? (std::max)(4, stoi(argv[1])) : 151;
    const int threads = (argc >= 3) ? (std::max)(1, stoi(argv[2])) : 8;
    const int budget = (argc >= 4) ? stoi(argv[3]) : 20000;
    const string outDir = (argc >= 5)
        ? argv[4]
        : "results\\DP_minus010\\tuning_7s2a_stage2";

    vector<unsigned> seeds;
    for (unsigned s = 1001; s <= 1010; ++s) seeds.push_back(s);

    fs::create_directories(outDir);

    const string prefix =
        (fs::path(outDir) / ("gaddqn_7s2a_stage2_B" + to_string(budget))).string();
    const string runsFile = prefix + "_runs.csv";
    const string summaryFile = prefix + "_summary.csv";
    const string rankedFile = prefix + "_ranked.csv";

    ensureHeader(
        runsFile,
        "ConfigKey,Seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec," + PARAM_HDR
    );

    vector<Params> configs = buildStage2Grid(maxConfigs, budget);

    // Build decoder caches before workers.
    (void)fastTables();
    {
        vector<int> v(NP);
        iota(v.begin(), v.end(), 1);
        (void)decodePermutation(v);
    }

    auto stored = loadExisting(runsFile);

    struct Job { int cfg; unsigned seed; };
    vector<Job> jobs;

    for (int c = 0; c < static_cast<int>(configs.size()); ++c) {
        const string key = configs[c].key();
        for (unsigned s : seeds) {
            if (!stored.count(key + "#" + to_string(s)))
                jobs.push_back({c, s});
        }
    }

    cout << "FINAL 7S2A STAGE-2 TUNING\n"
         << "STATE_DIM=7 ACTION_DIM=2\n"
         << "Stage-1 GA winner frozen: pc=.9 pm=.5 tour=4 dedupe=1\n"
         << "Reward=ORIGINAL\n"
         << "Configs=" << configs.size()
         << " Seeds=10 Runs=" << configs.size() * seeds.size()
         << " TODO=" << jobs.size()
         << " NFE=" << budget
         << " Threads=" << threads << '\n'
         << "Output=" << outDir << "\n\n";

    AblationConfig runCfg;
    runCfg.name = "FINAL7S2A";
    runCfg.mask = maskOf(vector<int>(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end()));
    runCfg.ctrl = Control::DDQN;
    runCfg.actions = {OLD_A1_ID, OLD_A2_ID};
    runCfg.logStates = false;

    atomic<size_t> next{0};
    atomic<int> done{0};
    mutex ioMutex;
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            const size_t j = next.fetch_add(1);
            if (j >= jobs.size()) return;

            const Job job = jobs[j];
            const Params p = configs[job.cfg];
            vector<string> dummyLog;

            RunResult rr;
            try {
                rr = runOnce7s2a(p, job.seed, runCfg, dummyLog);
            } catch (const exception& e) {
                lock_guard<mutex> lk(ioMutex);
                cerr << "[ERROR] cfg=" << job.cfg
                     << " seed=" << job.seed
                     << " : " << e.what() << '\n';
                continue;
            }

            TuneRow tr;
            tr.key = p.key();
            tr.seed = job.seed;
            tr.F = rr.best_fitness;
            tr.kStar = rr.best_dec.kStar;
            tr.conv = rr.best_found_call;
            tr.decodes = rr.decode_calls;
            tr.gens = rr.generations;
            tr.sec = rr.time_sec;

            {
                lock_guard<mutex> lk(ioMutex);

                appendRun(runsFile, p, tr); // commit marker for resume
                stored[tr.key + "#" + to_string(tr.seed)] = tr;

                const int d = ++done;
                const double elapsed =
                    chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                const double eta =
                    d > 0 ? elapsed / d * static_cast<double>(jobs.size() - d) : 0.0;

                cout << "cfg=" << setw(3) << job.cfg
                     << " seed=" << tr.seed
                     << " F=" << fixed << setprecision(4) << tr.F
                     << " k*=" << tr.kStar
                     << " [" << d << '/' << jobs.size()
                     << " ETA=" << setprecision(1) << eta / 60.0 << "m]\n"
                     << flush;
            }
        }
    };

    vector<thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    const auto agg = aggregateComplete(configs, seeds, stored);
    writeRanked(rankedFile, summaryFile, agg);

    cout << "\nDONE\n"
         << "Runs   : " << runsFile << '\n'
         << "Ranked : " << rankedFile << '\n';

    if (!agg.empty()) {
        const auto& z = agg.front();
        cout << "\nRANK 1\n"
             << "Mean=" << fixed << setprecision(6) << z.mean
             << " SD=" << z.sd
             << " Worst=" << z.worst << '\n'
             << "gamma=" << z.p.gamma
             << " lr=" << z.p.learning_rate
             << " batch=" << z.p.batch_size
             << " replay=" << z.p.replay_capacity
             << " target_sync=" << z.p.target_sync_steps
             << " hidden=" << z.p.hidden
             << " eps0=" << z.p.epsilon0
             << " eps_min=" << z.p.epsilon_min
             << " eps_horizon=" << z.p.epsilon_horizon
             << " p_ls=" << z.p.p_ls
             << " kappa=" << z.p.kappa << '\n';
    }

    return 0;
}
