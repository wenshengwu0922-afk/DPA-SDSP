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
//  FINAL 7-state / 2-action Stage-1R refinement
//
//  Input:
//    Rank-1 CSV produced by deskfan_ga_ddqn_7s2a_stage2.cpp
//
//  FIXED from Stage-2 Rank 1:
//    kappa, r_invalid, gamma, lr, batch, replay, target_sync, hidden,
//    eps0, eps_min, eps_horizon, p_ls, reward_mode
//
//  RETUNED here under TRUE 7-state / 2-action architecture:
//    pc, pm, tour_k, delta_s, dedupe
//
//  delta_M / ell_max are not searched because final A1/A2 do not use them
//  except that both can fall back to LocalSwap, whose radius is delta_s.
//
//  Default search = exhaustive discrete grid:
//    pc      : 6
//    pm      : 7
//    tour_k  : 4
//    delta_s : 5
//    dedupe  : 2
//    total   = 1680 configs
//
//  Seeds = 1001..1010, default B = 40000.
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

Params loadStage2Rank1(const string& rankedCsv, int budget, string& sourceKey) {
    ifstream in(rankedCsv);
    if (!in) throw runtime_error("cannot open Stage-2 ranked csv: " + rankedCsv);

    string hline, line;
    if (!getline(in, hline) || !getline(in, line))
        throw runtime_error("Stage-2 ranked csv has no data row");

    const auto h = splitCsv(hline);
    const auto f = splitCsv(line);
    const auto I = headerIndex(h);

    auto need = [&](const string& n) -> const string& {
        auto it = I.find(n);
        if (it == I.end() || it->second >= static_cast<int>(f.size()))
            throw runtime_error("Stage-2 ranked csv missing column: " + n);
        return f[it->second];
    };

    if (stoi(need("Rank")) != 1)
        throw runtime_error("first Stage-2 ranked row is not Rank=1");

    if (stoi(need("N")) < 10)
        throw runtime_error("Stage-2 Rank 1 is not based on all 10 tuning seeds");

    Params p;
    sourceKey = need("ConfigKey");

    // These GA-side fields are only initialization; Stage-1R overwrites them.
    p.pc = stod(need("pc"));
    p.pm = stod(need("pm"));
    p.tour_k = stoi(need("tour_k"));
    p.delta_s = stoi(need("delta_s"));

    // Kept only for key/output compatibility. Final A1/A2 do not use them.
    p.delta_M = stoi(need("delta_M"));
    p.ell_max = stoi(need("ell_max"));

    // Freeze all Stage-2/DDQN fields.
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

vector<Params> buildStage1RGrid(const Params& fixed, const string& mode, int randomN) {
    const vector<double> PC {0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    const vector<double> PM {0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90};
    const vector<int> TOUR {2, 3, 4, 5};
    const vector<int> DS {1, 2, 3, 5, 8};
    const vector<int> DD {0, 1};

    vector<Params> all;
    set<string> keys;

    auto add = [&](Params p) {
        p.n_actions = 2;
        if (keys.insert(p.key()).second) all.push_back(std::move(p));
    };

    for (double pc : PC)
        for (double pm : PM)
            for (int tk : TOUR)
                for (int ds : DS)
                    for (int dd : DD) {
                        Params p = fixed;
                        p.pc = pc;
                        p.pm = pm;
                        p.tour_k = tk;
                        p.delta_s = ds;
                        p.dedupe = (dd != 0);
                        add(std::move(p));
                    }

    if (mode == "full") return all;

    if (mode != "random")
        throw runtime_error("search mode must be full or random");

    // Always include Stage-2 source setting as an anchor, then sample the rest
    // deterministically from the exhaustive candidate set.
    vector<Params> out;
    set<string> used;

    auto put = [&](const Params& p) {
        if (used.insert(p.key()).second) out.push_back(p);
    };

    Params anchor = fixed;
    anchor.n_actions = 2;
    put(anchor);

    mt19937 g(20260930u);
    vector<size_t> idx(all.size());
    iota(idx.begin(), idx.end(), 0);
    shuffle(idx.begin(), idx.end(), g);

    for (size_t k : idx) {
        if (static_cast<int>(out.size()) >= randomN) break;
        put(all[k]);
    }

    return out;
}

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
        } catch (...) {}
    }

    return out;
}

void appendRun(const string& path, const Params& p, const TuneRow& r) {
    ofstream o(path, ios::app);
    o << r.key << ',' << r.seed << ','
      << std::fixed << setprecision(10) << r.F << ','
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

        if (rr.size() != seeds.size()) continue;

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

    sort(a.begin(), a.end(), [](const Agg& x, const Agg& y) {
        if (fabs(x.mean - y.mean) > 1e-12) return x.mean > y.mean;
        if (fabs(x.worst - y.worst) > 1e-12) return x.worst > y.worst;
        return x.sd < y.sd;
    });

    return a;
}

void writeRanked(const string& rankedPath,
                 const string& summaryPath,
                 const vector<Agg>& a,
                 const string& stage2Ranked,
                 const string& stage2Key) {
    const string hdr =
        "Rank,ConfigKey,N,Mean,STD,Median,Best,Worst,FailLT371,T1Hits,T2Hits,"
        "MeanConvCall,MeanTime," + PARAM_HDR;

    ofstream ranked(rankedPath);
    ranked << "#SourceStage2Ranked=" << stage2Ranked << '\n';
    ranked << "#SourceStage2Key=" << stage2Key << '\n';
    ranked << hdr << '\n';

    ofstream summary(summaryPath);
    summary << hdr << '\n';

    for (size_t i = 0; i < a.size(); ++i) {
        const auto& z = a[i];
        ostringstream row;
        row << (i + 1) << ',' << z.key << ',' << z.n << ','
            << std::fixed << setprecision(10)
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

    if (argc < 2) {
        cerr << "Usage:\n"
             << "  deskfan_ga_ddqn_7s2a_stage1R.exe <stage2_ranked.csv> "
             << "[threads=8] [budget=40000] [mode=full|random] [randomN=800] [outDir]\n";
        return 1;
    }

    const string stage2Ranked = argv[1];
    const int threads = (argc >= 3) ? (std::max)(1, stoi(argv[2])) : 8;
    const int budget = (argc >= 4) ? stoi(argv[3]) : 40000;
    const string mode = (argc >= 5) ? argv[4] : "full";
    const int randomN = (argc >= 6) ? (std::max)(1, stoi(argv[5])) : 800;
    const string outDir = (argc >= 7)
        ? argv[6]
        : "results\\DP_minus010\\tuning_7s2a_stage1R";

    string stage2Key;
    Params fixed;

    try {
        fixed = loadStage2Rank1(stage2Ranked, budget, stage2Key);
    } catch (const exception& e) {
        cerr << "[STAGE2 RANK1 LOAD ERROR] " << e.what() << '\n';
        return 1;
    }

    vector<Params> configs;
    try {
        configs = buildStage1RGrid(fixed, mode, randomN);
    } catch (const exception& e) {
        cerr << "[GRID ERROR] " << e.what() << '\n';
        return 1;
    }

    vector<unsigned> seeds;
    for (unsigned s = 1001; s <= 1010; ++s) seeds.push_back(s);

    fs::create_directories(outDir);

    const string prefix =
        (fs::path(outDir) / ("gaddqn_7s2a_stage1R_B" + to_string(budget))).string();
    const string runsFile = prefix + "_runs.csv";
    const string summaryFile = prefix + "_summary.csv";
    const string rankedFile = prefix + "_ranked.csv";

    ensureHeader(
        runsFile,
        "ConfigKey,Seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec," + PARAM_HDR
    );

    // Build decoder caches before worker threads.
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

    cout << "FINAL 7S2A STAGE-1R REFINEMENT\n"
         << "STATE_DIM=7 ACTION_DIM=2\n"
         << "Stage-2 Rank1 source=" << stage2Ranked << '\n'
         << "Stage-2 Rank1 key=" << stage2Key << '\n'
         << "DDQN frozen:"
         << " gamma=" << fixed.gamma
         << " lr=" << fixed.learning_rate
         << " batch=" << fixed.batch_size
         << " replay=" << fixed.replay_capacity
         << " sync=" << fixed.target_sync_steps
         << " hidden=" << fixed.hidden
         << " eps0=" << fixed.epsilon0
         << " epsMin=" << fixed.epsilon_min
         << " epsH=" << fixed.epsilon_horizon
         << " pLS=" << fixed.p_ls
         << " kappa=" << fixed.kappa
         << " rewardMode=" << fixed.reward_mode
         << '\n'
         << "Retuning ONLY: pc, pm, tour_k, delta_s, dedupe\n"
         << "Search=" << mode
         << " Configs=" << configs.size()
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

                appendRun(runsFile, p, tr);
                stored[tr.key + "#" + to_string(tr.seed)] = tr;

                const int d = ++done;
                const double elapsed =
                    chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                const double eta =
                    d > 0 ? elapsed / d * static_cast<double>(jobs.size() - d) : 0.0;

                cout << "cfg=" << setw(4) << job.cfg
                     << " seed=" << tr.seed
                     << " F=" << std::fixed << setprecision(4) << tr.F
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
    writeRanked(rankedFile, summaryFile, agg, stage2Ranked, stage2Key);

    cout << "\nDONE\n"
         << "Runs   : " << runsFile << '\n'
         << "Ranked : " << rankedFile << '\n';

    if (!agg.empty()) {
        const auto& z = agg.front();
        cout << "\nSTAGE-1R RANK 1\n"
             << "Mean=" << std::fixed << setprecision(6) << z.mean
             << " SD=" << z.sd
             << " Worst=" << z.worst << '\n'
             << "pc=" << z.p.pc
             << " pm=" << z.p.pm
             << " tour=" << z.p.tour_k
             << " delta_s=" << z.p.delta_s
             << " dedupe=" << static_cast<int>(z.p.dedupe) << '\n';
    }

    return 0;
}
