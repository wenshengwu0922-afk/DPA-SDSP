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
#include <array>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <cmath>

using namespace std;
namespace fs = std::filesystem;

// ============================================================================
//  GA+DDQN (7 states / 2 actions) parameter tuning — two phases
//
//  Phase 1 (p1): GA full factorial, DDQN fixed at initial values
//     pc{0.5..1.0} x pm{0.05,0.1,0.2,0.3,0.5,0.7,0.9} x tour_k{2,3,4,5}
//     x delta_s{1,2,3,5,8} x dedupe{0,1} = 1680 configs
//  Phase 2 (p2): DDQN / kappa / p_ls on an L27(3^13) orthogonal array,
//     GA fixed at Phase-1 Rank 1 (read from p1 ranked csv)
//     11 factors in columns 1,2,5..13; columns 3,4 = gamma x lr interaction
//
//  Common: 7 states (FINAL_OLD_IDS), actions A1/A2, reward_mode from argv (default 0),
//          tuning seeds 1001-1010, NFE budget 10000 (default)
//
//  Usage
//    deskfan_tune_7s2a.exe p1 [threads=8] [budget=10000] [outDir] [reward_mode=0]
//    deskfan_tune_7s2a.exe p2 <p1_ranked.csv> [threads=8] [budget=10000] [outDir] [reward_mode=0]
//    reward_mode 1 = clipped reward max(0, .); output prefix then gets "_rm1"
//  Output (append, resumable by ConfigKey+Seed)
//    <outDir>/tune7s2a_p1_B<budget>_runs.csv   (one row per run)
//    <outDir>/tune7s2a_p2_B<budget>_runs.csv
//    <outDir>/tune7s2a_<phase>_B<budget>_design.csv  (config list; p2 also OA levels)
//  Then: python analyze_tool\analyze_tune_7s2a.py <runs.csv> -> ranked.csv (Rank 1 first), ANOVA report
//  Uses runOnce7s2a() from ga_ddqn_7s2a_core.hpp
//  Table 7 = Phase-1 Rank 1 + Phase-2 Rank 1 with reward_mode 1; Table 9 = Phase-1 ANOVA
// ============================================================================

#ifndef ACT_IDX
#define ACT_IDX(id) ((id) - 1)
#endif

static const double FAIL_F = 371.0, T1_F = 373.0, T2_F = 373.7;

// ---------------------------------------------------------------- utilities
static vector<string> splitCsv(const string& line) {
    vector<string> f; string x; stringstream ss(line);
    while (getline(ss, x, ',')) f.push_back(x);
    return f;
}

// Initial DDQN / improvement-step settings used in Phase 1 (middle levels of Phase 2)
static int g_reward_mode = 0;   // set from the command line

static Params initialParams(int budget) {
    Params p;
    p.pc = 0.7; p.pm = 0.2; p.tour_k = 4;
    p.delta_s = 3; p.delta_M = 20; p.ell_max = 3;      // delta_M / ell_max unused with A1/A2 only
    p.kappa = 0.1; p.r_invalid = -0.1;                  // r_invalid never used (decoder always feasible)
    p.gamma = 0.5; p.learning_rate = 1e-3;
    p.batch_size = 32; p.replay_capacity = 5000; p.target_sync_steps = 500; p.hidden = 64;
    p.epsilon0 = 1.0; p.epsilon_min = 0.05; p.epsilon_horizon = 100.0;
    p.p_ls = 1.0; p.dedupe = true; p.reward_mode = g_reward_mode;
    p.n_actions = 2; p.max_decode_calls = budget;
    return p;
}

// Read Rank-1 row of a ranked csv ('#' lines skipped). Only GA columns are taken.
static Params loadGaFromRank1(const string& path, int budget, string& srcKey) {
    ifstream in(path);
    if (!in) throw runtime_error("cannot open " + path);
    string h, l;
    while (getline(in, h)) if (!h.empty() && h[0] != '#') break;
    while (getline(in, l)) if (!l.empty() && l[0] != '#') break;
    const auto H = splitCsv(h), F = splitCsv(l);
    map<string, int> I; for (int i = 0; i < (int)H.size(); ++i) I[H[i]] = i;
    auto need = [&](const string& n) -> string {
        auto it = I.find(n);
        if (it == I.end() || it->second >= (int)F.size()) throw runtime_error(path + " missing column " + n);
        return F[it->second];
    };
    if (stoi(need("Rank")) != 1) throw runtime_error("first data row is not Rank 1");
    srcKey = need("ConfigKey");
    Params p = initialParams(budget);
    p.pc = stod(need("pc")); p.pm = stod(need("pm")); p.tour_k = stoi(need("tour_k"));
    p.delta_s = stoi(need("delta_s")); p.dedupe = stoi(need("dedupe")) != 0;
    return p;
}

// ---------------------------------------------------------------- designs
struct DesignRow { Params p; int row = 0; array<int, 13> oa{}; };

static vector<DesignRow> buildPhase1(int budget) {
    const vector<double> PC{0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    const vector<double> PM{0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9};
    const vector<int> TK{2, 3, 4, 5};
    const vector<int> DS{1, 2, 3, 5, 8};
    const vector<int> DD{0, 1};
    vector<DesignRow> out;
    int r = 0;
    for (double pc : PC) for (double pm : PM) for (int tk : TK) for (int ds : DS) for (int dd : DD) {
        DesignRow d; d.p = initialParams(budget);
        d.p.pc = pc; d.p.pm = pm; d.p.tour_k = tk; d.p.delta_s = ds; d.p.dedupe = dd != 0;
        d.row = ++r; out.push_back(d);
    }
    return out;
}

// L27(3^13): column j value = a*x1 + b*x2 + c*x3 (mod 3), x = base-3 digits of row index
static const array<array<int, 3>, 13> L27_GEN = {{
    {1,0,0},{0,1,0},{1,1,0},{1,2,0},{0,0,1},{1,0,1},{1,0,2},{0,1,1},{1,1,1},{1,2,2},{0,1,2},{1,2,1},{1,1,2}}};

static array<int, 13> l27Row(int r) {
    const int x1 = r / 9, x2 = (r / 3) % 3, x3 = r % 3;
    array<int, 13> v{};
    for (int j = 0; j < 13; ++j) v[j] = (L27_GEN[j][0] * x1 + L27_GEN[j][1] * x2 + L27_GEN[j][2] * x3) % 3;
    return v;
}

struct Factor { const char* name; int col; array<double, 3> lv; };
// column index is 1-based (Taguchi convention); columns 3 and 4 left for gamma x lr
static const vector<Factor> P2_FACTORS = {
    {"gamma",        1, {0.0, 0.5, 0.9}},
    {"lr",           2, {3e-4, 1e-3, 3e-3}},
    {"eps0",         5, {0.5, 0.75, 1.0}},
    {"eps_min",      6, {0.01, 0.05, 0.10}},
    {"eps_horizon",  7, {50, 100, 200}},
    {"hidden",       8, {32, 64, 128}},
    {"replay",       9, {2000, 5000, 20000}},
    {"target_sync", 10, {100, 500, 1000}},
    {"batch",       11, {16, 32, 64}},
    {"kappa",       12, {0.0, 0.1, 0.5}},
    {"p_ls",        13, {0.5, 0.75, 1.0}},
};

static void setFactor(Params& p, const string& n, double v) {
    if (n == "gamma") p.gamma = v;
    else if (n == "lr") p.learning_rate = v;
    else if (n == "eps0") p.epsilon0 = v;
    else if (n == "eps_min") p.epsilon_min = v;
    else if (n == "eps_horizon") p.epsilon_horizon = v;
    else if (n == "hidden") p.hidden = (int)lround(v);
    else if (n == "replay") p.replay_capacity = (size_t)llround(v);
    else if (n == "target_sync") p.target_sync_steps = (int)lround(v);
    else if (n == "batch") p.batch_size = (size_t)llround(v);
    else if (n == "kappa") p.kappa = v;
    else if (n == "p_ls") p.p_ls = v;
    else throw runtime_error("unknown factor " + n);
}

static vector<DesignRow> buildPhase2(const Params& gaBase) {
    // orthogonality check (every column pair: each of 9 level pairs exactly 3 times)
    for (int i = 0; i < 13; ++i) for (int j = i + 1; j < 13; ++j) {
        int cnt[3][3] = {};
        for (int r = 0; r < 27; ++r) { auto v = l27Row(r); ++cnt[v[i]][v[j]]; }
        for (auto& a : cnt) for (int c : a) if (c != 3) throw runtime_error("L27 not orthogonal");
    }
    vector<DesignRow> out;
    for (int r = 0; r < 27; ++r) {
        DesignRow d; d.p = gaBase; d.row = r + 1; d.oa = l27Row(r);
        for (const auto& f : P2_FACTORS) setFactor(d.p, f.name, f.lv[d.oa[f.col - 1]]);
        out.push_back(d);
    }
    return out;
}

// ---------------------------------------------------------------- csv io
static const string PARAM_HDR =
    "pc,pm,tour_k,delta_s,delta_M,ell_max,kappa,r_invalid,gamma,lr,batch,replay,target_sync,hidden,"
    "eps0,eps_min,eps_horizon,p_ls,dedupe,reward_mode";

static string paramCols(const Params& p) {
    ostringstream os;
    os << p.pc << ',' << p.pm << ',' << p.tour_k << ',' << p.delta_s << ',' << p.delta_M << ',' << p.ell_max << ','
       << p.kappa << ',' << p.r_invalid << ',' << p.gamma << ',' << p.learning_rate << ',' << p.batch_size << ','
       << p.replay_capacity << ',' << p.target_sync_steps << ',' << p.hidden << ',' << p.epsilon0 << ','
       << p.epsilon_min << ',' << p.epsilon_horizon << ',' << p.p_ls << ',' << (int)p.dedupe << ',' << p.reward_mode;
    return os.str();
}

// ConfigKey built here from every tuned field, so Phase 2 rows never collide
// even if Params::key() in the core omits some DDQN fields.
static string tuneKey(const Params& p) {
    ostringstream os;
    os << "pc" << p.pc << "_pm" << p.pm << "_tk" << p.tour_k << "_ds" << p.delta_s << "_dd" << (int)p.dedupe
       << "_ka" << p.kappa << "_g" << p.gamma << "_lr" << p.learning_rate << "_b" << p.batch_size
       << "_rp" << p.replay_capacity << "_ts" << p.target_sync_steps << "_h" << p.hidden
       << "_e0" << p.epsilon0 << "_em" << p.epsilon_min << "_eh" << p.epsilon_horizon
       << "_pls" << p.p_ls << "_rm" << p.reward_mode;
    return os.str();
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    if (argc < 2 || (string(argv[1]) != "p1" && string(argv[1]) != "p2")) {
        cerr << "Usage:\n  deskfan_tune_7s2a.exe p1 [threads=8] [budget=10000] [outDir] [reward_mode=0]\n"
                "  deskfan_tune_7s2a.exe p2 <p1_ranked.csv> [threads=8] [budget=10000] [outDir] [reward_mode=0]\n";
        return 1;
    }
    const string phase = argv[1];
    int a = 2;
    string p1Ranked;
    if (phase == "p2") {
        if (argc < 3) { cerr << "p2 needs the Phase-1 ranked csv\n"; return 1; }
        p1Ranked = argv[a++];
    }
    const int threads = (argc > a) ? (std::max)(1, stoi(argv[a])) : 8; ++a;
    const int budget  = (argc > a) ? stoi(argv[a]) : 10000; ++a;
    const string outDir = (argc > a) ? argv[a] : "results\\DP_minus010\\tune_7s2a"; ++a;
    g_reward_mode = (argc > a) ? stoi(argv[a]) : 0;
    if (g_reward_mode != 0 && g_reward_mode != 1) { cerr << "reward_mode must be 0 or 1\n"; return 1; }

    vector<unsigned> seeds;
    for (unsigned s = 1001; s <= 1010; ++s) seeds.push_back(s);

    vector<DesignRow> design;
    string gaSrc = "initial";
    try {
        if (phase == "p1") design = buildPhase1(budget);
        else {
            string key;
            const Params ga = loadGaFromRank1(p1Ranked, budget, key);
            gaSrc = key;
            design = buildPhase2(ga);
        }
    } catch (const exception& e) { cerr << "[DESIGN ERROR] " << e.what() << '\n'; return 1; }

    // unique keys check (resume relies on ConfigKey)
    { set<string> k; for (auto& d : design) if (!k.insert(tuneKey(d.p)).second) {
        cerr << "[DESIGN ERROR] duplicate ConfigKey " << tuneKey(d.p) << '\n'; return 1; } }

    // final method structure: 7 states, A1/A2, DDQN
    AblationConfig cfg;
    cfg.name = "FULL7_DDQN";
    cfg.mask = maskOf(vector<int>(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end()));
    cfg.ctrl = Control::DDQN;
    cfg.actions = {OLD_A1_ID, OLD_A2_ID};
    cfg.logStates = false;

    fs::create_directories(outDir);
    const string prefix = (fs::path(outDir) / ("tune7s2a_" + phase + "_B" + to_string(budget) + (g_reward_mode ? "_rm1" : ""))).string();
    const string runsFile = prefix + "_runs.csv", designFile = prefix + "_design.csv";

    // design file (overwritten; describes every config)
    {
        ofstream o(designFile);
        o << "# phase=" << phase << " budget=" << budget << " seeds=1001-1010 states=7 actions=A1,A2 reward_mode=" << g_reward_mode << "\n";
        o << "# GA source=" << gaSrc << "\n";
        o << "Row,ConfigKey," << PARAM_HDR;
        if (phase == "p2") for (int j = 1; j <= 13; ++j) o << ",C" << j;
        o << '\n';
        for (auto& d : design) {
            o << d.row << ',' << tuneKey(d.p) << ',' << paramCols(d.p);
            if (phase == "p2") for (int j = 0; j < 13; ++j) o << ',' << d.oa[j] + 1;
            o << '\n';
        }
    }

    // resume
    set<string> doneKeys;
    {
        ifstream in(runsFile); string line;
        if (in && getline(in, line)) {
            while (getline(in, line)) {
                const auto f = splitCsv(line);
                if (f.size() > 3) doneKeys.insert(f[2] + "#" + f[3]);
            }
        }
    }
    if (!fs::exists(runsFile) || fs::file_size(runsFile) == 0) {
        ofstream o(runsFile);
        o << "Phase,Row,ConfigKey,Seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec,Fail,T1Hit,T2Hit,"
             "UsedA1,UsedA2,ActUsedAll," << PARAM_HDR << ",DecodedSeq\n";
    }

    struct Job { size_t d; unsigned seed; };
    vector<Job> jobs;
    for (size_t i = 0; i < design.size(); ++i)
        for (unsigned s : seeds)
            if (!doneKeys.count(tuneKey(design[i].p) + "#" + to_string(s))) jobs.push_back({i, s});

    (void)fastTables();
    { vector<int> v(NP); iota(v.begin(), v.end(), 1); (void)decodePermutation(v); }

    cout << "GA+DDQN 7s2a tuning  phase=" << phase << "  configs=" << design.size()
         << "  seeds=" << seeds.size() << "  runs TODO=" << jobs.size() << "/" << design.size() * seeds.size()
         << "  NFE=" << budget << "  threads=" << threads << "  reward_mode=" << g_reward_mode << "\nGA source: " << gaSrc
         << "\nout: " << runsFile << "\n\n" << flush;

    atomic<size_t> next{0};
    atomic<int> nDone{0}, nErr{0};
    mutex io;
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            const size_t j = next.fetch_add(1);
            if (j >= jobs.size()) return;
            const DesignRow& d = design[jobs[j].d];
            const unsigned seed = jobs[j].seed;
            vector<string> nolog;
            RunResult r;
            try { r = runOnce7s2a(d.p, seed, cfg, nolog); }
            catch (const exception& e) {
                ++nErr;
                lock_guard<mutex> lk(io);
                cerr << "[ERROR] " << tuneKey(d.p) << " seed " << seed << ": " << e.what() << '\n';
                continue;
            }
            // act_used[decile][legacy action, 0-based]; runOnce7s2a stores a = OLD_Ax_ID - 1 (verified)
            vector<long long> tot;
            for (const auto& row : r.act_used) {
                if (tot.size() < std::size(row)) tot.resize(std::size(row), 0);
                for (size_t k = 0; k < std::size(row); ++k) tot[k] += row[k];
            }
            auto at = [&](int k) -> long long { return (k >= 0 && k < (int)tot.size()) ? tot[k] : -1; };
            const long long u1 = at(ACT_IDX(OLD_A1_ID)), u2 = at(ACT_IDX(OLD_A2_ID));
            ostringstream allAct;
            for (size_t k = 0; k < tot.size(); ++k) { if (k) allAct << ' '; allAct << tot[k]; }

            ostringstream seq;
            for (int t = 0; t < (int)r.best_dec.seq.size(); ++t) {
                if (t) seq << ' ';
                seq << r.best_dec.seq[t];
                if (t + 1 == r.best_dec.kStar) seq << '|';
            }
            ostringstream line;
            line << phase << ',' << d.row << ',' << tuneKey(d.p) << ',' << seed << ','
                 << fixed << setprecision(10) << r.best_fitness << ',' << r.best_dec.kStar << ','
                 << r.best_found_call << ',' << r.decode_calls << ',' << r.generations << ','
                 << setprecision(3) << r.time_sec << ','
                 << (r.best_fitness < FAIL_F) << ',' << (r.best_fitness >= T1_F) << ',' << (r.best_fitness >= T2_F) << ','
                 << u1 << ',' << u2 << ',' << allAct.str() << ',';
            line.unsetf(ios::fixed);
            line << paramCols(d.p) << ',' << seq.str() << '\n';

            lock_guard<mutex> lk(io);
            { ofstream o(runsFile, ios::app); o << line.str(); }
            const int k = ++nDone;
            const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            cout << "[" << k << "/" << jobs.size() << "] row " << d.row << " s" << seed
                 << "  F=" << fixed << setprecision(4) << r.best_fitness << " k*=" << r.best_dec.kStar
                 << "  ETA " << setprecision(1) << el / k * (jobs.size() - k) / 60.0 << " min\n" << flush;
            cout.unsetf(ios::fixed);
        }
    };
    vector<thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    // completeness check (balanced design is required for ANOVA)
    map<string, int> have;
    {
        ifstream in(runsFile); string line; getline(in, line);
        set<string> uniq;
        while (getline(in, line)) {
            const auto f = splitCsv(line);
            if (f.size() > 3 && uniq.insert(f[2] + "#" + f[3]).second) ++have[f[2]];
        }
    }
    int missing = 0;
    for (auto& d : design) if (have[tuneKey(d.p)] < (int)seeds.size()) {
        ++missing;
        cerr << "[INCOMPLETE] row " << d.row << " " << tuneKey(d.p) << " runs=" << have[tuneKey(d.p)] << '\n';
    }
    cout << "\nDONE  errors=" << nErr << "  incomplete configs=" << missing
         << "\nruns  : " << runsFile << "\ndesign: " << designFile
         << "\nnext  : python \"analyze tool\\analyze_tune_7s2a.py\" \"" << runsFile << "\"\n";
    return missing ? 2 : 0;
}
