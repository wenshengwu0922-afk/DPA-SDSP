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
//  FINAL 7-state / 2-action ablation using FINAL Stage-1R RANK 1.
//
//  This executable reads the selected Rank-1 row from the final Stage-1R
//  ranked CSV, freezes that exact parameter set, then runs all structural
//  ablations. Lines beginning with '#' are ignored so Stage-1R provenance
//  comments are accepted directly.
//
//  2026-10-01 update
//    * seed sets : abl30 (3001-3030, paper ablation), valid10 (2001-2010),
//                  valid20 / valid40 (2001-...) kept
//    * config set: core13 (default) = FULL7 + component family + DROP_S1..7
//                  all             = the original 20 configs (adds ONLY_S1..7)
//    * output prefix carries the seed set, so different seed sets never mix
//  Usage
//    final_ablation_7s2a.exe <ranked.csv> [abl30|abl30b] [threads=8] [budget=10000] [outDir] [core13|core14|all]
//    core14 = core13 + FULL7 with the other reward_mode (FULL7_NOCLIP when the ranked row uses 1)
//    abl30b = 4001-4030 (fresh seeds for the final ablation)
//    v5final = final ablation of the v5 state set [REL, S28, S05]; run on abl50c (6001-6050; abl30c = first 30)
//    v5dev   = v5 development set (state / reward / rule variants)
//    explore = v4 development set (fixed-ratio sweep, S05/S19 states, FULL5, extreme / novelty reward);
//              run it on development seeds (abl30), confirm the winner later on unseen seeds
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

    // Stage-1R ranked CSV starts with provenance comments beginning with '#'.
    // Find the first non-comment, non-empty line as the CSV header.
    while (getline(in, hline)) {
        if (!hline.empty() && hline[0] != '#') break;
    }
    if (hline.empty())
        throw runtime_error("ranked csv has no header: " + rankedCsv);

    // Find the first non-comment, non-empty data row (Rank 1).
    while (getline(in, line)) {
        if (!line.empty() && line[0] != '#') break;
    }
    if (line.empty())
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

// paper set: FULL7 + component family (5) + state family DROP_S1..7 (7) = 13
vector<AblationConfig> keepCore13(vector<AblationConfig> c) {
    static const set<string> KEEP = {
        "FULL7_DDQN",
        "GA_ONLY", "NO_STATE_DDQN", "RANDOM_50", "A1_ONLY", "A2_ONLY",
        "DROP_S1", "DROP_S2", "DROP_S3", "DROP_S4", "DROP_S5", "DROP_S6", "DROP_S7"};
    c.erase(remove_if(c.begin(), c.end(),
                      [](const AblationConfig& x) { return !KEEP.count(x.name); }), c.end());
    if (c.size() != KEEP.size())
        throw runtime_error("core13: expected 13 configs, got " + to_string(c.size()));
    return c;
}

// v4 development set: fixed-ratio sweep + state variants + reward variants
vector<AblationConfig> buildExploreConfigs(const Params& p) {
    vector<AblationConfig> c;
    const vector<int> A12{OLD_A1_ID, OLD_A2_ID};
    const vector<int> S7(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end());
    auto ddqn = [&](const string& name, vector<int> ids, int rewardMode) {
        AblationConfig cf;
        cf.name = name;
        cf.mask = maskOf(ids);
        cf.ctrl = Control::DDQN;
        cf.actions = A12;
        if (rewardMode != p.reward_mode) { cf.hasParams = true; cf.params = p; cf.params.reward_mode = rewardMode; }
        c.push_back(std::move(cf));
    };
    auto plus = [&](vector<int> v, initializer_list<int> extra) { for (int e : extra) v.push_back(e); return v; };
    const int rm = p.reward_mode;

    ddqn("FULL7_DDQN", S7, rm);
    for (double w : {0.10, 0.20, 0.35, 0.50, 0.65, 0.80}) {       // A2 share of a fixed random mix
        AblationConfig cf;
        const int pct = static_cast<int>(lround(w * 100));
        cf.name = (pct == 50) ? "RANDOM_50" : "RAND_A2_" + to_string(pct);
        cf.mask = maskNone();
        cf.ctrl = Control::RANDOM_OP;
        cf.actions = A12;
        cf.randWeights = {1.0 - w, w};
        c.push_back(std::move(cf));
    }
    ddqn("FULL5_DDQN", {3, 18, 26, 27, 28}, rm);                  // drop s2 (S09), s3 (S16)
    ddqn("FULL7_S05", plus(S7, {5}), rm);                         // + stagnation
    ddqn("FULL7_S19", plus(S7, {19}), rm);                        // + recent gbest progress
    ddqn("FULL7_S05S19", plus(S7, {5, 19}), rm);
    ddqn("FULL5_S05", {3, 18, 26, 27, 28, 5}, rm);
    ddqn("FULL7_EXT", S7, 2);                                     // extreme-value reward
    ddqn("FULL7_NOV", S7, 3);                                     // novelty-doubled reward
    ddqn("FULL7_S05_EXT", plus(S7, {5}), 2);
    return c;
}

string stateLabel(const AblationConfig& cfg) {
    if (cfg.stateSet != 1) return logicalStateSet(cfg.mask);
    string o;
    auto add = [&](const string& t) { if (!o.empty()) o += '+'; o += t; };
    if (cfg.useRel) add("REL");
    if (cfg.mask[28 - 1]) add("S28");
    if (cfg.mask[5 - 1]) add("S05");
    return o.empty() ? "NONE" : o;
}

// v5 development set: compact problem-aware state set [REL, S28, S05]
vector<AblationConfig> buildV5DevConfigs(const Params& p) {
    vector<AblationConfig> c;
    const vector<int> A12{OLD_A1_ID, OLD_A2_ID};
    const vector<int> S7(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end());
    auto v5 = [&](const string& name, bool rel, vector<int> ids, int rewardMode) {
        AblationConfig cf;
        cf.name = name; cf.mask = maskOf(ids); cf.ctrl = Control::DDQN; cf.actions = A12;
        cf.stateSet = 1; cf.useRel = rel;
        if (rewardMode != p.reward_mode) { cf.hasParams = true; cf.params = p; cf.params.reward_mode = rewardMode; }
        c.push_back(std::move(cf));
    };
    { AblationConfig cf; cf.name = "FULL7_DDQN"; cf.mask = maskOf(S7); cf.ctrl = Control::DDQN; cf.actions = A12; c.push_back(cf); }
    v5("V5_REL_S28_S05", true, {28, 5}, p.reward_mode);
    v5("V5_REL_S28",     true, {28},    p.reward_mode);
    v5("V5_REL_S05",     true, {5},     p.reward_mode);
    v5("V5_REL",         true, {},      p.reward_mode);
    v5("V5_S28_S05",     false, {28, 5}, p.reward_mode);
    v5("V5_REL_S28_S05_EXT", true, {28, 5}, 2);
    { AblationConfig cf; cf.name = "RULE_REL"; cf.mask = maskNone(); cf.ctrl = Control::RANDOM_OP; cf.actions = A12; cf.ruleRel = true; c.push_back(cf); }
    for (double w : {0.25, 0.50}) {
        AblationConfig cf; const int pct = static_cast<int>(lround(w * 100));
        cf.name = (pct == 50) ? "RANDOM_50" : "RAND_A2_" + to_string(pct);
        cf.mask = maskNone(); cf.ctrl = Control::RANDOM_OP; cf.actions = A12; cf.randWeights = {1.0 - w, w};
        c.push_back(std::move(cf));
    }
    return c;
}

// v5 final ablation: reference V5_DDQN = DDQN on [REL, S28, S05], clipped reward
vector<AblationConfig> buildV5FinalConfigs(const Params& p) {
    vector<AblationConfig> c;
    const vector<int> A12{OLD_A1_ID, OLD_A2_ID};
    const vector<int> S7(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end());
    auto v5 = [&](const string& name, bool rel, vector<int> ids, int rewardMode) {
        AblationConfig cf;
        cf.name = name; cf.mask = maskOf(ids); cf.ctrl = Control::DDQN; cf.actions = A12;
        cf.stateSet = 1; cf.useRel = rel;
        if (rewardMode != p.reward_mode) { cf.hasParams = true; cf.params = p; cf.params.reward_mode = rewardMode; }
        c.push_back(std::move(cf));
    };
    auto rnd = [&](const string& name, vector<int> acts, vector<double> w, bool rule) {
        AblationConfig cf; cf.name = name; cf.mask = maskNone(); cf.ctrl = Control::RANDOM_OP;
        cf.actions = acts; cf.randWeights = w; cf.ruleRel = rule; c.push_back(std::move(cf));
    };
    v5("V5_DDQN", true, {28, 5}, p.reward_mode);                       // proposed
    // component family
    { AblationConfig cf; cf.name = "GA_ONLY"; cf.mask = maskNone(); cf.ctrl = Control::GA_ONLY; c.push_back(cf); }
    v5("NO_STATE_DDQN", false, {}, p.reward_mode);                     // same 3-D net, all inputs 0
    rnd("RANDOM_50", A12, {0.5, 0.5}, false);
    rnd("RAND_A2_25", A12, {0.75, 0.25}, false);                       // fixed mix with the DDQN's A2 share
    rnd("RULE_REL", A12, {}, true);                                    // expert rule: A2 iff REL = 0
    rnd("A1_ONLY", {OLD_A1_ID}, {}, false);
    rnd("A2_ONLY", {OLD_A2_ID}, {}, false);
    // state family
    v5("V5_NO_REL", false, {28, 5}, p.reward_mode);
    v5("V5_NO_S28", true, {5}, p.reward_mode);
    v5("V5_NO_S05", true, {28}, p.reward_mode);
    // reward family
    v5("V5_NOCLIP", true, {28, 5}, (p.reward_mode == 1) ? 0 : 1);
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
            (cfg.stateSet == 1)
                ? (int)cfg.useRel + (int)cfg.mask[28 - 1] + (int)cfg.mask[5 - 1]
                : static_cast<int>(count(cfg.mask.begin(), cfg.mask.end(), true));

        o << cfg.name << ','
          << controlName(cfg.ctrl) << ','
          << nStates << ','
          << stateLabel(cfg) << ','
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
             << "  final_ablation_7s2a.exe <ranked.csv> [abl30|abl30b|abl30c|abl50c|valid10|valid20|valid40] "
             << "[threads=8] [budget=10000] [outDir] [core13|core14|v5final|v5dev|explore|all]\n";
        return 1;
    }

    const string rankedCsv = argv[1];
    const string seedSet = (argc >= 3) ? argv[2] : "abl30";
    const int threads = (argc >= 4) ? (std::max)(1, stoi(argv[3])) : 8;
    const int budget = (argc >= 5) ? stoi(argv[4]) : 10000;
    const string outDir = (argc >= 6)
        ? argv[5]
        : "results\\DP_minus010\\ablation_7s2a_final";

    const string configSet = (argc >= 7) ? argv[6] : "core13";
    if (configSet != "core13" && configSet != "core14" && configSet != "all" && configSet != "explore" && configSet != "v5dev" && configSet != "v5final") {
        cerr << "config set must be core13, core14, explore, v5dev, v5final or all\n";
        return 1;
    }

    // tuning seeds are 1001-1010; every set below is disjoint from them
    vector<unsigned> seeds;
    if (seedSet == "abl30") {
        for (unsigned s = 3001; s <= 3030; ++s) seeds.push_back(s);
    } else if (seedSet == "abl30b") {
        for (unsigned s = 4001; s <= 4030; ++s) seeds.push_back(s);
    } else if (seedSet == "abl30c") {
        for (unsigned s = 6001; s <= 6030; ++s) seeds.push_back(s);
    } else if (seedSet == "abl50c") {
        for (unsigned s = 6001; s <= 6050; ++s) seeds.push_back(s);
    } else if (seedSet == "valid10") {
        for (unsigned s = 2001; s <= 2010; ++s) seeds.push_back(s);
    } else if (seedSet == "valid20") {
        for (unsigned s = 2001; s <= 2020; ++s) seeds.push_back(s);
    } else if (seedSet == "valid40") {
        for (unsigned s = 2001; s <= 2040; ++s) seeds.push_back(s);
    } else {
        cerr << "seed set must be abl30 / abl30b / abl30c / abl50c / valid10 / valid20 / valid40\n";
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
        (fs::path(outDir) / ("gaddqn_ablation7s2a_" + seedSet + "_" + configSet + "_B"
                              + to_string(budget))).string();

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
    { ofstream o(paramsFile, ios::app); o << "seed_set=" << seedSet << '\n' << "config_set=" << configSet << '\n'; }

    vector<AblationConfig> configs =
        (configSet == "explore") ? buildExploreConfigs(p)
      : (configSet == "v5dev")   ? buildV5DevConfigs(p)
      : (configSet == "v5final") ? buildV5FinalConfigs(p)
      : buildFinalAblationConfigs();
    if (configSet == "core13" || configSet == "core14") {
        try { configs = keepCore13(std::move(configs)); }
        catch (const exception& e) { cerr << "[CONFIG ERROR] " << e.what() << '\n'; return 1; }
    }
    if (configSet == "core14") {
        // reward family: FULL7 with the other reward definition (own Params copy)
        AblationConfig cf;
        cf.mask = maskOf(vector<int>(FINAL_OLD_IDS.begin(), FINAL_OLD_IDS.end()));
        cf.ctrl = Control::DDQN;
        cf.actions = {OLD_A1_ID, OLD_A2_ID};
        cf.hasParams = true;
        cf.params = p;
        cf.params.reward_mode = (p.reward_mode == 1) ? 0 : 1;
        cf.name = (p.reward_mode == 1) ? "FULL7_NOCLIP" : "FULL7_CLIP";
        configs.push_back(std::move(cf));
    }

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

    cout << "FINAL 7S2A STAGE-1R RANK-1 ABLATION\n"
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
         << "reward_mode=" << p.reward_mode << '\n'
         << "SeedSet=" << seedSet << " (" << seeds.front() << "-" << seeds.back() << ")"
         << " ConfigSet=" << configSet << '\n'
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
                r = runOnce7s2a(cfg.hasParams ? cfg.params : p, job.seed, cfg, slog);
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
            s.states = stateLabel(cfg);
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
