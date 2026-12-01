#include "ga_ddqn_core.hpp"


// cd D:\c++\DDQN_Final_test
// cmake --build build --config Release
// .\build\Release\deskfan_state_ablation_v2.exe confirm valid 8 20000   (確認實驗：第三輪網格前 3 名 vs 隨機，新 seeds 2001–2020)
// .\build\Release\deskfan_state_ablation_v2.exe confirm2 valid40 8 10000 (確認第 2 輪：A6A7_T1/T2/T3 + RANDOM/NO_STATE + 截斷負獎勵，seeds 2001–2040)
// .\build\Release\deskfan_state_ablation_v2.exe confirm3 valid40 8 10000 (確認第 3 輪：以 Stage-2 T2 為中心，拆解 reward / state / gamma / action-set / matched-random；另存到達時間)
// .\build\Release\deskfan_state_ablation_v2.exe stage1f valid40 8 10000  (T2 + {a6,a7} 的 36-state group ablation，輸出 stateabl_group_B10000_*)
// .\build\Release\deskfan_state_ablation_v2.exe formal formal 8 40000     (正式實驗：30 個正式 seeds，提出方法 + 消融，輸出 formal_B40000_*；只跑一次)
// .\build\Release\deskfan_state_ablation_v2.exe action            (動作消融 14 configs)
// .\build\Release\deskfan_state_ablation_v2.exe stage0            (對照組 5 configs)
// .\build\Release\deskfan_state_ablation_v2.exe stage1            (狀態群組消融 17 configs)
// .\build\Release\deskfan_state_ablation_v2.exe loo:S01,S10,S12,S13,S14,S16,S18
// .\build\Release\deskfan_state_ablation_v2.exe final:S01,S12,S13,S16 valid
//   參數 2 = seed 組：tune (1001–1020，預設) | valid (2001–2020，確認用) | valid40 (2001–2040，估失敗率用)
//   參數 3 = 執行緒數（預設 8）
//   參數 4 = NFE 預算（預設 40000）；例：deskfan_state_ablation_v2.exe action tune 8 10000
// ============================================================================
//  Desk Fan SDSP-DPP : GA + DDQN — 狀態設計消融 v2
//
//  和舊版的差異
//   1. 停止條件：NFE = 40000 次解碼（和 QL-PSO / QL-GA / DMACO 相同），不是 100 代
//   2. ε 衰減、S04 搜尋進度、S05 停滯：都改用「預算比例」計算，不再用代數
//   3. Seeds：調參用 1001–1020，確認用 2001–2020；30 個正式 seeds 不拿來做選擇
//   4. 36 個狀態（原 20 + 新增 16）依問題機制分成 7 組（見 GROUPS），以「群組」為單位消融
//   5. 對照組：GA_ONLY / RANDOM_OP / NO_STATE / FULL_GAMMA0
//   6. 輸出 state log（算相關性、看 state→action 對應）與各階段 action 使用率
//   7. 多執行緒；網路初始化用 mutex 保護，確保同一 seed 結果可重現
//   8. 網路輸入線上標準化（RunningNorm），避免值域很窄的狀態被誤判成沒資訊
//   9. 參數用 19 參數網格的第 1 名（見 main 裡的 Params），輸出 stateabl_tuned_B40000_*
// ============================================================================


// 讀網格的 *_ranked.csv（已依 mean 排序）前 k 列 → Params（第三輪網格：n_actions = 7）
vector<Params> loadRankedParams(const string& path, int k) {
    ifstream in(path);
    if (!in) throw runtime_error("讀不到 " + path + "（請先跑 analyze_ga_ddqn_grid.py 產生 ranked.csv）");
    string line; getline(in, line);
    vector<string> hdr; { string c; stringstream ss(line); while (getline(ss, c, ',')) hdr.push_back(c); }
    auto col = [&](const string& n) {
        for (size_t i = 0; i < hdr.size(); ++i) if (hdr[i] == n) return (int)i;
        throw runtime_error(path + " 缺少欄位 " + n);
    };
    const int ipc = col("pc"), ipm = col("pm"), itk = col("tour_k"), ids = col("delta_s"), idM = col("delta_M"),
              il = col("ell_max"), ik = col("kappa"), iri = col("r_invalid"), ig = col("gamma"), ilr = col("lr"),
              ib = col("batch"), irc = col("replay"), its = col("target_sync"), ih = col("hidden"),
              ie0 = col("eps0"), iem = col("eps_min"), ieh = col("eps_horizon"), ipl = col("p_ls"), idd = col("dedupe");
    vector<Params> out;
    while ((int)out.size() < k && getline(in, line)) {
        vector<string> f; string c; stringstream ss(line);
        while (getline(ss, c, ',')) f.push_back(c);
        Params q;
        q.pc = stod(f[ipc]); q.pm = stod(f[ipm]); q.tour_k = stoi(f[itk]);
        q.delta_s = stoi(f[ids]); q.delta_M = stoi(f[idM]); q.ell_max = stoi(f[il]);
        q.kappa = stod(f[ik]); q.r_invalid = stod(f[iri]); q.gamma = stod(f[ig]); q.learning_rate = stod(f[ilr]);
        q.batch_size = (size_t)stoi(f[ib]); q.replay_capacity = (size_t)stoi(f[irc]);
        q.target_sync_steps = stoi(f[its]); q.hidden = stoi(f[ih]);
        q.epsilon0 = stod(f[ie0]); q.epsilon_min = stod(f[iem]); q.epsilon_horizon = stod(f[ieh]);
        q.p_ls = stod(f[ipl]); q.dedupe = stoi(f[idd]) != 0;
        q.n_actions = 7;
        out.push_back(q);
    }
    return out;
}

vector<AblationConfig> buildConfigs(const string& mode) {
    vector<AblationConfig> c;
    const auto full = [&](bool log) { return AblationConfig{"FULL", maskAll(), Control::DDQN, -1.0, log}; };

    if (mode == "confirm") {
        // 確認實驗（新 seeds）：第三輪網格前 3 名 vs 隨機選動作（調過 p_ls）vs 各種拿掉某部分的對照
        const auto top = loadRankedParams("gaddqn_grid3_A7_B20000_FULL_ranked.csv", 3);
        const auto rnd = loadRankedParams("gaddqn_grid3_A7_B20000_RANDOM_ranked.csv", 2);
        auto P = [&](const string& n, Control ct, bool state, const Params& q, vector<int> acts, bool log = false) {
            AblationConfig cf{n, state ? maskAll() : maskNone(), ct, -1.0, log};
            cf.actions = std::move(acts);
            cf.hasParams = true; cf.params = q;
            c.push_back(std::move(cf));
        };
        const vector<int> A7{1, 2, 3, 4, 5, 6, 7};
        c.push_back({"GA_ONLY", maskNone(), Control::GA_ONLY});
        for (size_t i = 0; i < top.size(); ++i) P("FULL_T" + to_string(i + 1), Control::DDQN, true, top[i], A7, i == 0);
        for (size_t i = 0; i < rnd.size(); ++i) {
            ostringstream n; n << "RANDOM_pls" << rnd[i].p_ls;
            P(n.str(), Control::RANDOM_OP, false, rnd[i], A7);
        }
        if (!top.empty()) {
            P("NO_STATE_T1", Control::DDQN, false, top[0], A7);
            P("A6A7_T1", Control::DDQN, true, top[0], {6, 7});
            P("RANDOM_T1pls", Control::RANDOM_OP, false, top[0], A7);   // 同 T1 的 p_ls、隨機選 → 最乾淨的「學習 vs 隨機」
        }
        { AblationConfig cf{"FULL_OLD", maskAll(), Control::DDQN}; cf.actions = A7; c.push_back(cf); }   // 動作消融用的舊參數
    } else if (mode == "confirm2") {
        // 確認實驗第 2 輪：
        //  (1) 把 Stage-2 Top-3 都縮成 {a6,a7}，確認 T1/T2/T3 在相同動作集下誰較穩；
        //  (2) 補 RANDOM / NO_STATE 對照；
        //  (3) 測試截斷負獎勵（reward_mode=1）。
        //  使用 valid40 時為 seeds 2001–2040；分析時應另外檢視新 holdout 2021–2040。
        const auto top = loadRankedParams("gaddqn_grid3_A7_B20000_FULL_ranked.csv", 3);
        if (top.size() < 3)
            throw runtime_error("confirm2 需要 gaddqn_grid3_A7_B20000_FULL_ranked.csv 至少 3 組完整參數");

        auto P = [&](const string& n, Control ct, bool state, const Params& q, vector<int> acts, bool log = false) {
            AblationConfig cf{n, state ? maskAll() : maskNone(), ct, -1.0, log};
            cf.actions = std::move(acts);
            cf.hasParams = true; cf.params = q;
            c.push_back(std::move(cf));
        };

        const vector<int> A7{1, 2, 3, 4, 5, 6, 7}, A67{6, 7};

        const Params& qT1 = top.at(0);
        const Params& qT2 = top.at(1);
        const Params& qT3 = top.at(2);

        Params qT1Clip = qT1;
        qT1Clip.reward_mode = 1;

        // Stage-2 Top-3：相同 full-state、相同 {a6,a7} 動作集，只比較各自調出的 DDQN 參數。
        P("A6A7_T1", Control::DDQN, true, qT1, A67);
        P("A6A7_T2", Control::DDQN, true, qT2, A67);
        P("A6A7_T3", Control::DDQN, true, qT3, A67);

        // 保留 T1 的 7-action 參考，方便與第一輪 confirm 接軌。
        P("FULL_T1", Control::DDQN, true, qT1, A7, true);
        P("RANDOM_T1pls", Control::RANDOM_OP, false, qT1, A7);
        P("NO_STATE_T1", Control::DDQN, false, qT1, A7);

        // a6/a7 對照：只改學習/狀態機制，不改 T1 的其他參數。
        P("RANDOM_A6A7", Control::RANDOM_OP, false, qT1, A67);
        P("NO_STATE_A6A7", Control::DDQN, false, qT1, A67);

        // 截斷負獎勵：只在 T1 上測，避免同時改多個因素。
        P("FULL_T1_CLIP", Control::DDQN, true, qT1Clip, A7, true);
        P("A6A7_T1_CLIP", Control::DDQN, true, qT1Clip, A67);
    } else if (mode == "confirm3") {
        // 確認實驗第 3 輪：以 Stage-2 rank-2 (T2, gamma=0.5) 為中心做乾淨拆解。
        // confirm2 的新 holdout (2021–2040) 顯示 A6A7_T2 與 A6A7_T1_CLIP 幾乎相同，
        // 因此本輪不再以 gamma=0 的 T1 當主候選，而改用仍保留 temporal bootstrapping 的 T2。
        //
        // matched-frequency random：
        //   A6A7_T2 在 confirm2 seeds 2001–2040 的實際 action 使用率
        //   a6 = 89.74%, a7 = 10.26%；在新 holdout 2021–2040 為 a7 = 10.58%。
        //   為避免用過度精細的小數追著 validation 資料配，固定採 90/10 作為 matched control。
        //
        // 本輪同時檢查：
        //   (1) reward clipping 是否有幫助；
        //   (2) state 是否有幫助；
        //   (3) gamma>0 的 temporal term 是否有幫助；
        //   (4) {a6,a7} 是否優於完整 7-action；
        //   (5) DDQN 的「何時用 a7」是否優於相同平均頻率的隨機策略。
        const auto top = loadRankedParams("gaddqn_grid3_A7_B20000_FULL_ranked.csv", 2);
        if (top.size() < 2)
            throw runtime_error("confirm3 需要 gaddqn_grid3_A7_B20000_FULL_ranked.csv 至少 2 組完整參數");

        const Params& qT2 = top.at(1);   // Stage-2 rank-2: gamma=0.5
        Params qT2Clip = qT2;
        qT2Clip.reward_mode = 1;

        const vector<int> A7{1, 2, 3, 4, 5, 6, 7}, A67{6, 7};

        auto P = [&](const string& n, Control ct, bool state, const Params& q, vector<int> acts,
                     bool log = false, double gOver = -1.0, vector<double> w = {}) {
            AblationConfig cf{n, state ? maskAll() : maskNone(), ct, gOver, log};
            cf.actions = std::move(acts);
            cf.hasParams = true;
            cf.params = q;
            cf.randWeights = std::move(w);
            c.push_back(std::move(cf));
        };

        // ---- 主候選：T2 + {a6,a7} ----
        P("A6A7_T2",             Control::DDQN,      true,  qT2,     A67, true);
        P("A6A7_T2_CLIP",        Control::DDQN,      true,  qT2Clip, A67, true);

        // ---- state contribution：其他條件完全相同，只拿掉 state ----
        P("NO_STATE_A6A7_T2",        Control::DDQN,  false, qT2,     A67);
        P("NO_STATE_A6A7_T2_CLIP",   Control::DDQN,  false, qT2Clip, A67);

        // ---- temporal contribution：只把 gamma override 成 0 ----
        P("A6A7_T2_G0",          Control::DDQN,      true,  qT2,     A67, false, 0.0);
        P("A6A7_T2_CLIP_G0",     Control::DDQN,      true,  qT2Clip, A67, false, 0.0);

        // ---- random controls ----
        P("RANDOM_A6A7_50",      Control::RANDOM_OP, false, qT2,     A67);                         // 50/50
        P("RANDOM_A6A7_p10",     Control::RANDOM_OP, false, qT2,     A67, false, -1.0, {0.90, 0.10}); // matched 90/10

        // ---- action-set contribution：相同 T2 參數 / reward，只把 {a6,a7} 換回 a1–a7 ----
        P("FULL_T2",             Control::DDQN,      true,  qT2,     A7);
        P("FULL_T2_CLIP",        Control::DDQN,      true,  qT2Clip, A7);
    } else if (mode == "stage1f") {
        // 第二層：36-state group ablation
        //
        // 固定條件：
        //   - Stage-2 T2 parameters (rank-2, gamma=0.5)
        //   - original reward (reward_mode = 0; no clipping)
        //   - action set = {a6, a7}
        //   - seeds / budget 由命令列決定
        //   - 唯一改變：state mask
        //
        // GROUPS：
        //   HZ = hazardous / hazard-related
        //   DM = damage-related
        //   VR = value / recovery-related
        //   SP = stopping-point-related (S03,S09,S16,S18,S26,S27,S28)
        //   PH = phase-related
        //   SD = search-dynamics-related
        //   OF = operator-feedback-related
        //
        // configs = 18：
        //   FULL36
        //   NO_STATE
        //   ONLY_<group> x 7
        //   DROP_<group> x 7
        //   PROBLEM_ONLY
        //   GENERIC_ONLY
        //
        // 目的：
        //   ONLY_g：單獨使用該群組，相對 NO_STATE 是否帶來資訊
        //   DROP_g：從 FULL36 拿掉該群組，是否破壞穩定性 / 表現
        //   PROBLEM_ONLY vs GENERIC_ONLY：問題特定狀態 vs 泛用搜尋狀態
        const auto top =
            loadRankedParams("gaddqn_grid3_A7_B20000_FULL_ranked.csv", 2);

        if (top.size() < 2)
            throw runtime_error(
                "stage1f 需要 gaddqn_grid3_A7_B20000_FULL_ranked.csv 至少 2 組完整參數"
            );

        const Params& qT2 = top.at(1);   // Stage-2 rank-2, gamma = 0.5

        auto F = [&](const string& n,
                     const GroupMask& m,
                     bool log = false) {

            AblationConfig cf{
                n,
                m,
                Control::DDQN,
                -1.0,
                log
            };

            cf.actions = {6, 7};
            cf.hasParams = true;
            cf.params = qT2;

            c.push_back(std::move(cf));
        };

        // ------------------------------------------------------------
        // 基準
        // ------------------------------------------------------------
        F("FULL36",   maskAll(),  true);
        F("NO_STATE", maskNone());

        // ------------------------------------------------------------
        // ONLY：每次只使用一個 state group
        // ------------------------------------------------------------
        for (const auto& gr : GROUPS) {
            F("ONLY_" + gr.tag, maskOf(gr.ids));
        }

        // ------------------------------------------------------------
        // DROP：從 FULL36 每次拿掉一個 state group
        // ------------------------------------------------------------
        for (const auto& gr : GROUPS) {
            auto m = maskAll();

            for (int id : gr.ids)
                m[id - 1] = false;

            F("DROP_" + gr.tag, m);
        }

        // ------------------------------------------------------------
        // 問題特定狀態 vs 泛用搜尋狀態
        // ------------------------------------------------------------
        F("PROBLEM_ONLY", maskGroups(true));
        F("GENERIC_ONLY", maskGroups(false));
    } else if (mode == "formal") {
        // 正式實驗（30 個正式 seeds，只跑一次，跑完不改）
        //  提出方法 PROPOSED = GA + DDQN{a6,a7}、T1 參數、截斷負獎勵、SP（停止點）狀態 7 個
        //  消融全部在同一批正式 seeds 上重跑 → 沒有選擇偏誤
        const auto top = loadRankedParams("gaddqn_grid3_A7_B20000_FULL_ranked.csv", 1);
        const Params& q0 = top.at(0);
        Params q1 = q0; q1.reward_mode = 1;
        GroupMask SP = maskNone();
        for (const auto& gr : GROUPS) if (gr.tag == "SP") SP = maskOf(gr.ids);
        const vector<int> A7{1, 2, 3, 4, 5, 6, 7}, A67{6, 7};
        auto P = [&](const string& n, Control ct, const GroupMask& m, const Params& q, vector<int> acts,
                     bool log = false, double gOver = -1.0, vector<double> w = {}) {
            AblationConfig cf{n, m, ct, gOver, log};
            cf.actions = std::move(acts);
            cf.hasParams = true; cf.params = q;
            cf.randWeights = std::move(w);
            c.push_back(std::move(cf));
        };
        P("PROPOSED",       Control::DDQN,      SP,         q1, A67, true);          // 提出方法
        P("ABL_FULL36",     Control::DDQN,      maskAll(),  q1, A67);                // 36 個狀態全用
        P("ABL_NO_STATE",   Control::DDQN,      maskNone(), q1, A67);                // 無狀態（bandit）
        P("ABL_NO_CLIP",    Control::DDQN,      SP,         q0, A67);                // 原獎勵（不截斷）
        P("ABL_GAMMA0",     Control::DDQN,      SP,         q1, A67, false, 0.0);    // γ = 0
        P("ABL_7ACT",       Control::DDQN,      SP,         q1, A7);                 // a1–a7
        P("ABL_RAND_P20",   Control::RANDOM_OP, maskNone(), q0, A67, false, -1.0, {0.8, 0.2});   // 同頻率隨機
        P("ABL_RAND_50",    Control::RANDOM_OP, maskNone(), q0, A67);                // 50/50 隨機
        { AblationConfig cf{"GA_ONLY", maskNone(), Control::GA_ONLY}; cf.hasParams = true; cf.params = q0; c.push_back(cf); }
    } else if (mode == "action" || mode == "stage0a6") {
        // 動作消融：狀態固定 FULL（S01–S36），參數固定為網格第 1 名；只改動作集與選擇方式
        auto A = [&](const string& n, Control ct, vector<int> acts, bool log = false) {
            AblationConfig cf{n, ct == Control::DDQN ? maskAll() : maskNone(), ct, -1.0, log};
            cf.actions = std::move(acts);
            c.push_back(std::move(cf));
        };
        c.push_back({"GA_ONLY", maskNone(), Control::GA_ONLY});
        A("RANDOM_A5", Control::RANDOM_OP, {1, 2, 3, 4, 5});
        A("RANDOM_A7", Control::RANDOM_OP, {1, 2, 3, 4, 5, 6, 7});
        { AblationConfig cf{"NO_STATE_A7", maskNone(), Control::DDQN}; cf.actions = {1, 2, 3, 4, 5, 6, 7}; c.push_back(cf); }
        A("FULL_A5", Control::DDQN, {1, 2, 3, 4, 5});
        A("FULL_A7", Control::DDQN, {1, 2, 3, 4, 5, 6, 7}, true);
        for (int k = 1; k <= 7; ++k) {
            vector<int> acts;
            for (int a = 1; a <= 7; ++a) if (a != k) acts.push_back(a);
            A("FULL_A7_wo_a" + to_string(k), Control::DDQN, acts);
        }
        A("FULL_a6a7", Control::DDQN, {6, 7});
    } else if (mode == "stage0") {
        c.push_back({"GA_ONLY",     maskNone(), Control::GA_ONLY});
        c.push_back({"RANDOM_OP",   maskNone(), Control::RANDOM_OP});
        c.push_back({"NO_STATE",    maskNone(), Control::DDQN});
        c.push_back(full(true));
        c.push_back({"FULL_GAMMA0", maskAll(),  Control::DDQN, 0.0});
    } else if (mode == "stage1") {
        c.push_back(full(true));
        for (const auto& gr : GROUPS) c.push_back({"ONLY_" + gr.tag, maskOf(gr.ids)});
        for (const auto& gr : GROUPS) {
            auto m = maskAll();
            for (int id : gr.ids) m[id-1] = false;
            c.push_back({"DROP_" + gr.tag, m});
        }
        c.push_back({"PROBLEM_ONLY", maskGroups(true)});
        c.push_back({"GENERIC_ONLY", maskGroups(false)});
    } else if (mode.rfind("loo:", 0) == 0) {
        const auto ids = parseIds(mode.substr(4));
        c.push_back({"SET_" + idsTag(ids), maskOf(ids)});
        for (int id : ids) {
            vector<int> rest;
            for (int k : ids) if (k != id) rest.push_back(k);
            if (rest.empty()) continue;
            ostringstream n; n << "SET_" << idsTag(ids) << "_minusS" << setw(2) << setfill('0') << id;
            c.push_back({n.str(), maskOf(rest)});
        }
    } else if (mode.rfind("custom:", 0) == 0) {
        const auto ids = parseIds(mode.substr(7));
        c.push_back({"SET_" + idsTag(ids), maskOf(ids), Control::DDQN, -1.0, true});
    } else if (mode.rfind("final:", 0) == 0) {
        const auto ids = parseIds(mode.substr(6));
        c.push_back({"FINAL_" + idsTag(ids), maskOf(ids), Control::DDQN, -1.0, true});
        c.push_back(full(false));
        c.push_back({"PROBLEM_ONLY", maskGroups(true)});
        c.push_back({"GENERIC_ONLY", maskGroups(false)});
        c.push_back({"NO_STATE",     maskNone(), Control::DDQN});
        c.push_back({"RANDOM_OP",    maskNone(), Control::RANDOM_OP});
    } else {
        throw runtime_error("未知 mode: " + mode + "（confirm | confirm2 | confirm3 | stage1f | formal | action | stage0 | stage1 | loo:… | custom:… | final:…）");
    }
    return c;
}
// ----------------------------------------------------------------------------
// CSV I/O（可續跑）
// ----------------------------------------------------------------------------
// 輸出前綴含 "tuned"：和用原始參數跑的 stateabl_B40000_* 分開（config 名稱相同，混在一起會被當成已跑過而跳過）
// 輸出前綴 = actabl_B<NFE預算>（main 裡依參數 4 設定），不同預算的結果分開存
static string PREFIX, RUNS_FILE, SUMMARY_FILE, ACTION_FILE, STATELOG_FILE, GROUP_FILE, TTT_FILE;

struct StoredRun {
    string config, control, states, chr, seq;
    unsigned seed = 0;
    double F = 0, sec = 0;
    int k = 0, gens = 0;
    size_t conv = 0, decodes = 0;
};

string chrString(const vector<int>& x) {
    ostringstream os;
    for (size_t i = 0; i < x.size(); ++i) { if (i) os << ' '; os << x[i]; }
    return os.str();
}
string seqString(const DecodedSolution& d) {
    ostringstream os;
    for (int t = 0; t < (int)d.seq.size(); ++t) {
        if (t) os << ' ';
        os << d.seq[t];
        if (t + 1 == d.kStar) os << '|';
    }
    return os.str();
}
string runKey(const string& config, unsigned seed) { return config + "#" + to_string(seed); }

map<string, StoredRun> loadExistingRuns() {
    map<string, StoredRun> out;
    ifstream in(RUNS_FILE);
    if (!in) return out;
    string line;
    getline(in, line);
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> f;
        string cell;
        stringstream ss(line);
        while (getline(ss, cell, ',')) f.push_back(cell);
        if (f.size() < 12) continue;
        try {
            StoredRun r;
            r.config = f[0]; r.control = f[1]; r.seed = (unsigned)stoul(f[2]); r.F = stod(f[3]);
            r.k = stoi(f[4]); r.conv = (size_t)stoull(f[5]); r.decodes = (size_t)stoull(f[6]);
            r.gens = stoi(f[7]); r.sec = stod(f[8]); r.states = f[9]; r.chr = f[10]; r.seq = f[11];
            out[runKey(r.config, r.seed)] = r;
        } catch (...) {}
    }
    return out;
}

void ensureHeader(const string& path, const string& header) {
    ifstream t(path);
    if (t.good() && t.peek() != ifstream::traits_type::eof()) return;
    ofstream o(path);
    o << header << '\n';
}

void appendRun(const StoredRun& r) {
    ofstream o(RUNS_FILE, ios::app);
    o << r.config << ',' << r.control << ',' << r.seed << ',' << fixed << setprecision(10) << r.F << ','
      << r.k << ',' << r.conv << ',' << r.decodes << ',' << r.gens << ',' << setprecision(3) << r.sec << ','
      << r.states << ',' << r.chr << ',' << r.seq << '\n';
}

void appendActions(const string& cfg, unsigned seed, const RunResult& r) {
    ofstream o(ACTION_FILE, ios::app);
    for (int d = 0; d < 10; ++d) {
        o << cfg << ',' << seed << ',' << d;
        for (int a = 0; a < DDQN_ACTION_DIM; ++a) o << ',' << r.act_used[d][a];
        for (int a = 0; a < DDQN_ACTION_DIM; ++a) o << ',' << r.act_imp[d][a];
        o << '\n';
    }
}

void appendTTT(const string& cfg, unsigned seed, const RunResult& r) {
    ofstream o(TTT_FILE, ios::app);
    o << cfg << ',' << seed << ',' << fixed << setprecision(10) << r.best_fitness << ','
      << r.best_found_call << ',' << r.nfe_to_t1 << ',' << r.nfe_to_t2 << ',' << r.decode_calls << '\n';
}

void appendStateLog(const vector<string>& rows) {
    if (rows.empty()) return;
    ofstream o(STATELOG_FILE, ios::app);
    for (const auto& s : rows) o << s << '\n';
}

void writeGroupFile() {
    ofstream o(GROUP_FILE);
    o << "State groups (problem-aware = derived from SDSP-DPP model quantities)\n\n";
    for (const auto& gr : GROUPS) {
        o << gr.tag << "  " << gr.title << (gr.problemAware ? "  [problem-aware]" : "  [generic]") << "\n    ";
        for (int id : gr.ids) o << STATE_NAME[id-1] << "  ";
        o << "\n";
    }
}

void writeSummary(const vector<AblationConfig>& configs, const vector<unsigned>& seeds,
                  const map<string, StoredRun>& all) {
    // 讀出既有 summary（其他 stage 的 config），合併後重寫 → 各 stage 結果都在同一檔
    map<string, string> rows;
    {
        ifstream in(SUMMARY_FILE);
        string line;
        getline(in, line);
        while (getline(in, line)) {
            if (line.empty()) continue;
            rows[line.substr(0, line.find(','))] = line;
        }
    }
    for (const auto& cfg : configs) {
        vector<const StoredRun*> rr;
        for (unsigned s : seeds) {
            auto it = all.find(runKey(cfg.name, s));
            if (it != all.end()) rr.push_back(&it->second);
        }
        if (rr.empty()) continue;
        vector<double> f;
        double mt = 0, conv = 0;
        const StoredRun* br = rr[0];
        for (auto x : rr) { f.push_back(x->F); mt += x->sec; conv += x->conv; if (x->F > br->F) br = x; }
        const double n = (double)f.size();
        const double mean = accumulate(f.begin(), f.end(), 0.0) / n;
        double ss = 0; for (double v : f) ss += (v - mean) * (v - mean);
        const double sd = (f.size() > 1) ? sqrt(ss / (n - 1)) : 0.0;
        sort(f.begin(), f.end());
        const double med = (f.size() % 2) ? f[f.size()/2] : 0.5 * (f[f.size()/2 - 1] + f[f.size()/2]);
        const int nActive = (int)count(cfg.mask.begin(), cfg.mask.end(), true);
        ostringstream os;
        os << cfg.name << ',' << controlName(cfg.ctrl) << ',' << nActive << ',' << activeStateString(cfg.mask) << ','
           << fixed << setprecision(6) << br->F << ',' << mean << ',' << sd << ',' << med << ',' << f.front() << ','
           << setprecision(0) << conv / n << ',' << setprecision(3) << mt / n << ',' << rr.size();
        rows[cfg.name] = os.str();
    }
    ofstream out(SUMMARY_FILE);
    out << "Config,Control,NActive,ActiveStates,Best,Mean,STD,Median,Worst,MeanConvCall,MeanTime,Seeds\n";
    for (const auto& kv : rows) out << kv.second << '\n';
}

// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);

    const string mode    = (argc >= 2) ? argv[1] : "stage0";
    const string seedSet = (argc >= 3) ? argv[2] : "tune";
    int threads = (argc >= 4) ? stoi(argv[3]) : 8;
    const int budgetArg = (argc >= 5) ? stoi(argv[4]) : 40000;   // 參數 4 = NFE 預算（預設 40000）
    PREFIX = (mode == "confirm" || mode == "confirm2" ? "confirm_B" : mode == "confirm3" ? "confirm3_B"
              : mode == "stage1f" ? "stateabl_group_B" : mode == "formal" ? "formal_B" : "actabl_B")
             + to_string(budgetArg);
    RUNS_FILE = PREFIX + "_runs.csv";       SUMMARY_FILE = PREFIX + "_summary.csv";
    ACTION_FILE = PREFIX + "_actions.csv";  STATELOG_FILE = PREFIX + "_statelog.csv";
    GROUP_FILE = PREFIX + "_groups.txt";   TTT_FILE = PREFIX + "_ttt.csv";
    threads = (std::max)(1, threads);

    Params p;
    // ---- DP=-0.10：Stage-1 tuning winner（seeds 1001–1010, B=40000）----
    //  Stage-1 mean=370.9688, std=3.6011, best=373.7899, worst=361.8710
    //  此組作為沒有自行載入 ranked 參數之 config 的 fallback/base。
    //  confirm 中：GA_ONLY 與 FULL_OLD 會使用此組；FULL_T1/T2/T3 仍由 Stage-2 ranked.csv 載入。
    //  GA_ONLY / RANDOM_OP 的 GA base 使用相同 pc、pm、tour_k、dedupe，以維持公平比較。
    p.pc = 0.9;  p.pm = 0.5;  p.tour_k = 4;
    p.delta_s = 1;  p.delta_M = 20;  p.ell_max = 3;
    p.kappa = 0.10;  p.r_invalid = -0.10;
    p.gamma = 0.30;  p.learning_rate = 5e-4;  p.batch_size = 64;  p.replay_capacity = 50000;
    p.target_sync_steps = 200;  p.hidden = 32;
    p.epsilon0 = 0.5;  p.epsilon_min = 0.20;  p.epsilon_horizon = 25.0;
    p.p_ls = 0.10;  p.dedupe = true;
    p.n_actions = 7;   // a1–a7（各 config 可由 actions 遮罩覆寫）
    p.max_decode_calls = budgetArg;

    vector<unsigned> seeds;
    if (seedSet == "tune")       for (unsigned s = 1001; s <= 1020; ++s) seeds.push_back(s);
    else if (seedSet == "valid") for (unsigned s = 2001; s <= 2020; ++s) seeds.push_back(s);
    else if (seedSet == "valid40") for (unsigned s = 2001; s <= 2040; ++s) seeds.push_back(s);   // 估失敗率用（前 20 個已跑過會沿用）
    else if (seedSet == "formal") seeds = {   // 30 個正式 seeds（與 QL-PSO / QL-GA / DMACO tuned 相同）
        12345, 23456, 34567, 45678, 56789, 67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024, 79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024, 87135, 98246, 19357, 20468, 31579 };
    else { cerr << "seed 組只能是 tune / valid / valid40 / formal\n"; return 1; }
    // 防呆：正式 seeds 只能用在 formal 模式；formal 模式只能用正式 seeds
    if ((seedSet == "formal") != (mode == "formal")) {
        cerr << "正式 seeds 只能搭配 formal 模式（formal formal 8 <預算>），避免誤用正式 seeds 做選擇\n";
        return 1;
    }

    vector<AblationConfig> configs;
    try { configs = buildConfigs(mode); }
    catch (const exception& e) { cerr << e.what() << '\n'; return 1; }

    (void)fastTables();                       // 執行緒啟動前先建好 decoder 快取
    (void)decodePermutation(vector<int>([] { vector<int> v(NP); iota(v.begin(), v.end(), 1); return v; }()));

    ensureHeader(RUNS_FILE, "Config,Control,Seed,BestF,kStar,ConvCall,Decodes,Generations,TimeSec,ActiveStates,Chromosome,DecodedSeq");
    {
        ostringstream h; h << "Config,Seed,Decile";
        for (int a = 1; a <= DDQN_ACTION_DIM; ++a) h << ",used_a" << a;
        for (int a = 1; a <= DDQN_ACTION_DIM; ++a) h << ",imp_a" << a;
        ensureHeader(ACTION_FILE, h.str());
    }
    {
        ostringstream h; h << "Config,Seed,Progress,Action,Greedy";
        for (int id = 1; id <= NUM_STATES; ++id) {
            if (stateWidth(id) == 1) h << ",S" << setw(2) << setfill('0') << id;
            else for (int a = 1; a <= DDQN_ACTION_DIM; ++a) h << ",S" << setw(2) << setfill('0') << id << "_a" << a;
        }
        ensureHeader(STATELOG_FILE, h.str());
    }
    ensureHeader(TTT_FILE, "Config,Seed,BestF,ConvCall,NFE_T1,NFE_T2,Decodes");   // NFE_T1/T2 = 第一次 ≥ target_f1/f2（0 = 沒達到）
    writeGroupFile();
    auto stored = loadExistingRuns();

    struct Job { int cfg; unsigned seed; };
    vector<Job> jobs;
    for (int c = 0; c < (int)configs.size(); ++c)
        for (unsigned s : seeds)
            if (!stored.count(runKey(configs[c].name, s))) jobs.push_back({c, s});

    cout << "CASE=DESK_FAN NP=" << NP << " NL=" << NL << " NO=" << NO
         << "  pop=" << p.pop_size << " NFE=" << p.max_decode_calls << "\nPARAMS " << p.key() << "\n";
    cout << "MODE=" << mode << "  SEEDS=" << seedSet << "(" << seeds.size() << ")  CONFIGS=" << configs.size()
         << "  TODO=" << jobs.size() << "/" << configs.size() * seeds.size() << "  THREADS=" << threads << "\n";
    for (const auto& c : configs)
        cout << "  " << left << setw(34) << c.name << setw(10) << controlName(c.ctrl)
             << activeStateString(c.mask) << '\n';
    cout << right << '\n' << flush;

    atomic<size_t> next{0};
    atomic<int> done{0};
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            const size_t j = next.fetch_add(1);
            if (j >= jobs.size()) return;
            const auto& cfg = configs[jobs[j].cfg];
            const unsigned seed = jobs[j].seed;
            vector<string> slog;
            RunResult r;
            Params pp = cfg.hasParams ? cfg.params : p;
            pp.max_decode_calls = p.max_decode_calls;   // 預算一律用命令列參數
            try { r = runOnce(pp, seed, cfg, slog); }
            catch (const exception& e) {
                lock_guard<mutex> lk(gIoMutex);
                cerr << "[ERROR] " << cfg.name << " seed " << seed << ": " << e.what() << '\n';
                continue;
            }
            StoredRun sr;
            sr.config = cfg.name; sr.control = controlName(cfg.ctrl); sr.seed = seed;
            sr.F = r.best_fitness; sr.k = r.best_dec.kStar; sr.conv = r.best_found_call;
            sr.decodes = r.decode_calls; sr.gens = r.generations; sr.sec = r.time_sec;
            sr.states = activeStateString(cfg.mask);
            sr.chr = chrString(r.best_chromosome); sr.seq = seqString(r.best_dec);

            lock_guard<mutex> lk(gIoMutex);
            appendStateLog(slog);
            appendActions(cfg.name, seed, r);
            appendTTT(cfg.name, seed, r);
            appendRun(sr);                        // 最後寫 run 列 → 續跑判斷以它為準
            stored[runKey(cfg.name, seed)] = sr;
            writeSummary(configs, seeds, stored);
            const int d = ++done;
            const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            const double eta = el / d * (jobs.size() - d);
            cout << left << setw(34) << cfg.name << right << setw(6) << seed
                 << "  F=" << fixed << setprecision(4) << sr.F << "  k*=" << setw(2) << sr.k
                 << "  gen=" << setw(4) << sr.gens << "  " << setprecision(1) << sr.sec << "s"
                 << "  [" << d << "/" << jobs.size() << "  ETA " << setprecision(1) << eta / 60 << " min]\n" << flush;
        }
    };

    vector<thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    writeSummary(configs, seeds, stored);
    cout << "\nDONE\nRuns    : " << RUNS_FILE << "\nSummary : " << SUMMARY_FILE
         << "\nActions : " << ACTION_FILE << "\nStateLog: " << STATELOG_FILE << '\n';
    return 0;
}
