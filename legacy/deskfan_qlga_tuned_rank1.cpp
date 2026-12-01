#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>

#include "qlga_core_trace.hpp"

using namespace std;
using namespace qlga;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_qlga_tuned.exe 10000     (參數 1 = NFE 預算，預設 40000；輸出 formal_B<預算>_QL_GA.csv)
// ============================================================================
//  QL-GA baseline — 正式實驗（無網格）
//  N = 100、NFE = 40000；30 個正式 seeds（與 QL-PSO tuned、GA+DDQN 相同）
//  參數：最新 ranked.csv 第 1 名（tuning.zip / 2026-09-30）
//  Pc=0.90、Pm=0.30、α=0.30、γ=0.00
// ============================================================================

int main(int argc, char** argv) {
    Params p;
    p.pop_size = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<size_t>(stoul(argv[1])) : 40000;   // 參數 1 = NFE 預算（預設 40000）
    // ---- 調參後參數（grid: N100_B40000, 1296 configs × 10 tuning seeds 之第 1 名）----
    //  Pc=0.90 Pm=0.30 α=0.30 γ=0.00
    //  tuning mean=358.227347, std=2.483008, best=365.228553, worst=357.011601（seeds 1001–1010, DP=-0.10）
    p.pc    = 0.90;
    p.pm    = 0.30;
    p.alpha = 0.30;
    p.gamma = 0.00;

    const vector<unsigned> seeds = {
        12345, 23456, 34567, 45678, 56789,
        67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024,
        79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024,
        87135, 98246, 19357, 20468, 31579
    };

    cout << "QL-GA baseline (Li et al., JMS 2025; adapted)\n"
         << "N=" << p.pop_size << " budget=" << p.max_decode_calls
         << " pc=" << p.pc << " pm=" << p.pm
         << " alpha=" << p.alpha << " gamma=" << p.gamma << "\n\n";

    cout << left << setw(10) << "Seed" << setw(16) << "Best F" << setw(8) << "k*"
         << setw(8) << "Gens" << setw(10) << "ConvGen" << setw(12) << "ConvCall"
         << setw(10) << "Decodes" << setw(10) << "Time(s)" << "\n";
    cout << string(84, '-') << "\n";

    vector<double> fit, times;
    RunResult best;
    array<long long, QL_ACTION_COUNT> actTotal{};
    array<long long, QL_STATE_COUNT> stateTotal{};

    const string csvPath = "formal_B" + to_string(p.max_decode_calls) + "_QL_GA.csv";
    ofstream csv(csvPath);
    csv << "Config,Seed,BestF,kStar,ConvCall,NFE_T1,NFE_T2,Decodes,TimeSec" << '\n';

    // Convergence trace: one row for EVERY actual decoder evaluation.
    // BestF is cumulative best-so-far, so each seed's curve is monotone non-decreasing.
    std::filesystem::create_directories("convergence_curve");
    const string tracePath = "convergence_curve/formal_B" + to_string(p.max_decode_calls)
                           + "_QL_GA_convergence.csv";
    ofstream trace(tracePath);
    trace << "Algorithm,Seed,NFE,BestF" << '\n';
    for (unsigned seed : seeds) {
        RunResult r = runOnce(p, seed);
        for (size_t i = 0; i < r.best_by_nfe.size(); ++i) {
            trace << "QL_GA" << ',' << seed << ',' << (i + 1) << ','
                  << fixed << setprecision(10) << r.best_by_nfe[i] << '\n';
        }

        csv << "QL_GA," << seed << ',' << fixed << setprecision(10) << r.best_fitness << ','
            << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ','
            << r.nfe_to_t2 << ',' << r.decode_calls << ',' << setprecision(3) << r.time_sec << '\n';
        csv.flush();
        fit.push_back(r.best_fitness);
        times.push_back(r.time_sec);
        for (int a = 0; a < QL_ACTION_COUNT; ++a) actTotal[a] += r.action_counts[a];
        for (int s = 0; s < QL_STATE_COUNT; ++s) stateTotal[s] += r.state_visits[s];

        cout << left << setw(10) << seed
             << setw(16) << fixed << setprecision(6) << r.best_fitness
             << setw(8) << r.best_dec.kStar << setw(8) << r.generations
             << setw(10) << r.best_found_generation << setw(12) << r.best_found_call
             << setw(10) << r.decode_calls << setw(10) << setprecision(3) << r.time_sec << "\n";

        if (r.best_fitness > best.best_fitness) best = std::move(r);
    }

    const double n = static_cast<double>(fit.size());
    const double mean = accumulate(fit.begin(), fit.end(), 0.0) / n;
    double ss = 0; for (double v : fit) ss += (v - mean) * (v - mean);
    const double sd = sqrt(ss / (n - 1));
    const double mt = accumulate(times.begin(), times.end(), 0.0) / n;

    cout << string(84, '-') << "\n";
    cout << "Mean      " << fixed << setprecision(6) << mean << "   mean time = " << setprecision(3) << mt << " s\n";
    cout << "STD       " << setprecision(6) << sd << "\n";

    cout << "\n=== Best Solution ===\n";
    cout << "best      = " << setprecision(6) << best.best_fitness << "\n";
    cout << "mean      = " << mean << "\n";
    cout << "std       = " << sd << "\n";
    cout << "best seed = " << best.seed << "\n";
    cout << "k*        = " << best.best_dec.kStar << "\n";
    cout << "chromosome X: ";
    for (int v : best.best_chromosome) cout << v << ' ';
    cout << "\ndecoded S_X:  ";
    for (int t = 0; t < static_cast<int>(best.best_dec.seq.size()); ++t) {
        cout << best.best_dec.seq[t];
        if (t + 1 == best.best_dec.kStar) cout << '|';
        cout << ' ';
    }
    cout << "\n";

    // 診斷：action 使用與 state 分布（全部 30 seeds 合計）
    const long long totA = accumulate(actTotal.begin(), actTotal.end(), 0LL);
    cout << "\n=== Action usage (all seeds) ===\n";
    for (int a = 0; a < QL_ACTION_COUNT; ++a)
        cout << "  a" << (a + 1) << " " << setw(15) << actionName(a) << " " << setw(8) << actTotal[a]
             << " (" << setprecision(1) << 100.0 * actTotal[a] / max(1LL, totA) << "%)\n";
    cout << "\n=== State visits (all seeds, non-zero only) ===\n";
    for (int s = 0; s < QL_STATE_COUNT; ++s)
        if (stateTotal[s] > 0)
            cout << "  s" << setw(2) << (s + 1) << " [" << setprecision(2) << s * 0.05 << ","
                 << (s + 1) * 0.05 << ")  " << stateTotal[s] << "\n";
    cout << "\nSaved: " << csvPath << "\n";
    cout << "Convergence: " << tracePath << "\n";
    return 0;
}
