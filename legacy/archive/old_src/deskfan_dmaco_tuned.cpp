#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <string>

#include "dmaco_core.hpp"

using namespace std;
using namespace dmaco;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_dmaco_tuned.exe 10000     (參數 1 = NFE 預算，預設 40000；輸出 formal_B<預算>_DMACO.csv)
// ============================================================================
//  DMACO baseline (Chao et al., 2025, JCP; adapted) — 正式實驗（無網格）
//  N_ant = 100、NFE = 40000；30 個正式 seeds（與 QL-PSO / QL-GA / GA+DDQN 相同）
//  參數：deskfan_dmaco_grid 選出（α2 β1.5 ρ0 γ0.5 ω30 r1 0.2→0 r2 1→0.5 r3 0.8）
// ============================================================================

int main(int argc, char** argv) {
    Params p;
    p.n_ants = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<size_t>(stoul(argv[1])) : 40000;   // 參數 1 = NFE 預算（預設 40000）
    // ---- 調參後參數（grid: A100_B40000, 768 configs × 10 tuning seeds 之第 1 名）----
    //  α=2 β=1.5 ρ=0 γ=0.5 ω=30  r1:0.2→0  r2:1→0.5  r3:0.8
    //  tuning mean=389.203, std=4.097, best=397.637, worst=380.718（seeds 1001–1010）
    //  （原文 Table 3 參數 α1.5 β2 ρ0.1 γ0.4 ω30 同一 r 排程：tuning mean=383.613）
    p.alpha = 2.0;  p.beta = 1.5;
    p.gamma = 0.5;
    p.rho   = 0.0;
    p.omega = 30.0;
    p.r1_0 = 0.2; p.r1_G = 0.0;
    p.r2_0 = 1.0; p.r2_G = 0.5;
    p.r3_0 = 0.8; p.r3_G = 0.8;

    const vector<unsigned> seeds = {
        12345, 23456, 34567, 45678, 56789,
        67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024,
        79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024,
        87135, 98246, 19357, 20468, 31579
    };

    cout << "DMACO baseline (Chao et al., JCP 2025; adapted)\n"
         << "ants=" << p.n_ants << " budget=" << p.max_decode_calls
         << " alpha=" << p.alpha << " beta=" << p.beta << " rho=" << p.rho
         << " gamma=" << p.gamma << " omega=" << p.omega
         << " r1=" << p.r1_0 << "->" << p.r1_G << " r2=" << p.r2_0 << "->" << p.r2_G
         << " r3=" << p.r3_0 << "->" << p.r3_G << "\n\n";

    cout << left << setw(10) << "Seed" << setw(16) << "Best F" << setw(8) << "k*"
         << setw(8) << "Gens" << setw(10) << "ConvGen" << setw(12) << "ConvCall"
         << setw(10) << "Decodes" << setw(10) << "Time(s)" << "\n";
    cout << string(84, '-') << "\n";

    vector<double> fit, times;
    RunResult best;
    array<long long, 3> stratTotal{};
    size_t invalidTotal = 0;

    const string csvPath = "formal_B" + to_string(p.max_decode_calls) + "_DMACO.csv";
    ofstream csv(csvPath);
    csv << "Config,Seed,BestF,kStar,ConvCall,NFE_T1,NFE_T2,Decodes,TimeSec" << '\n';
    for (unsigned seed : seeds) {
        RunResult r = runOnce(p, seed);
        csv << "DMACO," << seed << ',' << fixed << setprecision(10) << r.best_fitness << ','
            << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ','
            << r.nfe_to_t2 << ',' << r.decode_calls << ',' << setprecision(3) << r.time_sec << '\n';
        csv.flush();
        fit.push_back(r.best_fitness);
        times.push_back(r.time_sec);
        for (int k = 0; k < 3; ++k) stratTotal[k] += r.strategy_counts[k];
        invalidTotal += r.invalid_ants;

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

    const long long tot = stratTotal[0] + stratTotal[1] + stratTotal[2];
    const char* nm[3] = {"I1 greedy", "I2 roulette", "I4 random"};
    cout << "\n=== Search strategy usage (all seeds, per construction step) ===\n";
    for (int k = 0; k < 3; ++k)
        cout << "  " << setw(12) << nm[k] << " " << setw(10) << stratTotal[k]
             << " (" << setprecision(1) << 100.0 * stratTotal[k] / max(1LL, tot) << "%)\n";
    cout << "  invalid (dead-end) ants: " << invalidTotal << "\n";
    cout << "\nSaved: " << csvPath << "\n";
    return 0;
}
