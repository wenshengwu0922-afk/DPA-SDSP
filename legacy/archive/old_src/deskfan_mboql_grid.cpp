#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <atomic>
#include <iomanip>
#include <cstdlib>

#include "mboql_core.hpp"

using namespace std;
using namespace mboql;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_mboql_grid.exe 8        (8 執行緒)
// ============================================================================
//  MBO-QL baseline（Yang et al., IEEE T-ASE 2026；改編為單目標）— GRID SEARCH
//    N = 100、NFE = 40000 固定（與 QL-PSO、QL-GA、DMACO 網格相同架構）
//    全因子：variant{QL1,QL2} × (k,x) 14 組 × m{5,10,20} × α{0.1,0.5,0.9} × γ{0.1,0.3,0.6,0.9}
//           × Q 初始值 q0{0,1} = 2 × 14 × 3 × 3 × 4 × 2 = 2016 組
//    另加原文參數 6 組（僅供對照，不因此調整網格）：
//           QL1 k=60 x=40 α=0.9 γ=0.3、QL2 k=60 x=20 α=0.8 γ=0.3，各配 m{5,10,20}（q0=1）
//    共 2022 組 × 10 個調參 seeds（1001–1010，與正式 30 seeds 分開）
//  q0：原文未報告 Q 表初始值；q0=0 時輪盤選擇會鎖死在第一個成功的算子（見 mboql_core.hpp A8）
//  為何 (k,x) 不用原文的 60/40：MBO 每一輪需 k + (N−1)(k−x) 次評估；
//    原文設定在 N=100 下每輪 2,040 次，40k 預算只夠約 19 輪，故以小 k 為主要網格
//  輸出（append、即時 flush、可中斷續跑）:
//    mboql_grid_N100_B40000_runs.csv / _summary.csv
// ============================================================================

int main(int argc, char** argv) {
    const int nThreads = (argc >= 2) ? max(1, atoi(argv[1])) : 1;

    const int         FIXED_N = 100;
    const std::size_t BUDGET  = 40000;
    const string OUT_PREFIX = "mboql_grid_N100_B" + to_string(BUDGET);

    const vector<int>    GRID_VARIANT = {QL1, QL2};
    const vector<pair<int,int>> GRID_KX = {
        {3, 1}, {3, 2},
        {5, 1}, {5, 2}, {5, 3}, {5, 4},
        {7, 1}, {7, 2}, {7, 3}, {7, 4},
        {9, 1}, {9, 2}, {9, 3}, {9, 4}
    };
    const vector<int>    GRID_M     = {5, 10, 20};
    const vector<double> GRID_ALPHA = {0.1, 0.5, 0.9};
    const vector<double> GRID_GAMMA = {0.1, 0.3, 0.6, 0.9};
    const vector<double> GRID_Q0    = {0.0, 1.0};

    const vector<unsigned> TUNE_SEEDS = {
        1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010
    };

    vector<Params> configs;
    for (int v : GRID_VARIANT) for (auto kx : GRID_KX) for (int m : GRID_M)
    for (double a : GRID_ALPHA) for (double gm : GRID_GAMMA) for (double q0 : GRID_Q0) {
        Params p;
        p.pop_size = FIXED_N; p.max_decode_calls = BUDGET;
        p.variant = v; p.k = kx.first; p.x = kx.second; p.m = m; p.alpha = a; p.gamma = gm; p.q0 = q0;
        configs.push_back(p);
    }
    // 原文參數（Yang et al. 2026, Section V-C）：QL1 α=0.9 γ=0.3 k=60 x=40；QL2 α=0.8 γ=0.3 k=60 x=20
    for (int m : GRID_M) {
        Params p1; p1.pop_size = FIXED_N; p1.max_decode_calls = BUDGET;
        p1.variant = QL1; p1.k = 60; p1.x = 40; p1.m = m; p1.alpha = 0.9; p1.gamma = 0.3; p1.q0 = 1.0;
        configs.push_back(p1);
        Params p2 = p1; p2.variant = QL2; p2.x = 20; p2.alpha = 0.8;
        configs.push_back(p2);
    }

    const string runsPath = OUT_PREFIX + "_runs.csv";
    const string sumPath  = OUT_PREFIX + "_summary.csv";

    unordered_set<string> done;
    {
        ifstream f(sumPath); string line; bool header = true;
        while (getline(f, line)) {
            if (header) { header = false; continue; }
            const auto c = line.find(',');
            if (c != string::npos) done.insert(line.substr(0, c));
        }
    }
    vector<Params> todo;
    for (const auto& p : configs) if (!done.count(p.key())) todo.push_back(p);

    auto emptyFile = [](const string& path) {
        ifstream f(path); return !f.good() || f.peek() == ifstream::traits_type::eof();
    };
    const bool newRuns = emptyFile(runsPath), newSum = emptyFile(sumPath);
    ofstream runsOut(runsPath, ios::app), sumOut(sumPath, ios::app);
    if (!runsOut || !sumOut) { cerr << "Cannot open output CSV.\n"; return 1; }

    const char* PARAM_HEADER = "key,N,budget,variant,k,x,m,alpha,gamma,q0";
    auto paramCols = [](const Params& p) {
        ostringstream os;
        os << p.key() << ',' << p.pop_size << ',' << p.max_decode_calls << ',' << p.variant << ','
           << p.k << ',' << p.x << ',' << p.m << ',' << p.alpha << ',' << p.gamma << ',' << p.q0;
        return os.str();
    };

    if (newRuns) {
        runsOut << PARAM_HEADER << ",seed,best_F,kStar,tours,leader_changes,conv_tour,conv_call,"
                   "nfe_t1,nfe_t2,decode_calls,time_sec";
        for (int a = 0; a < N_OPS; ++a) runsOut << ",op" << (a + 1);
        runsOut << ",r0,r1,r2,chromosome\n";
        runsOut.flush();
    }
    if (newSum) {
        sumOut << PARAM_HEADER
               << ",n_seeds,best,mean,std,median,worst,mean_kStar,mean_conv_call,n_reach_T2,mean_tours,mean_time_sec\n";
        sumOut.flush();
    }

    cout << "MBO-QL grid search  [N=" << FIXED_N << ", NFE budget=" << BUDGET << "]\n"
         << "  total configs = " << configs.size()
         << ", already done = " << (configs.size() - todo.size())
         << ", to run = " << todo.size()
         << ", seeds/config = " << TUNE_SEEDS.size()
         << ", threads = " << nThreads << "\n"
         << "  output: " << runsPath << ", " << sumPath << "\n\n";
    if (todo.empty()) { cout << "Nothing to do.\n"; return 0; }

    mutex ioMu;
    atomic<size_t> nextIdx{0}, finished{0};
    const auto t0 = chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            const size_t idx = nextIdx.fetch_add(1);
            if (idx >= todo.size()) break;
            const Params& p = todo[idx];

            vector<double> f;
            double kS = 0, cc = 0, tt = 0, tours = 0;
            int reachT2 = 0;
            for (unsigned seed : TUNE_SEEDS) {
                RunResult r = runOnce(p, seed);

                ostringstream line;
                line << setprecision(10) << paramCols(p) << ',' << seed << ',' << r.best_fitness << ','
                     << r.best_dec.kStar << ',' << r.tours << ',' << r.leader_changes << ','
                     << r.best_found_tour << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ','
                     << r.nfe_to_t2 << ',' << r.decode_calls << ',' << r.time_sec;
                for (auto v : r.action_counts) line << ',' << v;
                for (auto v : r.reward_counts) line << ',' << v;
                line << ',';
                for (size_t k = 0; k < r.best_chromosome.size(); ++k)
                    line << (k ? " " : "") << r.best_chromosome[k];
                line << '\n';
                { lock_guard<mutex> lk(ioMu); runsOut << line.str(); runsOut.flush(); }

                f.push_back(r.best_fitness);
                kS += r.best_dec.kStar; cc += r.best_found_call; tt += r.time_sec; tours += r.tours;
                if (r.nfe_to_t2 > 0) ++reachT2;
            }

            const double n = static_cast<double>(f.size());
            const double mean = accumulate(f.begin(), f.end(), 0.0) / n;
            double ss = 0; for (double v : f) ss += (v - mean) * (v - mean);
            const double sd = f.size() > 1 ? sqrt(ss / (n - 1)) : 0.0;
            vector<double> s = f; sort(s.begin(), s.end());
            const size_t m = s.size();
            const double median = (m % 2) ? s[m / 2] : 0.5 * (s[m / 2 - 1] + s[m / 2]);

            lock_guard<mutex> lk(ioMu);
            sumOut << setprecision(10) << paramCols(p) << ',' << m << ',' << s.back() << ',' << mean << ','
                   << sd << ',' << median << ',' << s.front() << ',' << kS / n << ',' << cc / n << ','
                   << reachT2 << ',' << tours / n << ',' << tt / n << '\n';
            sumOut.flush();
            const size_t k = ++finished;
            const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            cout << "[" << k << "/" << todo.size() << "] " << p.key()
                 << "  mean=" << fixed << setprecision(6) << mean << " best=" << s.back()
                 << "  elapsed=" << setprecision(1) << el / 60 << "m ETA="
                 << el / k * (todo.size() - k) / 60 << "m\n" << defaultfloat;
        }
    };

    vector<thread> pool;
    for (int t = 0; t < nThreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    cout << "\nDone.\n";
    return 0;
}
