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

#include "dmaco_core.hpp"

using namespace std;
using namespace dmaco;

// cd D:\c++\DDQN_Test
// cmake --build build --config Release
// .\build\Release\deskfan_dmaco_grid.exe 8       
// ============================================================================
//  DMACO baseline (Chao et al., 2025, JCP; adapted) — GRID SEARCH
//    N_ant = 100、NFE = 40000 固定
//    原文 Taguchi 範圍（Table 2）之全因子：
//      (α,β) 4 組 × γ 4 × ρ 4 × r 排程 4 組 × ω 3 = 768 組 × 10 個調參 seeds
//    調參 seeds 1001–1010（與正式 30 seeds 分開）
//  輸出: dmaco_grid_A100_B40000_runs.csv / _summary.csv（可中斷續跑）
// ============================================================================

int main(int argc, char** argv) {
    const int nThreads = (argc >= 2) ? max(1, atoi(argv[1])) : 1;

    const int         FIXED_ANTS = 100;
    const std::size_t BUDGET  = 40000;
    const string OUT_PREFIX = "dmaco_grid_A100_B" + to_string(BUDGET);

    const vector<pair<double,double>> GRID_AB = {{1.5,1.5},{2,1.5},{1.5,2},{2,2}};
    const vector<double> GRID_GAMMA = {0.2, 0.3, 0.4, 0.5};
    const vector<double> GRID_RHO   = {0.0, 0.05, 0.1, 0.15};
    struct RSched { double r10, r1G, r20, r2G, r30, r3G; };
    const vector<RSched> GRID_R = {
        {0.3, 0.1, 1.0, 0.5, 0.7, 0.7},
        {0.2, 0.0, 1.0, 0.5, 0.7, 0.7},
        {0.2, 0.0, 0.9, 0.4, 0.7, 0.7},
        {0.2, 0.0, 1.0, 0.5, 0.8, 0.8}
    };
    const vector<double> GRID_OMEGA = {10, 30, 50};

    const vector<unsigned> TUNE_SEEDS = {
        1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010
    };

    vector<Params> configs;
    for (auto ab : GRID_AB) for (double g : GRID_GAMMA) for (double rh : GRID_RHO)
    for (const auto& rs : GRID_R) for (double w : GRID_OMEGA) {
        Params p;
        p.n_ants = FIXED_ANTS; p.max_decode_calls = BUDGET;
        p.alpha = ab.first; p.beta = ab.second; p.gamma = g; p.rho = rh; p.omega = w;
        p.r1_0 = rs.r10; p.r1_G = rs.r1G; p.r2_0 = rs.r20; p.r2_G = rs.r2G; p.r3_0 = rs.r30; p.r3_G = rs.r3G;
        configs.push_back(p);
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

    const char* PARAM_HEADER = "key,ants,budget,alpha,beta,gamma,rho,omega,r1_0,r1_G,r2_0,r2_G,r3_0,r3_G";
    auto paramCols = [](const Params& p) {
        ostringstream os;
        os << p.key() << ',' << p.n_ants << ',' << p.max_decode_calls << ','
           << p.alpha << ',' << p.beta << ',' << p.gamma << ',' << p.rho << ',' << p.omega << ','
           << p.r1_0 << ',' << p.r1_G << ',' << p.r2_0 << ',' << p.r2_G << ',' << p.r3_0 << ',' << p.r3_G;
        return os.str();
    };

    if (newRuns) {
        runsOut << PARAM_HEADER << ",seed,best_F,kStar,generations,conv_gen,conv_call,decode_calls,time_sec";
        runsOut << ",n_I1,n_I2,n_I4,invalid_ants,chromosome\n";
        runsOut.flush();
    }
    if (newSum) {
        sumOut << PARAM_HEADER
               << ",n_seeds,best,mean,std,median,worst,mean_kStar,mean_conv_call,mean_time_sec\n";
        sumOut.flush();
    }

    cout << "DMACO grid search  [ants=" << FIXED_ANTS << ", NFE budget=" << BUDGET << "]\n"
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
            double kS = 0, cc = 0, tt = 0;
            for (unsigned seed : TUNE_SEEDS) {
                RunResult r = runOnce(p, seed);

                ostringstream line;
                line << setprecision(10) << paramCols(p) << ',' << seed << ',' << r.best_fitness << ','
                     << r.best_dec.kStar << ',' << r.generations << ',' << r.best_found_generation << ','
                     << r.best_found_call << ',' << r.decode_calls << ',' << r.time_sec;
                for (auto v : r.strategy_counts) line << ',' << v;
                line << ',' << r.invalid_ants << ',';
                for (size_t k = 0; k < r.best_chromosome.size(); ++k)
                    line << (k ? " " : "") << r.best_chromosome[k];
                line << '\n';
                { lock_guard<mutex> lk(ioMu); runsOut << line.str(); runsOut.flush(); }

                f.push_back(r.best_fitness);
                kS += r.best_dec.kStar; cc += r.best_found_call; tt += r.time_sec;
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
                   << tt / n << '\n';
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
