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

#include "qlga_core.hpp"

using namespace std;
using namespace qlga;
// cd D:\c++\DDQN_Test

// cmake --build build --config Release

// .\build\Release\deskfan_qlga_grid.exe 8
    
// ============================================================================
//  QL-GA baseline — GRID SEARCH（與 QL-PSO 網格相同架構）
//    N = 100、NFE = 40000 固定
//    全因子 Pc × Pm × α × γ = 6×6×6×6 = 1296 組 × 10 個調參 seeds
//    調參 seeds 1001–1010（與正式 30 seeds 分開）
//  輸出（append、即時 flush、可中斷續跑）:
//    qlga_grid_N100_B40000_runs.csv / _summary.csv
// ============================================================================

int main(int argc, char** argv) {
    const int nThreads = (argc >= 2) ? max(1, atoi(argv[1])) : 1;

    const int         FIXED_N = 100;
    const std::size_t BUDGET  = 40000;
    const string OUT_PREFIX = "qlga_grid_N100_B" + to_string(BUDGET);

    const vector<double> GRID_PC    = {0.70, 0.75, 0.80, 0.85, 0.90, 0.95};
    const vector<double> GRID_PM    = {0.05, 0.10, 0.15, 0.20, 0.25, 0.30};
    const vector<double> GRID_ALPHA = {0.05, 0.10, 0.20, 0.30, 0.50, 0.70};
    const vector<double> GRID_GAMMA = {0.00, 0.30, 0.50, 0.70, 0.90, 0.99};

    const vector<unsigned> TUNE_SEEDS = {
        1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010
    };

    vector<Params> configs;
    for (double pc : GRID_PC) for (double pm : GRID_PM)
    for (double a : GRID_ALPHA) for (double g : GRID_GAMMA) {
        Params p;
        p.pop_size = FIXED_N; p.max_decode_calls = BUDGET;
        p.pc = pc; p.pm = pm; p.alpha = a; p.gamma = g;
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

    const char* PARAM_HEADER = "key,N,budget,pc,pm,alpha,gamma";
    auto paramCols = [](const Params& p) {
        ostringstream os;
        os << p.key() << ',' << p.pop_size << ',' << p.max_decode_calls << ','
           << p.pc << ',' << p.pm << ',' << p.alpha << ',' << p.gamma;
        return os.str();
    };

    if (newRuns) {
        runsOut << PARAM_HEADER << ",seed,best_F,kStar,generations,conv_gen,conv_call,decode_calls,time_sec";
        for (int a = 0; a < QL_ACTION_COUNT; ++a) runsOut << ",act" << (a + 1);
        runsOut << ",n_states_visited,visits_s20,chromosome\n";
        runsOut.flush();
    }
    if (newSum) {
        sumOut << PARAM_HEADER
               << ",n_seeds,best,mean,std,median,worst,mean_kStar,mean_conv_call,mean_time_sec\n";
        sumOut.flush();
    }

    cout << "QL-GA grid search  [N=" << FIXED_N << ", NFE budget=" << BUDGET << "]\n"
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
                int nVisited = 0;
                for (auto v : r.state_visits) if (v > 0) ++nVisited;

                ostringstream line;
                line << setprecision(10) << paramCols(p) << ',' << seed << ',' << r.best_fitness << ','
                     << r.best_dec.kStar << ',' << r.generations << ',' << r.best_found_generation << ','
                     << r.best_found_call << ',' << r.decode_calls << ',' << r.time_sec;
                for (auto v : r.action_counts) line << ',' << v;
                line << ',' << nVisited << ',' << r.state_visits[QL_STATE_COUNT - 1] << ',';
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
