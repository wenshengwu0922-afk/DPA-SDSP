#ifndef PAR_DRIVER_HPP
#define PAR_DRIVER_HPP
// ============================================================================
//  par_driver.hpp -- run the 30 formal seeds of a baseline with T concurrent runs
//
//  * every run is the unchanged single-threaded runOnce(p, seed) of the baseline
//  * T worker threads take seeds from a shared counter (like deskfan_gaddqn_formal)
//  * outputs are written AFTER all runs, in seed order, in exactly the format of
//    the sequential *_tuned_rank1.cpp programs:
//        formal_B<budget>_<ALG>.csv
//        convergence_curve/formal_B<budget>_<ALG>_convergence.csv
//    -> results are identical to the sequential programs except TimeSec
//  * TimeSec = wall-clock seconds of one run while T runs share the CPU
//    (same condition as GA+DDQN started with threads = T)
// ============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace pardrv {

inline const std::vector<unsigned>& formalSeeds() {
    static const std::vector<unsigned> s = {
        12345, 23456, 34567, 45678, 56789,
        67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024,
        79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024,
        87135, 98246, 19357, 20468, 31579
    };
    return s;
}

inline int threadsArg(int argc, char** argv, int def = 8) {
    return (argc >= 3) ? (std::max)(1, std::stoi(argv[2])) : def;
}

template <class RunFn>
int runFormalParallel(const std::string& alg, std::size_t budget, int threads, RunFn run) {
    using R = decltype(run(0u));
    const std::vector<unsigned>& seeds = formalSeeds();
    const std::size_t S = seeds.size();
    std::vector<R> res(S);
    std::vector<char> ok(S, 0);
    std::atomic<std::size_t> next{0};
    std::mutex io;

    std::cout << alg << "  budget=" << budget << "  concurrent runs=" << threads
              << "  seeds=" << S << "  (each run single-threaded)\n" << std::flush;
    const auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= S) return;
            try {
                res[i] = run(seeds[i]);
                ok[i] = 1;
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(io);
                std::cerr << "[ERROR] " << alg << " seed " << seeds[i] << ": " << e.what() << '\n';
            }
            std::lock_guard<std::mutex> lk(io);
            if (ok[i])
                std::cout << std::left << std::setw(8) << seeds[i] << " F=" << std::fixed << std::setprecision(6)
                          << res[i].best_fitness << " k*=" << std::setw(3) << res[i].best_dec.kStar
                          << " conv=" << std::setw(7) << res[i].best_found_call
                          << " decodes=" << std::setw(7) << res[i].decode_calls
                          << " trace=" << std::setw(7) << res[i].best_by_nfe.size()
                          << " t=" << std::setprecision(1) << res[i].time_sec << "s\n" << std::flush;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const std::string csvPath = "formal_B" + std::to_string(budget) + "_" + alg + ".csv";
    std::ofstream csv(csvPath);
    csv << "Config,Seed,BestF,kStar,ConvCall,NFE_T1,NFE_T2,Decodes,TimeSec" << '\n';
    std::filesystem::create_directories("convergence_curve");
    const std::string tracePath = "convergence_curve/formal_B" + std::to_string(budget) + "_" + alg
                                + "_convergence.csv";
    std::ofstream trace(tracePath);
    trace << "Algorithm,Seed,NFE,BestF" << '\n';

    std::vector<double> fit, times;
    int bad = 0;
    for (std::size_t i = 0; i < S; ++i) {
        if (!ok[i]) { ++bad; continue; }
        const R& r = res[i];
        for (std::size_t k = 0; k < r.best_by_nfe.size(); ++k)
            trace << alg << ',' << seeds[i] << ',' << (k + 1) << ','
                  << std::fixed << std::setprecision(10) << r.best_by_nfe[k] << '\n';
        csv << alg << ',' << seeds[i] << ',' << std::fixed << std::setprecision(10) << r.best_fitness << ','
            << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.nfe_to_t1 << ','
            << r.nfe_to_t2 << ',' << r.decode_calls << ',' << std::setprecision(3) << r.time_sec << '\n';
        fit.push_back(r.best_fitness);
        times.push_back(r.time_sec);
    }
    csv.close();
    trace.close();

    if (!fit.empty()) {
        const double n = (double)fit.size();
        const double mean = std::accumulate(fit.begin(), fit.end(), 0.0) / n;
        double ss = 0.0; for (double v : fit) ss += (v - mean) * (v - mean);
        const double sd = fit.size() > 1 ? std::sqrt(ss / (n - 1)) : 0.0;
        std::cout << std::string(70, '-') << '\n'
                  << alg << "  runs=" << fit.size() << "  mean=" << std::fixed << std::setprecision(6) << mean
                  << "  std=" << sd << "  best=" << *std::max_element(fit.begin(), fit.end())
                  << "  worst=" << *std::min_element(fit.begin(), fit.end()) << '\n'
                  << "mean time per run = " << std::setprecision(3)
                  << std::accumulate(times.begin(), times.end(), 0.0) / n
                  << " s   (wall-clock, " << threads << " concurrent runs)   total wall = "
                  << std::setprecision(1) << wall << " s\n";
    }
    std::cout << "Saved: " << csvPath << "\nConvergence: " << tracePath << "\n\n";
    return bad ? 2 : 0;
}

} // namespace pardrv
#endif
