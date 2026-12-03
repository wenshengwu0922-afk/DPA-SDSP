#ifndef DPA_EXPERIMENT_HPP
#define DPA_EXPERIMENT_HPP
// =============================================================================
//  src/common/experiment.hpp — shared settings and output for the experiments in Section 5
//
//  Random seeds (Section 5; the sets do not overlap)
//    Tuning (Section 5.2)                     1001–1010
//    Algorithm comparison (Section 5.3)       30 seeds: formalSeeds()
//    Ablation analysis (Section 5.4)          6001–6050
//    Problem characteristic analysis (5.5)    8001–8010
//
//  Output of the algorithm comparison (one set per method and E_max)
//    formal_B<E_max>_<method>.csv                     one row per seed: best F, k⋆, e^imp, evaluations, time
//    convergence_curve/formal_B<E_max>_<method>_convergence.csv
//                                                     one row per evaluation: best value after the e-th evaluation (Figs. 10, 11)
// =============================================================================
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

namespace dpa::exp {

inline const std::vector<unsigned>& formalSeeds() {               // Section 5.3: the same 30 seeds for every method
    static const std::vector<unsigned> s = {
        12345, 23456, 34567, 45678, 56789, 67890, 78901, 89012, 90123, 13579,
        24680, 35791, 46802, 57913, 68024, 79135, 80246, 91357, 10468, 21579,
        32680, 43791, 54802, 65913, 76024, 87135, 98246, 19357, 20468, 31579};
    return s;
}
inline std::vector<unsigned> seedRange(unsigned first, unsigned count) {
    std::vector<unsigned> s(count);
    std::iota(s.begin(), s.end(), first);
    return s;
}
inline std::vector<unsigned> tuningSeeds()   { return seedRange(1001, 10); }   // Section 5.2
inline std::vector<unsigned> ablationSeeds() { return seedRange(6001, 50); }   // Section 5.4
inline std::vector<unsigned> problemSeeds()  { return seedRange(8001, 10); }   // Section 5.5

// Run the seeds in parallel with T threads (each run is single-threaded); results are returned in seed order
template <class RunFn>
auto runSeeds(const std::vector<unsigned>& seeds, int threads, RunFn run, const std::string& label = "") {
    using R = decltype(run(0u));
    std::vector<R> res(seeds.size());
    std::vector<char> ok(seeds.size(), 0);
    std::atomic<std::size_t> next{0};
    std::mutex io;
    auto worker = [&]() {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= seeds.size()) return;
            try { res[i] = run(seeds[i]); ok[i] = 1; }
            catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(io);
                std::cerr << "[ERROR] " << label << " seed " << seeds[i] << ": " << e.what() << '\n';
                continue;
            }
            std::lock_guard<std::mutex> lk(io);
            std::cout << "  " << std::left << std::setw(12) << label << " seed " << std::setw(6) << seeds[i]
                      << " F = " << std::fixed << std::setprecision(6) << res[i].best_fitness
                      << "  k* = " << std::setw(3) << res[i].best_dec.kStar
                      << "  evaluations = " << res[i].decode_calls << '\n' << std::flush;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < (std::max)(1, threads); ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    for (std::size_t i = 0; i < seeds.size(); ++i)
        if (!ok[i]) throw std::runtime_error(label + ": run failed for seed " + std::to_string(seeds[i]));
    return res;
}

// Output of the algorithm comparison in Section 5.3 (format: see file header)
template <class R>
void writeComparison(const std::string& method, std::size_t Emax, const std::vector<unsigned>& seeds,
                     const std::vector<R>& res) {
    const std::string csvPath = "formal_B" + std::to_string(Emax) + "_" + method + ".csv";
    std::ofstream csv(csvPath);
    csv << "Method,Seed,BestF,kStar,ConvCall,Decodes,TimeSec\n";
    std::filesystem::create_directories("convergence_curve");
    const std::string tracePath = "convergence_curve/formal_B" + std::to_string(Emax) + "_" + method + "_convergence.csv";
    std::ofstream trace(tracePath);
    trace << "Method,Seed,NFE,BestF\n";
    std::vector<double> F;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        const R& r = res[i];
        csv << method << ',' << seeds[i] << ',' << std::fixed << std::setprecision(10) << r.best_fitness << ','
            << r.best_dec.kStar << ',' << r.best_found_call << ',' << r.decode_calls << ','
            << std::setprecision(3) << r.time_sec << '\n';
        for (std::size_t k = 0; k < r.best_by_nfe.size(); ++k)
            trace << method << ',' << seeds[i] << ',' << (k + 1) << ',' << std::fixed << std::setprecision(10) << r.best_by_nfe[k] << '\n';
        F.push_back(r.best_fitness);
    }
    const double n = (double)F.size();
    const double mean = std::accumulate(F.begin(), F.end(), 0.0) / n;
    double ss = 0.0; for (double f : F) ss += (f - mean) * (f - mean);
    std::cout << method << "  E_max = " << Emax << "  Best = " << std::fixed << std::setprecision(3)
              << *std::max_element(F.begin(), F.end()) << "  Mean = " << mean
              << "  Std = " << (F.size() > 1 ? std::sqrt(ss / (n - 1)) : 0.0)
              << "  Worst = " << *std::min_element(F.begin(), F.end())
              << "\n  -> " << csvPath << "\n  -> " << tracePath << "\n\n";
}

inline std::string joinInts(const std::vector<int>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) { if (i) s += ' '; s += std::to_string(v[i]); }
    return s;
}

} // namespace dpa::exp
#endif
