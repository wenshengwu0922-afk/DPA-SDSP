#ifndef DPA_EXPERIMENT_HPP
#define DPA_EXPERIMENT_HPP
// =============================================================================
//  src/common/experiment.hpp — 第 5 章實驗共用設定與輸出
//
//  隨機種子（論文第 5 章；各組互不重疊）
//    調參（5.2 節）        1001–1010
//    方法比較（5.3 節）    30 個 seeds：formalSeeds()
//    消融分析（5.4 節）    6001–6050
//    問題特性分析（5.5 節）8001–8010
//
//  方法比較之輸出（每個方法、每個 E_max 各一組）
//    formal_B<E_max>_<方法>.csv                       每個 seed 一列：Best F、k⋆、e^imp、評估次數、時間
//    convergence_curve/formal_B<E_max>_<方法>_convergence.csv
//                                                     每次評估一列：第 e 次評估後之最佳值（圖 10、11）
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

inline const std::vector<unsigned>& formalSeeds() {               // 5.3 節：各方法相同之 30 個 seeds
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
inline std::vector<unsigned> tuningSeeds()   { return seedRange(1001, 10); }   // 5.2 節
inline std::vector<unsigned> ablationSeeds() { return seedRange(6001, 50); }   // 5.4 節
inline std::vector<unsigned> problemSeeds()  { return seedRange(8001, 10); }   // 5.5 節

// 以 T 個執行緒平行執行各 seed（每次執行本身為單執行緒），結果依 seed 順序回傳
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

// 5.3 節方法比較之輸出（格式見檔頭）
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
