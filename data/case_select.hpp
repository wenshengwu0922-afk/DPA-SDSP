#ifndef DPA_CASE_SELECT_HPP
#define DPA_CASE_SELECT_HPP
// =============================================================================
//  data/case_select.hpp — 選擇測試案例（論文 5.1 節、表 6）
//
//  編譯時以巨集 DPA_CASE 指定案例（CMake 會為每個案例各建一個執行檔）：
//      DPA_CASE = 1  案例 1 手電筒          (n = 12, |L| = 11, |𝒪| = 11)
//      DPA_CASE = 2  案例 2 吊扇            (n = 26, |L| = 26, |𝒪| = 18)
//      DPA_CASE = 3  案例 3 桌上型電風扇    (n = 52, |L| = 63, |𝒪| = 44)
//  所選案例之資料一律放入 namespace dpa::data，模型與演算法程式只透過此介面讀取，
//  因此三個案例共用完全相同之 EPCP 解碼器與演算法程式碼。
// =============================================================================
#ifndef DPA_CASE
#define DPA_CASE 3
#endif

#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#if DPA_CASE == 1
#include "case1_flashlight.h"
namespace dpa::data {
namespace src = case1_flashlight;
using src::NP; using src::NL; using src::NO; using src::ND;
using src::Tier; using src::RU; using src::RM; using src::RC; using src::DP;
using src::Part; using src::PART; using src::tBase;
using src::Wb; using src::R_TIER; using src::SMP; using src::SMN; using src::SMD;

// 手電筒資料以「作業 → liaison」記錄（每項作業恰含一條 liaison）；
// 此處轉成三案例共用之「liaison → 所屬作業 op」格式。τ_o^N = −1 只出現在
// 焊接 liaison（ν_l = 0，必為破壞性拆卸），因此從不被使用。
struct Liaison { int id, e1, e2, op; const char* type; int I_N; unsigned DN, DD; double Fl0, pi; };
struct Operation { int id; const char* name; double tND, tD; };

inline std::array<Liaison, NL> LIA = [] {
    std::array<Liaison, NL> a{};
    for (int k = 0; k < NL; ++k) {
        const auto& s = src::LIA[k];
        int op = 0;
        for (const auto& o : src::OPER) if (o.liaison == s.id) op = o.id;
        if (op == 0) throw std::runtime_error("case 1: liaison without operation");
        a[k] = Liaison{s.id, s.e1, s.e2, op, s.type, s.I_N, s.DN, s.DD, s.Fl0, s.pi};
    }
    return a;
}();
inline std::array<Operation, NO> OPER = [] {
    std::array<Operation, NO> a{};
    for (int k = 0; k < NO; ++k) a[k] = Operation{src::OPER[k].id, "", src::OPER[k].tND, src::OPER[k].tD};
    return a;
}();
inline constexpr const char* CASE_NAME = "Case 1 flashlight";
inline constexpr const char* CASE_DIR  = "case1_flashlight";
inline constexpr double BKS = 97.2234;      // 論文表 6（列舉全部可行序列所得）
} // namespace dpa::data

#elif DPA_CASE == 2
#include "case2_ceiling_fan.h"
namespace dpa::data {
namespace src = case2_ceiling_fan;
using src::NP; using src::NL; using src::NO; using src::ND;
using src::Tier; using src::RU; using src::RM; using src::RC; using src::DP;
using src::Part; using src::PART; using src::tBase;
using src::Liaison; using src::LIA; using src::Operation; using src::OPER;
using src::Wb; using src::R_TIER; using src::SMP; using src::SMN; using src::SMD;
inline constexpr const char* CASE_NAME = "Case 2 ceiling fan";
inline constexpr const char* CASE_DIR  = "case2_ceiling_fan";
inline constexpr double BKS = 830.1420;     // 論文表 6（所有實驗所得最高值）
} // namespace dpa::data

#elif DPA_CASE == 3
#include "case3_desk_fan.h"
namespace dpa::data {
namespace src = case3_desk_fan;
using src::NP; using src::NL; using src::NO; using src::ND;
using src::Tier; using src::RU; using src::RM; using src::RC; using src::DP;
using src::Part; using src::PART; using src::tBase;
using src::Liaison; using src::LIA; using src::Operation; using src::OPER;
using src::Wb; using src::R_TIER; using src::SMP; using src::SMN; using src::SMD;
inline constexpr const char* CASE_NAME = "Case 3 desk fan";
inline constexpr const char* CASE_DIR  = "case3_desk_fan";
inline constexpr double BKS = 373.7899;     // 論文表 6（所有實驗所得最高值）
} // namespace dpa::data

#else
#error "DPA_CASE must be 1 (flashlight), 2 (ceiling fan) or 3 (desk fan)"
#endif

namespace dpa::data {
// 所有輸出寫入 results/<案例>/ 之下（於 main() 開頭呼叫一次）
inline void enterResultDir() {
    const std::filesystem::path dir = std::filesystem::path("results") / CASE_DIR;
    std::filesystem::create_directories(dir);
    std::filesystem::current_path(dir);
    std::cout << "[case] " << CASE_NAME << "  (n = " << NP << ", |L| = " << NL << ", |O| = " << NO
              << ")  output folder: " << dir.string() << "\n";
}
} // namespace dpa::data
#endif
