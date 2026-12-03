#ifndef DPA_CASE_SELECT_HPP
#define DPA_CASE_SELECT_HPP
// =============================================================================
//  data/case_select.hpp — test case selection (Section 5.1, Table 6)
//
//  The case is selected at compile time with the macro DPA_CASE (CMake builds one executable per case):
//      DPA_CASE = 1  Case 1 flashlight      (n = 12, |L| = 11, |𝒪| = 11)
//      DPA_CASE = 2  Case 2 ceiling fan     (n = 26, |L| = 26, |𝒪| = 18)
//      DPA_CASE = 3  Case 3 desk fan        (n = 52, |L| = 63, |𝒪| = 44)
//  The data of the selected case are placed in namespace dpa::data; the model and the algorithms read them only through
//  this interface, so all three cases share exactly the same EPCP decoder and algorithm code.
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

// The flashlight data are recorded as "operation -> liaison" (each operation contains exactly one liaison);
// here they are converted to the common "liaison -> operation op" format. τ_o^N = −1 occurs only for
// welded liaisons (ν_l = 0, always destructive), so it is never used.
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
inline constexpr double BKS = 97.2234;      // Table 6 (obtained by enumerating all feasible sequences)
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
inline constexpr double BKS = 830.1420;     // Table 6 (highest value obtained in all experiments)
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
inline constexpr double BKS = 373.7899;     // Table 6 (highest value obtained in all experiments)
} // namespace dpa::data

#else
#error "DPA_CASE must be 1 (flashlight), 2 (ceiling fan) or 3 (desk fan)"
#endif

namespace dpa::data {
// All outputs are written under results/<case>/ (call once at the start of main())
inline void enterResultDir() {
    const std::filesystem::path dir = std::filesystem::path("results") / CASE_DIR;
    std::filesystem::create_directories(dir);
    std::filesystem::current_path(dir);
    std::cout << "[case] " << CASE_NAME << "  (n = " << NP << ", |L| = " << NL << ", |O| = " << NO
              << ")  output folder: " << dir.string() << "\n";
}
} // namespace dpa::data
#endif
