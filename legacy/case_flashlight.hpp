#ifndef CASE_FLASHLIGHT_HPP
#define CASE_FLASHLIGHT_HPP
// ============================================================================
//  case_flashlight.hpp -- run any desk-fan program on the FLASHLIGHT case
//                         (flashlight_data.h)
//
//  Include this FIRST, before any core / deskfan header.  It
//    1) blocks deskfan_data.h (same include guard) and puts the flashlight data
//       into namespace deskfan in the desk-fan layout, so deskfan_decoder.hpp and
//       every algorithm core run unchanged:
//         - flashlight has one operation per liaison (OPER[o].liaison); here each
//           liaison gets op = the operation that owns it (desk-fan LIA[].op layout)
//         - tND = -1 only occurs for the welded liaison (I_N = 0), which is always
//           destructive, so it is never used -- same as flashlight_decoder.hpp
//    2) switches the working directory to .\case_flashlight before main().
// ============================================================================
#define DESKFAN_DATA_H                 // deskfan_data.h is skipped from now on
#include "flashlight_data.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace deskfan {
using fl::NP; using fl::NL; using fl::NO; using fl::ND;
using fl::Dir; using fl::XP; using fl::XM; using fl::YP; using fl::YM; using fl::ZP; using fl::ZM;
using fl::DIR_NAME;
using fl::Tier; using fl::RU; using fl::RM; using fl::RC; using fl::DP;
using fl::Part; using fl::PART; using fl::tBase;
using fl::Wb; using fl::R_TIER; using fl::SMP;
using fl::Block; using fl::LiaMat; using fl::SMN; using fl::SMD;

struct Liaison { int id, e1, e2, op; const char* type; int I_N; unsigned DN, DD; double Fl0, pi; };
struct Operation { int id; const char* name; double tND, tD; };

inline std::array<Liaison, NL> LIA = [] {
    std::array<Liaison, NL> a{};
    for (int k = 0; k < NL; ++k) {
        const auto& s = fl::LIA[k];
        int op = 0;
        for (const auto& o : fl::OPER) if (o.liaison == s.id) op = o.id;
        if (op == 0) throw std::runtime_error("flashlight: liaison without operation");
        a[k] = Liaison{s.id, s.e1, s.e2, op, s.type, s.I_N, s.DN, s.DD, s.Fl0, s.pi};
    }
    return a;
}();
inline std::array<Operation, NO> OPER = [] {
    std::array<Operation, NO> a{};
    for (int k = 0; k < NO; ++k) a[k] = Operation{fl::OPER[k].id, "", fl::OPER[k].tND, fl::OPER[k].tD};
    return a;
}();
inline int otherEnd(int l, int i) { return LIA[l-1].e1 == i ? LIA[l-1].e2 : LIA[l-1].e1; }
} // namespace deskfan

#define CASE_NAME "flashlight"
#define CASE_DIR  "case_flashlight"

inline int caseEnterDir() {
    std::filesystem::create_directories(CASE_DIR);
    std::filesystem::current_path(CASE_DIR);
    std::cout << "[case] " << CASE_NAME << " (NP=" << deskfan::NP << ", NL=" << deskfan::NL
              << ", NO=" << deskfan::NO << ")  output folder: " << CASE_DIR << "\n";
    return 0;
}
static const int caseDirInit_ = caseEnterDir();   // runs before main()
#endif
