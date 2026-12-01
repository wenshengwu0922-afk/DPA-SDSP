#ifndef CASE_FAN_HPP
#define CASE_FAN_HPP
// ============================================================================
//  case_fan.hpp -- run any desk-fan program on the CEILING FAN case (fan_data.h)
//
//  Include this FIRST, before any core / deskfan header.  It
//    1) blocks deskfan_data.h (same include guard) and puts the ceiling-fan data
//       into namespace deskfan, so deskfan_decoder.hpp and every algorithm core
//       run unchanged on the ceiling fan;
//    2) switches the working directory to .\case_fan before main(), so all
//       outputs (formal_B*.csv, convergence_curve\) go there and never overwrite
//       the desk-fan results.
// ============================================================================
#define DESKFAN_DATA_H                 // deskfan_data.h is skipped from now on
#include "fan_data.h"
#include <filesystem>
#include <iostream>

namespace deskfan {
using fan::NP; using fan::NL; using fan::NO; using fan::ND;
using fan::Dir; using fan::XP; using fan::XM; using fan::YP; using fan::YM; using fan::ZP; using fan::ZM;
using fan::DIR_NAME;
using fan::Tier; using fan::RU; using fan::RM; using fan::RC; using fan::DP;
using fan::Part; using fan::PART; using fan::tBase;
using fan::Liaison; using fan::LIA;
using fan::Operation; using fan::OPER;
using fan::Wb; using fan::R_TIER; using fan::SMP;
using fan::Block; using fan::LiaMat; using fan::SMN; using fan::SMD; using fan::otherEnd;
} // namespace deskfan

#define CASE_NAME "ceiling fan"
#define CASE_DIR  "case_fan"

inline int caseEnterDir() {
    std::filesystem::create_directories(CASE_DIR);
    std::filesystem::current_path(CASE_DIR);
    std::cout << "[case] " << CASE_NAME << " (NP=" << deskfan::NP << ", NL=" << deskfan::NL
              << ", NO=" << deskfan::NO << ")  output folder: " << CASE_DIR << "\n";
    return 0;
}
static const int caseDirInit_ = caseEnterDir();   // runs before main()
#endif
