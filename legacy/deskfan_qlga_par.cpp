// ============================================================================
//  QL-GA formal run, 30 seeds with T concurrent runs (default 8)
//  algorithm / parameters / seeds / output format = deskfan_qlga_tuned_rank1.cpp
//  .\build\Release\deskfan_qlga_par.exe [budget=40000] [threads=8]
// ============================================================================
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include "qlga_core_trace.hpp"
#include "par_driver.hpp"

#define main deskfan_qlga_sequential_main      // reuse the file, drop its sequential main()
#include "deskfan_qlga_tuned_rank1.cpp"
#undef main

int main(int argc, char** argv) {
    Params p;                                  // = deskfan_qlga_tuned_rank1.cpp
    p.pop_size = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<size_t>(stoul(argv[1])) : 40000;
    p.pc    = 0.90;
    p.pm    = 0.30;
    p.alpha = 0.30;
    p.gamma = 0.00;
    return pardrv::runFormalParallel("QL_GA", p.max_decode_calls, pardrv::threadsArg(argc, argv),
                                     [&](unsigned s) { return runOnce(p, s); });
}
