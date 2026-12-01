// ============================================================================
//  MBO-QL formal run, 30 seeds with T concurrent runs (default 8)
//  algorithm / parameters / seeds / output format = deskfan_mboql_tuned_rank1.cpp
//  .\build\Release\deskfan_mboql_par.exe [budget=40000] [threads=8]
// ============================================================================
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <filesystem>
#include <map>
#include "mboql_core_trace.hpp"
#include "par_driver.hpp"

#define main deskfan_mboql_sequential_main
#include "deskfan_mboql_tuned_rank1.cpp"
#undef main

int main(int argc, char** argv) {
    Params p;                                  // = deskfan_mboql_tuned_rank1.cpp
    p.pop_size = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<size_t>(stoul(argv[1])) : 40000;
    p.variant = 1;
    p.k = 7;
    p.x = 1;
    p.m = 20;
    p.alpha = 0.10;
    p.gamma = 0.10;
    p.q0 = 0.0;
    p.check();
    return pardrv::runFormalParallel("MBO_QL", p.max_decode_calls, pardrv::threadsArg(argc, argv),
                                     [&](unsigned s) { return runOnce(p, s); });
}
