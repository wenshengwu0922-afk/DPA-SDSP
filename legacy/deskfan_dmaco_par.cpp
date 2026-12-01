// ============================================================================
//  DMACO formal run, 30 seeds with T concurrent runs (default 8)
//  algorithm / parameters / seeds / output format = deskfan_dmaco_tuned_rank1.cpp
//  .\build\Release\deskfan_dmaco_par.exe [budget=40000] [threads=8]
// ============================================================================
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include "dmaco_core_trace.hpp"
#include "par_driver.hpp"

#define main deskfan_dmaco_sequential_main
#include "deskfan_dmaco_tuned_rank1.cpp"
#undef main

int main(int argc, char** argv) {
    Params p;                                  // = deskfan_dmaco_tuned_rank1.cpp
    p.n_ants = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<size_t>(stoul(argv[1])) : 40000;
    p.alpha = 1.5;  p.beta = 2.0;
    p.gamma = 0.2;
    p.rho   = 0.05;
    p.omega = 50.0;
    p.r1_0 = 0.3; p.r1_G = 0.1;
    p.r2_0 = 1.0; p.r2_G = 0.5;
    p.r3_0 = 0.7; p.r3_G = 0.7;
    (void)heuristicEta();                      // build the shared static table before the threads start
    return pardrv::runFormalParallel("DMACO", p.max_decode_calls, pardrv::threadsArg(argc, argv),
                                     [&](unsigned s) { return runOnce(p, s); });
}
