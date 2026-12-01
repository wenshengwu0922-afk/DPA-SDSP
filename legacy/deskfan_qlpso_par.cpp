// ============================================================================
//  QL-PSO formal run, 30 seeds with T concurrent runs (default 8)
//  algorithm / parameters / seeds / output format = deskfan_qlpso_tuned_rank1.cpp
//  .\build\Release\deskfan_qlpso_par.exe [budget=40000] [threads=8]
// ============================================================================
#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <set>
#include <stdexcept>
#include <fstream>
#include <string>
#include <filesystem>
#include "deskfan_decoder.hpp"
#include "par_driver.hpp"

#define main deskfan_qlpso_sequential_main
#include "deskfan_qlpso_tuned_rank1.cpp"
#undef main

int main(int argc, char** argv) {
    Params p;                                  // = deskfan_qlpso_tuned_rank1.cpp
    p.swarm_size = 100;
    p.max_decode_calls = (argc >= 2) ? static_cast<std::size_t>(std::stoul(argv[1])) : 40000;
    p.exchange_rate = 0.10;
    p.gbest_ox_rate = 0.80;
    p.K = 30;
    p.alpha = 0.001;
    p.gamma = 0.80;
    p.epsilon = 0.20;
    p.dedupe_merge = false;
    return pardrv::runFormalParallel("QL_PSO", p.max_decode_calls, pardrv::threadsArg(argc, argv),
                                     [&](unsigned s) { return runOnce(p, s); });
}
