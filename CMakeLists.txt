cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(DPA_SDSP_GA_DDQN LANGUAGES CXX)

# -----------------------------------------------------------------------------
#  DPA-SDSP / GA+DDQN — experiment programs for Section 5 of the paper
#  One executable is built per program and test case (selected by DPA_CASE; see data/case_select.hpp):
#    run_comparison_case1/2/3        Section 5.3  algorithm comparison (Tables 10–12, Figs. 10–11)
#    run_ablation_case3              Section 5.4  ablation analysis (Table 13, Fig. 12)
#    run_problem_analysis_case3      Section 5.5  problem characteristic analysis (Tables 14–15, Fig. 13)
#    run_tuning_case3                Section 5.2  parameter tuning of the baselines (Table 8)
#    verify_decoder_case1/2/3        decoder verification (enumerated BKS of Case 1)
#  The reported results were obtained with MSVC (Visual Studio 2022, Release) + LibTorch.
# -----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(WIN32 AND NOT CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH "D:/libtorch_cuda")      # LibTorch installation path; override with -DCMAKE_PREFIX_PATH=...
endif()
find_package(Torch REQUIRED)

function(dpa_add_program NAME SOURCE CASES USE_TORCH)
    foreach(CASE ${CASES})
        set(TGT ${NAME}_case${CASE})
        add_executable(${TGT} ${SOURCE})
        target_compile_definitions(${TGT} PRIVATE DPA_CASE=${CASE})
        target_include_directories(${TGT} PRIVATE ${CMAKE_SOURCE_DIR}/data)
        if(USE_TORCH)
            target_link_libraries(${TGT} PRIVATE "${TORCH_LIBRARIES}")
        endif()
        if(MSVC)
            target_compile_options(${TGT} PRIVATE /utf-8 /bigobj /Zc:__cplusplus)
            target_compile_definitions(${TGT} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
            if(USE_TORCH)
                file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
                add_custom_command(TARGET ${TGT} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:${TGT}>)
            endif()
        endif()
    endforeach()
endfunction()

dpa_add_program(run_comparison       apps/run_comparison.cpp       "1;2;3" ON)
dpa_add_program(run_ablation         apps/run_ablation.cpp         "3"     ON)
dpa_add_program(run_problem_analysis apps/run_problem_analysis.cpp "3"     ON)
dpa_add_program(verify_decoder       tests/verify_decoder.cpp      "1;2;3" OFF)
dpa_add_program(run_tuning           apps/run_tuning.cpp           "3"     ON)
