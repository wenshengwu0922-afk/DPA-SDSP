# DPA-SDSP: GA+DDQN

This repository contains the C++ implementation and experimental data for Damage-Propagation-Aware Selective Disassembly Sequence Planning (DPA-SDSP). A genetic algorithm with Double Deep Q-Networks (GA+DDQN) is evaluated against QL-PSO, QL-GA, DMACO, and MBO-QL. All five methods share the same EPCP decoder and stopping-point evaluation procedure.

## 1. Repository structure

```text
apps/           Experiment executables
data/          Product instances and case selection
src/model/     EPCP model, decoder, and stopping-point evaluation
src/gaddqn/    GA+DDQN and Double DQN agent
src/baselines/ QL-PSO, QL-GA, DMACO, and MBO-QL
src/common/    Shared experimental settings and output utilities
scripts/       Statistical analysis and plotting scripts
tests/         Decoder verification
results/       Experimental data and analysis outputs
legacy/        Historical research implementations and analysis scripts
```

## 2. Correspondence with the manuscript

| Manuscript | Description | Implementation |
|---|---|---|
| Section 3.1, Table 2 | Model notation and parameters | `data/case*.h` |
| Eqs. (1)–(4) | Objective, expected disassembly cost, recovery value, and residual product value | `src/model/epcp.hpp`: `decode()`, `profitAtStop()` |
| Eqs. (5)–(8) | Disassembly failure and destructive disassembly probabilities | `src/model/epcp.hpp` |
| Eqs. (9)–(10) | Damage propagation and component damage probabilities | `src/model/epcp.hpp` |
| Eqs. (11)–(16) | Operational and geometric feasibility | `bits::canMoveOut()`, `chiN()`, `chiD()`, `opsOfPart()` |
| Eqs. (17)–(20) | Sequence updates and feasible stopping points | `decode()`, `scanStoppingPoints()` |
| Section 3.2, Fig. 2 | Expected recovery profit evaluation (EPCP) | `src/model/epcp.hpp` |
| Algorithm 1 | Feasibility-based decoding and stopping-point evaluation | `decode()`, `decodeReference()` |
| Algorithm 2, Fig. 4 | GA+DDQN procedure | `src/gaddqn/ga_ddqn.hpp`: `run()` |
| Fig. 5 | Tournament selection, order crossover, insertion mutation | `tournamentSelect()`, `orderCrossover()`, `insertionMutation()` |
| Eqs. (24)–(27) | State features | `stateOf()`, `extraRemovedSet()` |
| Eq. (28) | Online state standardization | `src/gaddqn/ddqn.hpp`: `RunningNorm` |
| Figs. 6–7 | Actions A1 and A2 | `actionA1()`, `actionA2()`, `localSwap()` |
| Eqs. (29)–(30) | Epsilon-greedy policy and exploration decay | `DDQNAgent::selectActions()`, `run()` |
| Eqs. (31)–(35) | Acceptance criterion, reward, and DDQN learning | `run()`, `DDQNAgent::train()` |
| Table 6, Appendices A–C | Product instances | `data/` |
| Tables 7–9 | Parameter tuning and ANOVA | Original tuning records, `legacy/`, `apps/run_tuning.cpp` |
| Tables 10–12, Figs. 10–11 | Algorithm comparison | `apps/run_comparison.cpp` |
| Table 13, Fig. 12 | Ablation analysis | `apps/run_ablation.cpp` |
| Tables 14–15, Fig. 13 | Problem characteristic analysis | `apps/run_problem_analysis.cpp` |

## 3. Requirements and build instructions

- C++20 compiler
- CMake 3.18 or later
- LibTorch
- Python with NumPy, pandas, SciPy, Matplotlib, openpyxl, and statsmodels (the latter for historical ANOVA analysis)

The reported experiments were conducted using Windows 11, MSVC (Visual Studio 2022, Release configuration), and LibTorch.

From the repository root, run:

```powershell
cmake -S . -B build -DCMAKE_PREFIX_PATH=D:/libtorch_cuda
cmake --build build --config Release
```

Replace `D:/libtorch_cuda` with the local LibTorch installation path. The case is selected at compile time using `DPA_CASE`. Separate executables are generated for the supported cases.

```powershell
python -m pip install numpy pandas scipy matplotlib openpyxl statsmodels
```

## 4. Test instances

| Case | Product | Components | Liaisons | Operations | Best-known objective value | Evaluation budgets |
|---|---|---:|---:|---:|---:|---|
| 1 | Flashlight | 12 | 11 | 11 | 97.2234 (exact) | 200, 300, 400 |
| 2 | Ceiling fan | 26 | 26 | 18 | 830.1420 | 1,000, 1,500, 2,000 |
| 3 | Desk fan | 52 | 63 | 44 | 373.7899 | 10,000, 20,000, 40,000 |

## 5. Parameter tuning

The default parameters in `src/gaddqn/ga_ddqn.hpp` and `src/baselines/*.hpp` are the settings used for the reported algorithm comparisons. Running the tuning executable does not automatically replace these defaults.

### GA+DDQN: original tuning (Tables 7 and 9)

The original tuning experiments were conducted on Case 3 with an evaluation budget of 10,000 and seeds 1001–1010. Stage 1 used a full factorial design of 1,680 configurations. Stage 2 used an L27 orthogonal array with the best Stage 1 configuration fixed. The selected Stage 2 setting is the first-ranked configuration of the `rm1` experiment, which clips negative rewards to zero.

The original tuning was performed during development of the seven-feature, two-action GA+DDQN. The selected parameter settings were retained in the final three-feature, two-action implementation.

The archived design matrices, individual runs, rankings, ANOVA outputs, and analysis reports are located in:

```text
results/case3_desk_fan/tuning/GA_DDQN_original/
```

In particular:

- `tune7s2a_p1_B10000_runs.csv`: 16,800 Stage 1 runs.
- `tune7s2a_p1_B10000_anova.csv`: ANOVA results corresponding to Table 9.
- `tune7s2a_p1_B10000_ranked.csv`: Stage 1 rankings.
- `tune7s2a_p2_B10000_rm1_design.csv`: L27 design.
- `tune7s2a_p2_B10000_rm1_runs.csv`: 270 Stage 2 runs.
- `tune7s2a_p2_B10000_rm1_ranked.csv`: Stage 2 rankings used for parameter selection.

The historical tuning implementation and analysis script are retained as `legacy/deskfan_tune_7s2a.cpp` and `legacy/analyze_tool/analyze_tune_7s2a.py`. The historical execution scripts may require path adjustments and the matching historical build environment.

### Baseline methods (Table 8)

All baseline tuning experiments use Case 3 and an evaluation budget of 10,000. Each candidate configuration is evaluated with seeds 1001–1010. The five highest-ranked configurations for each method are then evaluated with seeds 2001–2030. The configuration with the highest confirmation mean is selected.

| Method | Screening configurations |
|---|---:|
| QL-PSO | 720 + 384 |
| QL-GA | 1,296 |
| DMACO | 768 |
| MBO-QL | 2,022 |

```powershell
.\build\Release\run_tuning_case3.exe QL_PSO 10000 8
.\build\Release\run_tuning_case3.exe QL_GA 10000 8
.\build\Release\run_tuning_case3.exe DMACO 10000 8
.\build\Release\run_tuning_case3.exe MBO_QL 10000 8
python scripts\table_tuning.py results\case3_desk_fan\tuning
```

The table-generation script also processes the additional GA+DDQN confirmation records if present. Its GA+DDQN selection must not be substituted for the original Table 7 parameter settings.

### Additional GA+DDQN tuning

The `GA_DDQN_s1a_*`, `GA_DDQN_s1b_*`, and `GA_DDQN_confirm_*` files in the main tuning directory document additional experiments and are not the source of the reported Table 7 parameters or Table 9 ANOVA. The archived Stage 1a data contain 1,680 configurations, whereas the current tuning executable fixes duplicate checking to enabled and generates 840 configurations. Stage 1b uses 729 configurations. These records are retained separately from the original tuning data.

## 6. Reproducing the experiments

Run experiments in a separate working copy if the archived results must remain unchanged. Output files are written to `results/<case>/`.

### Decoder verification

```powershell
.\build\Release\verify_decoder_case1.exe
```

The flashlight case has 189,568 feasible complete sequences and an exact optimal objective value of 97.2234.

### Algorithm comparison (Tables 10–12, Figs. 10–11)

```powershell
.\build\Release\run_comparison_case1.exe all all 8
.\build\Release\run_comparison_case2.exe all all 8
.\build\Release\run_comparison_case3.exe all all 8

python scripts\table_comparison.py results\case1_flashlight
python scripts\table_comparison.py results\case2_ceiling_fan
python scripts\table_comparison.py results\case3_desk_fan

python scripts\plot_convergence.py results\case2_ceiling_fan --budget 2000
python scripts\plot_convergence.py results\case3_desk_fan --budget 40000
```

### Ablation analysis (Table 13, Fig. 12)

Nine variants are evaluated with 50 seeds (6001–6050) and an evaluation budget of 10,000. In the state-feature ablation experiments, excluded features are set to zero while the network input dimension remains three.

```powershell
.\build\Release\run_ablation_case3.exe 10000 8
python scripts\table_ablation.py results\case3_desk_fan\ablation_B10000_runs.csv
```

### Problem characteristic analysis (Tables 14–15, Fig. 13)

The analysis consists of 38 scenarios evaluated with seeds 8001–8010 and an evaluation budget of 20,000.

```powershell
.\build\Release\run_problem_analysis_case3.exe 20000 8 10
python scripts\table_problem_analysis.py results\case3_desk_fan\problem_analysis_B20000_runs.csv
```

### Excel figures

```powershell
python scripts\excel_figures.py results
```

This generates `results/figures_excel.xlsx` with native Excel charts.

## 7. Random seeds

| Experiment | Seeds |
|---|---|
| Parameter screening and original GA+DDQN tuning | 1001–1010 |
| Baseline confirmation | 2001–2030 |
| Algorithm comparison | 30 fixed seeds listed below |
| Ablation analysis | 6001–6050 |
| Problem characteristic analysis | 8001–8010 |

The 30 comparison seeds are:

```text
12345, 23456, 34567, 45678, 56789, 67890, 78901, 89012, 90123, 13579,
24680, 35791, 46802, 57913, 68024, 79135, 80246, 91357, 10468, 21579,
32680, 43791, 54802, 65913, 76024, 87135, 98246, 19357, 20468, 31579
```

## 8. Reproducibility notes

- One evaluation corresponds to one call to `decode()`, including initialization, duplicate replacement, and local search. All five algorithms use the same evaluation budget.
- All methods use the same stopping-point evaluation procedure. Feasible stopping points are scanned from `k_min(S)` to `n`; the smallest stopping point is selected in the event of a tie.
- Differences in standard-library random distributions, floating-point arithmetic, compiler options, and LibTorch execution may affect exact reproducibility across platforms. Identical numerical trajectories should not be assumed across different environments.
- The `legacy/` directory preserves historical code. Use the main `apps/`, `data/`, and `src/` directories for the final algorithm implementation and the archived CSV files for the reported experimental data.
