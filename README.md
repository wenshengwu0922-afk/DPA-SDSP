# DPA-SDSP：GA+DDQN 實驗程式

本程式對應 DPA-SDSP（Damage-Propagation-Aware Selective Disassembly Sequence Planning）論文第 2–4 章。
三個案例共用同一套 EPCP 解碼器與演算法程式碼，案例於編譯時選擇。

## 1. 論文與程式對照

| 論文 | 內容 | 程式 |
|---|---|---|
| 2.2 節、表 2 | 符號定義、模型參數 | `data/case*.h`（檔頭有符號對照） |
| 公式 (1)–(4) | 目標式、期望拆卸成本 c、期望回收價值 v、殘體價值 v̄ | `src/model/epcp.hpp`：`decode()`、`profitAtStop()` |
| 公式 (5)–(8) | 拆卸失敗與破壞性拆卸機率 φ、β | 同上（逐行標註公式編號） |
| 公式 (9)–(10) | 損傷傳遞 ω、受損機率 δ | 同上 |
| 公式 (11)–(16) | 作業與幾何可行性、可拆集合 Ω(t) | `bits::canMoveOut()`、`chiN()`、`chiD()`、`opsOfPart()` |
| 公式 (17)–(20) | 序列更新、可行終止點 K(S) | `decode()`、`scanStoppingPoints()` |
| 2.2 節 (g) 性質 2 | 解碼可行性與完整性 | `tests/verify_decoder.cpp` 驗證 |
| 2.3 節、圖 2 | EPCP | `src/model/epcp.hpp` |
| 3.1 節、演算法 1 | 可行性判斷解碼與終止點掃描 | `decode()`；逐式直譯之參考實作 `decodeReference()` |
| 3.2 節、演算法 2、圖 4 | GA+DDQN 流程 Step 1–9 | `src/gaddqn/ga_ddqn.hpp`：`run()` |
| Step 2、圖 5 | 競賽選擇、OX、單點插入突變 | `tournamentSelect()`、`orderCrossover()`、`insertionMutation()` |
| Step 3 | 重複解檢查 | `run()` 內 `isDuplicate` |
| Step 4、公式 (24)–(27) | 狀態 s₁、s₂、s₃ | `stateOf()`、`extraRemovedSet()` |
| 公式 (28) | 狀態線上標準化 | `src/gaddqn/ddqn.hpp`：`RunningNorm` |
| Step 5、圖 6、圖 7 | 動作 A1、A2 | `actionA1()`、`actionA2()`、`localSwap()` |
| 公式 (29)、(30) | ε-greedy、探索率衰減 | `DDQNAgent::selectActions()`、`run()` |
| Step 6、公式 (31)–(35) | 接受準則、獎勵、Double DQN 學習 | `run()`、`DDQNAgent::train()` |
| 4.1 節、表 6 | 測試案例 | `data/case_select.hpp`（`DPA_CASE` = 1、2、3） |
| 表 7 | GA+DDQN 參數 | `gaddqn::Params` 之預設值 |
| 表 8 | 基準方法參數 | `src/baselines/*.hpp` 各 `Params` 之預設值 |
| 4.2 節、表 7、表 8 | 五個方法之參數調整（網格篩選 + 確認） | `apps/run_tuning.cpp`、`scripts/table_tuning.py` |
| 4.3 節、表 10–12、圖 10–11 | 方法比較 | `apps/run_comparison.cpp`、`scripts/table_comparison.py`、`scripts/plot_convergence.py` |
| 4.4 節、表 13、圖 12 | 消融分析 | `apps/run_ablation.cpp`（變體見 `ablationVariants()`）、`scripts/table_ablation.py` |
| 4.5 節、表 14–15、圖 13 | 問題特性分析 | `apps/run_problem_analysis.cpp`、`scripts/table_problem_analysis.py` |
| 附錄 A–C | 三案例之零件、liaison、作業與干涉資料 | `data/case1_flashlight.h`、`case2_ceiling_fan.h`、`case3_desk_fan.h` |

## 2. 目錄

```
data/        三個案例之資料（論文表 3、表 4、附錄 A–C）與案例選擇
src/model/   DPA-SDSP 模型：EPCP 解碼與終止點掃描（第 2 章、演算法 1）
src/gaddqn/  GA+DDQN（第 3 章、演算法 2）
src/baselines/  QL-PSO、QL-GA、DMACO、MBO-QL（第 4 章基準方法）
src/common/  第 4 章共用設定：隨機種子、平行執行、輸出格式
apps/        第 4 章各節實驗之主程式
tests/       解碼器驗證
scripts/     表格統計與圖（Python）
legacy/      整理前之原始研究程式（未修改；論文結果原以此版本執行）
```

## 3. 編譯

需求：C++20 編譯器、CMake ≥ 3.18、LibTorch（GA+DDQN 之 DDQN 使用）。論文結果以 Windows 11、
MSVC（Visual Studio 2022，Release）編譯取得。

```powershell
cmake -S . -B build -DCMAKE_PREFIX_PATH=D:/libtorch_cuda
cmake --build build --config Release
```

每支程式依案例各建一個執行檔，例如 `run_comparison_case1`、`run_comparison_case2`、`run_comparison_case3`。

## 4. 重現第 4 章

所有輸出寫入 `results/<案例>/`。下列指令之最後一個數字為同時執行之 seed 數（執行緒數）。

```powershell
# 解碼器驗證（案例 1 列舉 189,568 條可行序列，最佳值 = 表 6 之 BKS 97.2234）
.\build\Release\verify_decoder_case1.exe

# 4.2 節　表 7、表 8：五個方法之參數調整（案例 3、E_max = 10,000；可中斷後重跑續接）
.\build\Release\run_tuning_case3.exe all 10000 8
python scripts\table_tuning.py results\case3_desk_fan\tuning
#   選定參數填入 gaddqn::Params 與 src/baselines/<方法>.hpp 之 Params 預設值

# 4.3 節　表 10–12：五個方法 × 論文表 6 之三個 E_max × 30 seeds
.\build\Release\run_comparison_case1.exe all all 8
.\build\Release\run_comparison_case2.exe all all 8
.\build\Release\run_comparison_case3.exe all all 8
python scripts\table_comparison.py results\case3_desk_fan
python scripts\plot_convergence.py results\case2_ceiling_fan --budget 2000     # 圖 10
python scripts\plot_convergence.py results\case3_desk_fan --budget 40000      # 圖 11

# 4.4 節　表 13、圖 12：9 個變體 × seeds 6001–6050，E_max = 10,000
.\build\Release\run_ablation_case3.exe 10000 8
python scripts\table_ablation.py results\case3_desk_fan\ablation_B10000_runs.csv

# 4.5 節　表 14、表 15、圖 13：38 個情境 × seeds 8001–8010，E_max = 20,000
.\build\Release\run_problem_analysis_case3.exe 20000 8 10
python scripts\table_problem_analysis.py results\case3_desk_fan\problem_analysis_B20000_runs.csv

# 圖 10–13 之 Excel 版（Excel 原生圖表，貼入 Word 為向量圖，不會有顆粒感）
python scripts\excel_figures.py results          # 輸出 results\figures_excel.xlsx
```

Python 套件：numpy、pandas、scipy、matplotlib、openpyxl。

## 5. 隨機種子

| 用途 | seeds |
|---|---|
| 調參篩選（4.2 節） | 1001–1010 |
| 調參確認（4.2 節） | 2001–2030 |
| 方法比較（4.3 節） | 12345, 23456, 34567, 45678, 56789, 67890, 78901, 89012, 90123, 13579, 24680, 35791, 46802, 57913, 68024, 79135, 80246, 91357, 10468, 21579, 32680, 43791, 54802, 65913, 76024, 87135, 98246, 19357, 20468, 31579 |
| 消融分析（4.4 節） | 6001–6050 |
| 問題特性分析（4.5 節） | 8001–8010 |

## 6. 注意事項

- **評估次數**：每呼叫一次 `decode()`（演算法 1）即為一次評估，包含初始族群、重複解取代與局部搜尋；
  五個方法皆於評估次數達 E_max 時停止。
- **終止點**：五個方法共用同一終止點掃描，k 由 k_min(S) 掃描至 n，取 f(S, k) 最大者，並列時取最小之 k。
- **跨平台重現**：C++ 標準規定 `std::mt19937` 之輸出，但 `uniform_int_distribution`、`shuffle`、
  `discrete_distribution` 之實作由各標準函式庫決定；編譯器是否合併乘加運算（FMA）也會改變浮點捨入。
  因此以其他編譯器或編譯選項執行時，結果在統計上相當，但不與論文逐位元相同。
- **與原始程式之一致性**：本架構已與 `legacy/` 原始程式以相同編譯器、相同 seeds 比對，輸出逐位元相同：
  方法比較五個方法（三個案例，案例 1、2 為論文之全部 E_max，案例 3 為 E_max = 2,000／10,000）、
  消融九個變體（seeds 6001–6030、E_max = 1,000）、問題特性分析三十八個情境（E_max = 1,000）。
- **參數調整**（4.2 節）：五個方法使用同一程序。案例 3、E_max = 10,000。
  階段 1 以網格篩選（seeds 1001–1010，依平均值排序）：完整網格 ≤ 2,500 組者一次執行
  （QL-GA 1,296、DMACO 768、MBO-QL 2,022），超過者先調搜尋參數、再調學習參數
  （GA+DDQN 840 + 729，重複解檢查固定啟用；QL-PSO 720 + 384）。階段 2 將前 5 名以 seeds 2001–2030 重新執行，
  做 Friedman 檢定與 Wilcoxon-Holm 檢定，平均值最高者為選定參數。候選水準見 `apps/run_tuning.cpp` 檔頭。
  GA+DDQN 實際採用之參數為表 7（調參前之設定：p_c 0.5、p_m 0.9、n_T 5、Δs 2、p_ls 1、γ 0.5、α 10⁻³、
  ε₀ 0.5、ε_min 0.05、h 100），`run_tuning` 之 GA+DDQN 結果供參數穩健性比較；基準方法採用調參所得參數（表 8）。
  整理前之調參程式保留於 `legacy/`，本架構不使用。
