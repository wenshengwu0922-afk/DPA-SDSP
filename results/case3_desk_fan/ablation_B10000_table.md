| Group | Variant | Setting | Mean | Std | Failures | BKS hits | p value |
|---|---|---|---:|---:|---:|---:|---:|
| Component | GA+DDQN | DDQN selects from 𝒜={A1,A2} | 373.744 | 0.047 | 0 | 9 | — |
| Component | No state | s̃ ≡ 0 | 372.445 | 4.442 | 4 | 9 | 0.152 |
| Component | Random selection | A1, A2 with 50% probability each | 373.577 | 0.974 | 1 | 3 | 0.010 |
| Component | A2 only | 𝒜={A2} | 372.910 | 0.892 | 0 | 0 | <0.001 |
| Component | A1 only | 𝒜={A1} | 360.986 | 7.694 | 46 | 0 | <0.001 |
| Component | GA backbone | p_ls = 0 | 359.016 | 5.480 | 48 | 0 | <0.001 |
| Component group Friedman p = <0.001 |  |  |  |  |  |  |  |
| State | Drop s₃ | s = [s₁,s₂] | 373.757 | 0.041 | 0 | 14 | — |
| State | Drop s₁ | s = [s₂,s₃] | 373.743 | 0.051 | 0 | 11 | — |
| State | Drop s₂ | s = [s₁,s₃] | 373.421 | 2.316 | 1 | 13 | — |
| State group Friedman p = 0.325 |  |  |  |  |  |  |  |
