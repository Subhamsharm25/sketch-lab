### E1 - Count-Min Sketch: frequency error vs memory (Zipf workload)

| Width x Depth | Sketch memory | Mean overestimate | Mean err / N | Max err | Underestimates |
|---|---|---|---|---|---|
| 128 x 5 | 5.0 KiB | 1558.6 | 3.12e-03 | 12909 | 0 |
| 256 x 5 | 10.0 KiB | 664.3 | 1.33e-03 | 2957 | 0 |
| 512 x 5 | 20.0 KiB | 278.2 | 5.56e-04 | 1603 | 0 |
| 1024 x 5 | 40.0 KiB | 113.2 | 2.26e-04 | 751 | 0 |
| 2048 x 5 | 80.0 KiB | 44.0 | 8.81e-05 | 342 | 0 |
| 4096 x 5 | 160.0 KiB | 16.0 | 3.20e-05 | 114 | 0 |

_Exact counter baseline (all results identical): 564.3 KiB._

### E2 - Count-Min Sketch: top-20 heavy-hitter recall vs memory

| Width x Depth | Sketch memory | Heavy-hitter recall | Precision |
|---|---|---|---|
| 128 x 5 | 5.0 KiB | 0.830 | 0.830 |
| 256 x 5 | 10.0 KiB | 0.980 | 0.980 |
| 512 x 5 | 20.0 KiB | 0.980 | 0.980 |
| 1024 x 5 | 40.0 KiB | 1.000 | 1.000 |
| 2048 x 5 | 80.0 KiB | 1.000 | 1.000 |
| 4096 x 5 | 160.0 KiB | 1.000 | 1.000 |

### E3 - HyperLogLog: cardinality error vs memory (50000 distinct keys)

| Precision p | Registers (= bytes) | Observed mean rel. error | Theory 1.04/sqrt(m) |
|---|---|---|---|
| 4 | 16 | 0.1879 | 0.2600 |
| 6 | 64 | 0.0983 | 0.1300 |
| 8 | 256 | 0.0421 | 0.0650 |
| 10 | 1024 | 0.0223 | 0.0325 |
| 12 | 4096 | 0.0117 | 0.0163 |
| 14 | 16384 | 0.0095 | 0.0081 |

_Exact distinct-set baseline: 390.6 KiB._

### E4 - Count-Min Sketch: probabilistic bound holds

With eps = 0.001, delta = 0.01 (so width x depth = 2719 x 5), the eps*N error bound held for **100.000%** of items on average (min 100.000%), comfortably above the 1 - delta = 99% the theory guarantees.
