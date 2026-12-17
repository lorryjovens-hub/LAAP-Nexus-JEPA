# V0.7 research results — synthetic CPU

Planning: three seeds, 20 starts per seed, one shared goal per seed/scenario, 24^3=13,824 product states, 72 local states, 3,000 attempted actions per task. Six methods/scenarios, 60 tasks each; same starts and goal across methods in each scenario. Both scenarios use 12 local actions; coupled adds simultaneous increment. Search attempts include invalid actions. Compiler checks count local table entries plus reverse-edge relaxations; audit counts are full local table-entry scans for compile and planner construction, excluding digest, cost-partition scans, Python overhead and replay. Costs are different operations, not FLOPs; no wall-time speedup claim.

| Scenario | Method | Solved/60 | Search checks | Compile checks | Audit entries |
|---|---|---:|---:|---:|---:|
| independent | zero | 0 | 180000 | 0 | 0 |
| independent | uniform | 60 | 7116 | 4968 | 5184 |
| independent | portfolio | 60 | 7116 | 14904 | 15552 |
| coupled | zero | 2 | 179005 | 0 | 0 |
| coupled | uniform | 16 | 150408 | 5400 | 5616 |
| coupled | portfolio | 31 | 111310 | 16200 | 16848 |

Uniform allocation is sufficient in the separable fixture. Portfolio improves completion under shared-action coupling, with higher compile/audit cost. The baseline's failures are budget exhaustion, not unsolvability. On a 5x5 product graph, tests compare certified and zero-heuristic optimal lengths exhaustively, check consistency and reject wrong digests, invalid tables and excessive cost allocation. No proof of runtime scaling for arbitrary graphs; known local operators are strong assumptions.

Invariance: 3 model/data seeds, 2 variants each (976 trainable parameters), 240 optimizer steps each, 1,024 train/512 test state transitions. Randomly split eight orthogonal signed-permutation frames four/four. Both models receive the same canonical actions and paired observations; only calibrated model uses F^T. Labels used only for linear probes. Mean unseen-frame state R2: raw -1.30997, calibrated .99922; next-state R2: raw -.09708, calibrated .99082; across-frame latent variance .17757 vs 0. Zero variance across frames is expected by construction and not a learned discovery. Strong structural prior, not uncalibrated cross-body transfer. Raw baseline is intentionally not given frame identity, so it cannot generally recover canonical orientation. No real robot, Lean corpus or pretrained model used.

Proof dependency IR tested against synthetic DAG only. No proof promotion, no novel theorem claim. 42 local CPU tests after dependency IR addition. Individual results in results.json.
