# V0.8 — matched-count ablation of memory and structured dynamics

Three seeds (0,1,2); five variants, 160 updates each, 512 training and 256 ID/256 shifted evaluation trajectories per seed, 4-frame observation warmup, 4-step training and 12-step free rollout test. OOD changes action range from [-1,1] to [-2.5,2.5]. The known operator uses the simulator's exact action coefficient; the velocity drift is hidden. All variants have 14,337 parameters, though disabled paths have lower effective capacity. Report arithmetic means over seeds; no significance claim. Fifth variant is a post-hoc hypothesis tested on the same seed/test protocol, requiring independent confirmation.

| Memory | Operator | Isolate outgoing action | ID mean MSE | ID step 12 | OOD mean MSE | OOD step 12 |
|---|---|---|---:|---:|---:|---:|
| no | no | no | 1.77185 | 5.31813 | 2.25325 | 5.52324 |
| no | yes | no | 1.34413 | 4.94246 | 3.05696 | 10.20289 |
| yes | no | no | .29630 | .86316 | .73458 | 1.66870 |
| yes | yes | no | .32735 | 1.57406 | .81241 | 3.07509 |
| yes | yes | yes | .19934 | .92374 | .62371 | 2.19030 |

Memory jointly enables history attention and recurrent carry, so individual effects are not identified. The unisolated fixed operator is worse at the final horizon than direct memory prediction. Isolating the known immediate action effect improves the average error relative to direct memory but not final-horizon error. This is a candidate, not a proven general architecture improvement. Evaluation is observable position MSE, not latent JEPA performance or closed-loop control. The first 12 configurations were rerun as part of the final 15-fit suite; 2400 optimizer steps in final suite. No real multimodal or pretrained weights. No proof corpus training. 47 local CPU tests passed including exact arithmetic replay mismatch and no-history checks.
