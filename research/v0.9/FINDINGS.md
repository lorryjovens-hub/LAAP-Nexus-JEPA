# V0.9 — finite dictionary operator search and exact sufficient certificates

Five seeds (0..4), four known-to-simulator scalar polynomial families (linear, cubic, coupled, cancellation). 96 independently sampled training transitions per world with Gaussian target noise std .012, train support [-.6,.6]. Independent 96 clean validation trajectories (8 steps, same support), independent 256 ID and 256 wider-support OOD trajectories each (20 steps; OOD starts and actions uniform [-1,1]). Validation chooses structure by rollout MSE plus 2e-5 per term. 22 candidates per world/seed, 440 candidate fits; plus 40 baseline fit calls (linear is a repeated candidate). 100 variant-world-seed evaluations, not 100 unique trained neural models. Each variant shares training data and splits. All results below means over 20 paired cases; no significance claim.

| Method | ID MSE | OOD MSE | Simple certificate passes | Refined certificate passes |
|---|---:|---:|---:|---:|
| Linear | .0001193664 | .0004219708 | 20/20 | 20/20 |
| Dense 8-term | .0000315120 | .0002997873 | 14/20 | 18/20 |
| Structure search | .0000083796 | .0000309937 | 15/20 | 20/20 |
| Simple certificate selection | .0001020330 | .0003007795 | 20/20 | 20/20 |
| Refined certificate selection | .0000083796 | .0000309937 | 15/20 | 20/20 |

The simple certificate rejected all five cancellation-world selected candidates; the refined check recovered all five, selecting the same operators as unconstrained selection in all 20 cases. Cancellation-world mean OOD MSE .0011093863 with simple vs .0000302430 with refined selection. No fallback or observed box violations or divergence in any variant. Thus certificates do not demonstrate empirical safety improvement in this fixture; they establish a sufficient exact bound for accepted expressions. The interval method was added after observing the simple-bound failure; these are exploratory results on the same seeds, not an independent confirmation. The cubic family selected linear in all five seeds (limited support, noise and penalty), so exact structure recovery is not universal. Dictionary contains the true supports by construction, clean validation is idealized, and OOD is only support expansion, not unseen equations or real sensors. Certificate assumes bounded inputs and exact arithmetic; it does not verify the simulator or neural residuals. The candidate search is bounded classical polynomial fitting, not proof discovery or recursive self-improvement. 52 CPU tests passed locally. Full records in local archive.
