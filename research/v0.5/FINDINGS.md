# V0.5 CPU ablations

8 fits, 180 optimizer steps each, 40,514 parameters each. Two paired world/model seeds (2026/0 and 2027/1); train/calibration/test 512/96/128 independent synthetic trajectories, horizon 8. Four variants, equal parameter counts. Test results are means of two runs; no significance claim.

| History | Adaptive | State R2 | One-step state R2 | Next-window label accuracy | Simultaneous latent coverage |
|---|---|---:|---:|---:|---:|
| yes | yes | .94803 | .81355 | .15723 | .91406 |
| yes | no | .94572 | .54084 | .30811 | .92188 |
| no | yes | .94811 | .82414 | .15527 | .93750 |
| no | no | .94504 | .54099 | .33105 | .88672 |

Adaptive balancing improved the mean one-step state readout but reduced label accuracy. Temporal attention did not improve the adaptive variant over the equal-parameter diagonal attention baseline. Current environment is almost fully observable; evaluate partially observable worlds before concluding temporal attention is unnecessary. Coverage is on held-out exchangeable trajectories in latent coordinates using observed contexts, not rollout or OOD calibration. No real language or external pretrained weights, no hardware execution. 29 CPU tests passed locally. Full individual records in local archive.
