# V0.4 results (CPU synthetic research)

Residual bridge: 4 variants x 2 worlds x 2 seeds, 180 steps each; identical V0.3 synthetic protocol. Means:

| Model | Params | Dynamics R2 | ID NMSE step 8 | OOD NMSE step 8 |
|---|---:|---:|---:|---:|
| shared | 17460 | .90644 | .13070 | .33967 |
| plain | 18556 | .69155 | .36457 | .68785 |
| residual | 18556 | .90906 | .15198 | .36975 |
| residual_cycle | 18628 | .89807 | .12605 | .33408 |

Plain vs residual is parameter-matched, but shared and cycle are not. Cycle is promising, not a statistically established improvement. Shared remains the reference.

Stochastic dynamics: four frozen encoders (2 worlds x 2 seeds), 180 encoder steps and 300 steps per 1-/2-component head; stochastic sign perturbation, OOD amplifies it. Means:

| Components | ID NLL | ID 8-step energy | ID 90% coverage | OOD 8-step energy | OOD 90% coverage |
|---|---:|---:|---:|---:|---:|
| 1 | -4.79342 | .98817 | .87842 | 1.29132 | .77612 |
| 2 | -5.38638 | .98330 | .85498 | 1.30204 | .72900 |

Latent NLL is only compared within the same frozen encoder. Energy score in standardized physical coordinates (lower better). Marginal 90% intervals are not calibrated; coverage deteriorates under shift. Mixture head has more parameters. No superiority claim.

End-to-end demo: 100 steps each in two stages, 128 train/32 test trajectories, rendered synthetic RGB/waveform/quantized tokens, frozen latent heads; held-out state probe R2 .43153, coarse latent MSE .04615. A proposal was generated but no action executed. No real language or audio competence demonstrated. Threshold illustrative, no real safety certification. The dense expert mixture is not sparse MoE. No MUG verification, continuous production training, official SADL/SIGReg reproduction or multi-GPU training. Full local raw JSON records included in the archive.
