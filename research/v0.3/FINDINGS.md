# V0.3 RDO-JEPA: negative result is retained

Protocol: synthetic three-view trajectories, 768 training trajectories and 256 each ID/OOD evaluation trajectories; 8 steps, 180 optimizer steps, worlds 2026/2027 and model seeds 0/1. Physical-state probes are fitted only on training trajectories; labels never enter model optimization. Fixed training state variance normalizes test errors. Four variants, 16 fits, 2880 optimizer steps. CPU, PyTorch 2.10.0.

| Variant | Parameters | Rep R2 | Dynamics R2 | ID 8 NMSE | OOD 8 NMSE |
|---|---:|---:|---:|---:|---:|
| shared | 17460 | .9064 | .9064 | .1307 | .3397 |
| joint | 18556 | .9176 | .6915 | .3646 | .6878 |
| detached | 18556 | .9090 | .6830 | .3471 | .6786 |
| adaptive | 18556 | .9048 | .7293 | .3099 | .6568 |

All variants respond to action permutation, but the bridge degrades state readout and rollout performance. Detachment has only a modest mean effect relative to joint training. Adaptive variance gating improves the detached variant's mean rollout error but not the shared baseline. No general causal or statistical significance claim: only two world seeds and two initializations each, a single training budget, and no real sensor data. Shared vs split is not parameter-matched; split variants are. Shared is the recommended reference, not proof of architectural superiority. Next: residual/identity-initialized bridge; state-sufficiency objective using a latent inverse bridge; compare with matched regularization and a width-matched shared model; increase seeds and evaluate nonlinear/stochastic environments before promoting.

These results are from the locally tested implementation. The remote repository was initialized separately via GitHub API; archived local history and individual raw run records are in the local V0.3 release bundle.
