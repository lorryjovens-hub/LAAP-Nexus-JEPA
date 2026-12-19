# V1.0 CC-JEPA — action diversity, counterfactuals and continuous state

Three seeds (0,1,2), 3 variants, 180 AdamW steps each, 8,445 trainable parameters, 768 training contexts, 512 ID and 512 shifted contexts per seed. Two synthetic position sensor views with missing-view masks, four history observations and hidden velocity. Expert condition repeats one feedback action three times per context, diverse samples three actions at the same context, paired adds a contrast loss to the identical diverse data. Equal label slots and updates, but expert has fewer unique action outcomes. This compares coverage of interventions, not equal unique-information budgets. The action distribution changes only in training; evaluation is shared. OOD doubles initial position range; it is not an unseen equation/body. Mean over three seeds, no statistical significance claim.

| Variant | ID state MSE | OOD state MSE | OOD action-effect MSE | OOD one-step goal regret |
|---|---:|---:|---:|---:|
| Expert | .1829019 | .2784676 | .0873509 | .6321377 |
| Diverse | .0009912 | .0109817 | .0001740 | .0008876 |
| Paired | .0009819 | .0108401 | .0001578 | .0009866 |

Closed-loop 12-step control, 128 independently sampled shifted contexts per seed. Mean absolute state (across steps and contexts): zero .5217995, proportional .1798268, greedy simulator oracle .1151102, expert-trained predictor 2.4823197, diverse .1184208, paired .1195575. Final mean abs state: zero .1805997, proportional .0477930, oracle .0228436, expert 3.4553382, diverse .0241087, paired .0249850. Diverse and paired both beat proportional here; paired contrast does not clearly improve closed-loop control. Oracle uses hidden velocity, not a fair information-matched learned comparator. Control evaluation added after first prediction study; exploratory, not independent architecture confirmation. No real hardware, pretrained model, long-horizon counterfactual latent rollout, or proof training. 56 CPU tests passed. The stream demo checks snapshot equality and heuristic events on 4 frames only; no throughput claims.
