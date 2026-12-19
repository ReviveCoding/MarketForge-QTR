# Development comparisons

The [research charter](research_charter.md) asks whether multi-market pretraining improves calibrated market making after execution costs and inventory constraints. The unit of inference is an instrument on a trading day.

| ID | Comparison | Question |
| --- | --- | --- |
| P1 | M3T-SSL vs M3T-SUP | What changes when pretraining precedes supervised fitting? |
| P2 | M3T-EPT-CAL vs M3T-SUP | What does the full economic post-training and calibration path add? |
| P3 | M3T-EPT-CAL vs XGBoost | How do the predictors compare under a common controller? |
| P4 | M3T controller vs AS/GLFT | How does the learned controller compare with the analytical baselines? |

The [v2 record](../PLAN.md) explains the corrected targets, replay eligibility and limits on formal inference. Keep TEST and FINAL_LOCKBOX out of training, calibration, model selection and controller tuning.

The original eight hypotheses and their decision thresholds belong to the private frozen protocol. This public summary cannot substitute for that protocol in a freeze or final evaluation. Any change to the frozen hypotheses requires a new freeze identity.
