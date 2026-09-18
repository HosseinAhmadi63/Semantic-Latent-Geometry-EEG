# Result schema

`window_predictions.csv` contains fold, subject, session, trial, phase, modality, concept, target, probability, prediction, and selected threshold.

`session_metrics.csv` contains one row per subject-session and modality with balanced accuracy, bootstrap interval, permutation p-value, threshold, and window count.

`phase_event_metrics.csv` contains the sensitivity analysis obtained by averaging probabilities across overlapping windows within each trial-phase event.

`pruning.csv` contains subject-session, phase, modality, threshold, retained count, retained fraction K, and the ordered survivor indices.

`ssi.csv` contains modality and overall signed trapezoidal SSI. `mean_kr.csv` contains the global retained-fraction covariate. `cmo.csv` contains stable-set Jaccard overlap for every subject-session, threshold, and modality pair.

Trait outputs carry explicit `session_compatibility` or `participant_level` units. Published source values and common-protocol reruns always occupy different files.
