# Notes for the author: where prose depends on numbers

Generated from `D:\Data\vball-ghost-defender\derived\results`. Regenerate with `scripts\make_paper.py`; do not edit numbers in paper.md by hand.

## 1. Template placeholders (paper/templates/*.md)

Edit wording freely in the templates; keep the `{{key}}` placeholders. Unknown keys raise an error at build time.

- **00_front.md**: `abstract_gain` = Under the model, the ghost raises the expected dig probability at R = 1.0 m by 1.8 pp (95% CI 1.4 to 2.2) (naive in-sample 2.9 pp (95% CI 2.4 to 3.4)); this is a model-internal estimate, not an observed change in digs., `abstract_imitation` = Most of it is imitation of average positioning: a context-only imitation baseline captures 81% of the gain, and the ghost beats it by 0.36 pp (95% CI 0.16 to 0.62), a margin whose sign whole-pipeline seed reruns do not reproduce (mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs))., `abstract_realised` = Scored at the ball's observed arrival point instead, the ghost changes the dig probability by -2.6 pp (95% CI -3.5 to -1.9) over all 547 usable arrivals (biased towards the actual positions, because a touched ball's arrival label is the toucher's feet) and by -0.4 pp (95% CI -2.8 to 2.1) over the 73 independent arrivals from 41 videos., `n_rows` = 900, `n_videos` = 54, `radii` = 0.5, 1, 1.5, 2, `story_hindsight` = In hindsight, on the 18 balls that, by eye, landed on the floor inside the court (a small sample), the nearest digger stood a median 2.01 m from the landing, and a shift of at most 1 m would have put a digger on the landing spot in 22% of them (95% CI 5 to 41%); this uses the outcome and bounds what positioning could save rather than predicting it., `story_read` = Reading the attack with temporal kinematics and an offset sweep (-8..+4 frames at 25 fps), no attacker, setter, block or digger-movement cue set beats a context baseline (zone, hitter's spot, block) at or before contact after multiple-testing correction. The ball's first frames after contact do: depth from +1 frame; who plays it from +1 frame; line vs cross is never called better than context. Continuous landing depth reaches held-out R^2 0.40 two frames after contact. The one body cue that carries information is pace: arm-swing kinematics predict the ball's speed off the hand (R^2 0.30 vs 0.12 for context at contact)., `story_root_cause` = The root cause is that, from a single sideline broadcast camera, where the ball arrives is not predictable before contact, and the arrival labels used for the ghost are tied to the toucher's feet and hence partly to where the defence already stood.
- **01_introduction.md**: `story_root_cause` = The root cause is that, from a single sideline broadcast camera, where the ball arrives is not predictable before contact, and the arrival labels used for the ghost are tied to the toucher's feet and hence partly to where the defence already stood.
- **02_related_work.md**: no placeholders
- **03_data.md**: `dug_share` = 60%, `kill_share` = 6%, `n_arrival_good` = 224, `n_arrival_usable` = 569, `n_rows` = 900, `n_videos` = 54, `n_zone_table` = back: 211, z2: 232, z3: 111, z4: 346
- **04_method.md**: `b3d_approx` = 204, `b3d_cam_back_m` = 23, `b3d_cam_up_m` = 10.7, `b3d_err_across` = 1.7-2.4, `b3d_err_along` = 0.15-0.57, `b3d_err_early` = 7-9, `b3d_focal` = 2103, `b3d_fps` = 52 videos at 25 fps, 2 videos at 30 fps, `b3d_good` = 80, `b3d_n` = 1070, `b3d_none` = 786, `b3d_player_height_m` = 1.82, `b3d_reach_share` = 18-26%, `ghost_arrival_model` = pool, `imitation_best` = lgbm, `kernel_source` = fit, `min_sep` = 1.0, `n_boot` = 400, `n_folds` = 5, `n_mc` = 256, `radii` = 0.5, 1, 1.5, 2
- **07_limitations.md**: `b3d_err_across` = 1.7-2.4, `b3d_err_along` = 0.15-0.57, `b3d_err_early` = 7-9, `b3d_reach_share` = 18-26%, `kill_share` = 6%, `limit_imitation` = The imitation baseline reproduces 81% of the model-internal gain at R = 1.0 m, so the ghost is better read as 'stand where an average professional team stands' than as an optimal positioning., `limit_kernel` = the fitted leak ranges from 0.19 to 0.68 across folds and the flight-time term c sits at its bound of 0 in 4 of 5 folds., `limit_value_model` = its discrimination of observed digs is not distinguishable from chance and its Brier score is worse than the base rate's (Section 5.2)., `n_arrival_usable` = 569, `n_realised_independent` = 73, `n_rows` = 900, `n_videos` = 54
- **08_reproducibility.md**: `headline_R` = 1.0, `n_boot` = 400, `n_folds` = 5, `radii` = 0.5, 1, 1.5, 2, `results_dir` = D:\Data\vball-ghost-defender\derived\results, `seed` = 0

## 2. Generated, value-conditional prose

Code: `src/vbghost/viz/paper_values.py` (abstract), `paper_results.py` (section 5), `paper_reading.py` (section 6), `paper_attack.py` (section 7, from `read/metrics.json`), `paper_hindsight.py` + `hindsight.py` (section 8, from `ghosts_hindsight.parquet`), `paper_story.py` (storyline sentences in abstract/introduction and section 10), `paper_ball3d.py` (3D-ball values in 4.13 and limitations; validation constants are marked 'from eval run, not regenerated'), helpers in `fmt.py` (`gain_sentence`, `compare_sentence`, `auc_sentence`, `direction_word`). General rules: an effect is described only when its 95% CI excludes 0 (odds ratios: excludes 1); otherwise the text says 'no reliable effect/gain'. AUCs are called better than chance only when the CI lower bound exceeds 0.5. Overlapping intervals are never ranked. Skipped or missing sections print 'not estimable' with the reason from the result file.

| Section | Source | Value now | Wording rule |
|---|---|---|---|
| 3 Data | `len(ghosts)` | 900 | count of usable spike samples |
| 3 Data | `ghosts.vid.nunique()` | 54 | matches/videos |
| 3 Data | `ghosts.arrival_usable.sum()` | 569 | rows that train/evaluate the arrival model |
| 3 Data | `arrival_usable & arr_quality=='good'` | 224 |  |
| 3 Data | `mean(next_outcome=='kill')` | 6% | quoted as the kill rate; limitation text says kills are rare |
| 3 Data | `mean(dug_strict)` | 60% |  |
| 4 Method | `metrics.config.radii` | 0.5, 1, 1.5, 2 |  |
| 4 Method | `metrics.config.headline_radius` | 1.0 |  |
| 4 Method | `metrics.n_folds` | 5 |  |
| 4 Method | `metrics.config.n_samples` | 256 | Monte-Carlo arrival draws per sample |
| 4 Method | `metrics.config.min_sep` | 1.0 |  |
| 4 Method | `metrics.config.n_boot` | 400 |  |
| 4 Method | `metrics.ghost_arrival_model` | pool |  |
| 4 Method | `metrics.kernel_source` | fit | 'prior' means the reach kernel was NOT fitted to data |
| 4 Method | `metrics.imitation.best` | lgbm |  |
| Abstract | `improvement.1.0.honest.mean_pp` | 1.8 pp (95% CI 1.4 to 2.2) | see section 5.1 rules (paper_evidence.py) |
| Abstract | `ghost_minus_imitation.1.0.mean_pp` | 0.36 pp (95% CI 0.16 to 0.62) | see section 5.1 rules (paper_evidence.py) |
| Abstract | `robustness.seed.1.0.ghost_minus_imitation` | mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs) | see section 5.1 rules (paper_evidence.py) |
| Abstract | `controls.kde_uncond.by_R.1.0.honest` | 1.8 pp (95% CI 1.4 to 2.3) | see section 5.1 rules (paper_evidence.py) |
| Abstract | `realised_arrival.by_R.1.0.independent (conclusion)` | -0.4 pp (95% CI -2.8 to 2.1) | CI entirely > 0 -> evidence for a real gain; otherwise 'the data do not show ...' |
| Abstract | `shrinkage.1.0.pooled` | 0.56 | cited as similarity of ghost moves to league-average positioning |
| 7 Limitations | `value_recalibrated.raw.auc / brier_skill` | 0.54 (95% CI 0.48 to 0.60); -0.17455212813511523 | conditional |
| 4.13 / Limitations (3D ball) | `b3d_cam_back_m` | 23 | from eval run, not regenerated |
| 4.13 / Limitations (3D ball) | `b3d_cam_up_m` | 10.7 | from eval run, not regenerated |
| 4.13 / Limitations (3D ball) | `b3d_player_height_m` | 1.82 | from eval run, not regenerated |
| 4.13 / Limitations (3D ball) | `b3d_err_along` | 0.15-0.57 | from eval run, not regenerated; rerun prints world X/Y, not along/across; real K-frame fits |eX| 1.5-2.2 m, |eY| 6.8-8.9 m |
| 4.13 / Limitations (3D ball) | `b3d_err_across` | 1.7-2.4 | from eval run, not regenerated; see b3d_err_along |
| 4.13 / Limitations (3D ball) | `b3d_err_early` | 7-9 | from eval run, not regenerated; rerun (real): median 7.4-9.0 m for K = 3-6 frames |
| 4.13 / Limitations (3D ball) | `b3d_reach_share` | 18-26% | from eval run, not regenerated; rerun (real): 18% with the full-window fit, 4-7% from 4-6 frames; 26% not reproduced |
| 4.13 / Limitations (3D ball) | `arrival3d.parquet: b3d_n` | 1070 | computed at build time |
| 4.13 / Limitations (3D ball) | `arrival3d.parquet: b3d_good` | 80 | computed at build time |
| 4.13 / Limitations (3D ball) | `arrival3d.parquet: b3d_approx` | 204 | computed at build time |
| 4.13 / Limitations (3D ball) | `arrival3d.parquet: b3d_none` | 786 | computed at build time |
| 4.13 / Limitations (3D ball) | `arrival3d.parquet: b3d_focal` | 2103 | computed at build time |
| 4.13 / Limitations (3D ball) | `arrival3d.parquet: b3d_fps` | 52 videos at 25 fps, 2 videos at 30 fps | computed at build time |
| Abstract / Introduction / Conclusion (storyline) | `read verdict (pre-contact / ball first k / pace)` | Reading the attack with temporal kinematics and an offset sweep (-8..+4 frames a... | conditional on BH-corrected cue-vs-context tests and non-overlapping R^2 CIs (paper_story.py) |
| Abstract / Introduction / Conclusion (storyline) | `hindsight summary` | In hindsight, on the 18 balls that, by eye, landed on the floor inside the court... | descriptive; always labelled hindsight |
| 5 Results | `summary_by_R.1.0.honest.mean_pp` | 1.8 pp (95% CI 1.4 to 2.2) | always labelled model-internal (scored by the value model, not by observed digs) |
| 5 Results | `improvement.1.0.naive.mean_pp` | 2.9 pp (95% CI 2.4 to 3.4) | shown as optimism only |
| 5 Results | `ghost_minus_imitation.1.0.mean_pp` | 0.36 pp (95% CI 0.16 to 0.62) | reported with seed-rerun spread; 'beats imitation' only if CI > 0 AND seed range > 0 |
| 5 Results | `robustness.seed.by_R.1.0.ghost_minus_imitation` | mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs) | spread, not a CI |
| 5 Results | `ghost_minus_imitation.1.0.imitation_share_of_gain` | 81% | quoted as share of the gain |
| 5 Results | `realised_arrival.by_R.1.0.all.mean_pp` | -2.6 pp (95% CI -3.5 to -1.9) | always reported with the bias caveat (touched balls: label = toucher's feet) |
| 5 Results | `realised_arrival.by_R.1.0.independent.mean_pp` | -0.4 pp (95% CI -2.8 to 2.1) | decisive check; positive conclusion only if CI lower bound > 0 |
| 5 Results | `value_recalibrated.raw.brier / brier_base_rate` | 0.114 (95% CI 0.103 to 0.124) vs 0.09672036311854751 | 'worse than predicting the base rate' if Brier skill < 0 |
| 5 Results | `value_recalibrated.platt` | 0.097 (95% CI 0.081 to 0.114) | recalibrated |
| 5 Results | `controls.kde_uncond.by_R.1.0.honest` | 1.8 pp (95% CI 1.4 to 2.3) | overlap with main -> 'the gain does not need attack context' |
| 5 Results | `realised_arrival.by_R.1.0.independent (conclusion)` | -0.4 pp (95% CI -2.8 to 2.1) | CI entirely > 0 -> evidence for a real gain; otherwise 'the data do not show ...' |
| 5 Results | `shrinkage.1.0.pooled` | 0.56 | cited as similarity of ghost moves to league-average positioning |
| 5 Results | `value_validation.auc` | 0.54 (95% CI 0.48 to 0.60) | AUC: 'better than chance' only if CI lower bound > 0.5 |
| 5 Results | `value_validation_in_play.auc` | 0.52 (95% CI 0.45 to 0.59) | AUC: 'better than chance' only if CI lower bound > 0.5 |
| 5 Results | `count_only_auc` | 0.51 (95% CI 0.46 to 0.56) | AUC: 'better than chance' only if CI lower bound > 0.5 |
| 5 Results | `kernel.dug.auc` | 0.60 (95% CI 0.49 to 0.71) | AUC: 'better than chance' only if CI lower bound > 0.5 |
| 5 Results | `kernel.touched.auc` | 0.82 (95% CI 0.78 to 0.86) | AUC: 'better than chance' only if CI lower bound > 0.5 |
| 5 Results | `arrival.best / best_minus_kde_zone_ll` | pool; 0.11 (95% CI 0.08 to 0.14) | zone-conditional KDE is the reference; 'improves on it' only if CI excludes 0 |
| 5 Results | `value_recalibrated.{raw,isotonic,platt}` | table | Brier skill < 0 -> worse than base rate |
| 5 Results | `distance_outcome.corr_displacement_dug` | -0.01 (95% CI -0.08 to 0.06) | CI includes 0 -> none |
| 5 Results | `improvement.0.5.honest/naive` | 1.3 (95% CI 1.0 to 1.5) | table cell, no prose |
| 5 Results | `improvement.1.0.honest/naive` | 1.8 (95% CI 1.4 to 2.2) | table cell, no prose |
| 5 Results | `improvement.1.5.honest/naive` | 1.9 (95% CI 1.5 to 2.4) | table cell, no prose |
| 5 Results | `improvement.2.0.honest/naive` | 1.8 (95% CI 1.4 to 2.3) | table cell, no prose |
| 5 Results | `improvement.1.0.honest.mean_pp` | 1.8 pp (95% CI 1.4 to 2.2) | gain_sentence with model-internal scope |
| 5 Results | `robustness.{seed,video_bootstrap}.by_R` | table | spreads shown next to clustered CI |
| 5 Results | `radius_cap.<r>.share_at_cap / shrinkage.<r>` | table | descriptive |
| 5 Results | `controls.<name>.by_R.<r>.*` | table | kde_uncond vs main: overlap -> no context needed |
| 5 Results | `controls.leak_sensitivity.{zero,old} / final_kernel_dug.leak` | table | c reported as 'at its bound 0' when the fitted value is exactly 0 |
| 5 Results | `role_moves.<zone>.dig<k>.mean_dd/mean_dw` | per row | phrase only for components whose CI excludes 0; else 'no reliable shift' |
| 6 What diggers can read | `cues.targets.cross_m.coefficients[]` | 3 flagged | listed only if label robust/suggestive AND CI excludes 0; others -> 'no reliable effect' |
| 6 What diggers can read | `cues.targets.cross_m.mse_gain_over_context` | -0.093 (95% CI -0.359 to 0.205) | 'cues add information' only if CI excludes 0 |
| 6 What diggers can read | `cues.targets.arr_d.coefficients[]` | 2 flagged | listed only if label robust/suggestive AND CI excludes 0; others -> 'no reliable effect' |
| 6 What diggers can read | `cues.targets.arr_d.mse_gain_over_context` | 0.094 (95% CI -0.061 to 0.247) | 'cues add information' only if CI excludes 0 |
| 6 What diggers can read | `timing.information.earliest_offset` | per target/family | null -> 'never reliably beat the baseline'; else frame offset + ms range at 25-30 fps |
| 6 What diggers can read | `timing.diggers.onset` | median -7.0 | descriptive only |
| 6 What diggers can read | `readiness.per_digger.odds_ratios[]` | 2 flagged | listed only if label robust/suggestive AND OR CI excludes 1 |
| 6 What diggers can read | `readiness.per_digger.logloss_gain_over_controls` | 0.001 (95% CI -0.008 to 0.009) | 'posture adds information' only if CI lower bound > 0 |
| 6 What diggers can read | `readiness.nearest_digger.odds_ratios[]` | 0 flagged | listed only if label robust/suggestive AND OR CI excludes 1 |
| 6 What diggers can read | `readiness.nearest_digger.logloss_gain_over_controls` | -0.008 (95% CI -0.028 to 0.007) | 'posture adds information' only if CI lower bound > 0 |
| 7 Reading the attack | `classification[depth] first k beating context` | {'ctx+set': None, 'ctx+pose': None, 'ctx+ball': 1, 'all': 2, 'diggers': None} | BH over offsets k=-8..+4 within each cue set; beats = q < 0.05 and log-loss lower |
| 7 Reading the attack | `classification[role] first k beating context` | {'ctx+set': None, 'ctx+pose': None, 'ctx+ball': 1, 'all': None, 'diggers': None} | BH over offsets k=-8..+4 within each cue set; beats = q < 0.05 and log-loss lower |
| 7 Reading the attack | `classification[linecross] first k beating context` | {'ctx+set': None, 'ctx+pose': None, 'ctx+ball': None, 'all': None, 'diggers': None} | BH over offsets k=-8..+4 within each cue set; beats = q < 0.05 and log-loss lower |
| 7 Reading the attack | `regression depth_d first k with R2(all) CI above R2(context) CI` | 2 | non-overlapping CIs (conservative; no paired test stored) |
| 7 Reading the attack | `regression post_speed first k with R2(ctx+pose) CI above R2(context) CI` | -3 | same rule; k=-4 described as point estimate only if CIs overlap |
| 7 Reading the attack | `positioning_rule.0.floor.d_read_vs_actual` | -0.03 m (95% CI -0.19 to +0.12) | 'gain' only if CI excludes 0 and negative |
| 7 Reading the attack | `positioning_rule.2.floor.d_read_vs_actual` | -0.16 m (95% CI -0.33 to -0.00) | 'gain' only if CI excludes 0 and negative |
| 8 Hindsight gaps | `audited floor landings (primary)` | 18 | n reported; by-eye audit |
| 8 Hindsight gaps | `median nearest-digger gap` | 2.01 m (95% CI 1.26 to 2.51) | descriptive, video bootstrap |
| 8 Hindsight gaps | `share closed by <= 1 m` | 22% (95% CI 5 to 41) | upper bound, uses the outcome |
