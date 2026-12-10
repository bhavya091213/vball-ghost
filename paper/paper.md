# Ghost Diggers: Model-based Back-Row Positioning Against the Spike from Broadcast Video

**Abstract.** Where should the three back-row diggers stand when the opposing attacker hits, and what can they read before the ball is struck? We build a broadcast-only pipeline: the court is calibrated in 900 usable spike clips from 54 broadcast videos of professional indoor volleyball (the Volleyball dataset of Ibrahim et al.), players and their poses are located around attack contact, and an arrival model and a reach kernel give a modelled probability that at least one digger reaches the ball, V. For each attack we compute "ghost" positions that maximise V while each digger moves at most R metres (R in 0.5, 1, 1.5, 2 m), scored with a split-half model that shares no fitted component with the optimiser. Under the model, the ghost raises the expected dig probability at R = 1.0 m by 1.8 pp (95% CI 1.4 to 2.2) (naive in-sample 2.9 pp (95% CI 2.4 to 3.4)); this is a model-internal estimate, not an observed change in digs. Most of it is imitation of average positioning: a context-only imitation baseline captures 81% of the gain, and the ghost beats it by 0.36 pp (95% CI 0.16 to 0.62), a margin whose sign whole-pipeline seed reruns do not reproduce (mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs)). Scored at the ball's observed arrival point instead, the ghost changes the dig probability by -2.6 pp (95% CI -3.5 to -1.9) over all 547 usable arrivals (biased towards the actual positions, because a touched ball's arrival label is the toucher's feet) and by -0.4 pp (95% CI -2.8 to 2.1) over the 73 independent arrivals from 41 videos. The root cause is that, from a single sideline broadcast camera, where the ball arrives is not predictable before contact, and the arrival labels used for the ghost are tied to the toucher's feet and hence partly to where the defence already stood. Reading the attack with temporal kinematics and an offset sweep (-8..+4 frames at 25 fps), no attacker, setter, block or digger-movement cue set beats a context baseline (zone, hitter's spot, block) at or before contact after multiple-testing correction. The ball's first frames after contact do: depth from +1 frame; who plays it from +1 frame; line vs cross is never called better than context. Continuous landing depth reaches held-out R^2 0.40 two frames after contact. The one body cue that carries information is pace: arm-swing kinematics predict the ball's speed off the hand (R^2 0.30 vs 0.12 for context at contact). In hindsight, on the 18 balls that, by eye, landed on the floor inside the court (a small sample), the nearest digger stood a median 2.01 m from the landing, and a shift of at most 1 m would have put a digger on the landing spot in 22% of them (95% CI 5 to 41%); this uses the outcome and bounds what positioning could save rather than predicting it. Effects are reported with confidence intervals that resample whole videos, and an effect is only described when its interval excludes the null. The footage is YouTube-derived and used for research only.

## 1 Introduction

Back-row defence against the spike is a positioning problem decided in well under a second. The three diggers who are not blocking have to commit to a spot before or around the attacker's contact; once the ball is hit, the time to react is a few hundred milliseconds. Coaches teach base positions per attack zone and adjust them by scouting and by reading the hitter, but there is little quantitative evidence on how far professional diggers are from a positioning that would cover the likely arrival area best, or on which visible cues tell them where the ball is going.

This paper follows one thread through five steps. **(1) Pipeline.** From broadcast video only, we calibrate the court, find the diggers, blockers and hitter, and estimate where attacked balls arrive and how far a digger can reach in the available flight time (Sections 3-4). **(2) A value-optimised ghost.** For each attack we ask where the three diggers should have stood if each could shift by at most R metres, and how much modelled dig probability that would buy. The ghost is counterfactual: it is the optimum of a learned value model, so we score it with split-half models, compare it with an imitation of average professional positioning, check it at the ball's observed arrival point, and run controls (Section 5). It turns out to be mostly average positioning, and the realised arrivals do not support a gain. **(3) Root cause.** The root cause is that, from a single sideline broadcast camera, where the ball arrives is not predictable before contact, and the arrival labels used for the ghost are tied to the toucher's feet and hence partly to where the defence already stood. Section 6 reports the original cue, timing and readiness analysis on those labels. **(4) Reading the attack.** We therefore rebuild the reading question on labels that come from the ball itself (depth, receiver, line vs cross) and sweep the time offset from eight frames before contact to four after (Section 7): place turns out to be readable only from the ball after contact, pace from the hitter's arm before it. **(5) Hindsight gaps.** Finally, for balls that reached the floor, we measure how far the nearest digger was from the landing, an upper bound on what any positioning rule could have saved (Section 8).

Throughout we report what the evidence does and does not support: in-sample figures are shown only to expose their optimism, intervals resample whole videos, and an effect is described only when its interval excludes the null.

## 2 Related work

**Ghosting.** Le et al. (2017) introduced data-driven ghosting: deep imitation learning on tracking data to show where an average team's defenders would have been in a given situation. Our imitation baseline follows that idea in a much smaller setting. Our main ghost is different in kind: it optimises an explicit value function under a movement constraint, so it asks what *should* have happened under the model rather than what typically happens.

**Space and control models.** Fernández and Bornn (2018) quantified space occupation and creation in professional soccer from tracking data. Our reach kernel and coverage value play a similar role for volleyball defence: they turn positions and a distribution of where the ball will go into an expected probability of control.

**Volleyball video.** Ibrahim et al. (2016) released the Volleyball dataset with player boxes and individual and group-activity labels for group activity recognition. We reuse its clips, boxes and labels, but for court-level geometry rather than recognition.

**Pose and geometry.** Player keypoints come from an RTMPose model (Jiang et al., 2023) producing COCO-17 keypoints (Lin et al., 2014). Court calibration uses planar homographies (Hartley and Zisserman, 2004). Cross-fitting follows the sample-splitting logic of Chernozhukov et al. (2018), and multiple testing is controlled with the Benjamini-Hochberg procedure (Benjamini and Hochberg, 1995).

## 3 Data

We use the Volleyball dataset of Ibrahim et al. (2016): clips of 41 frames around an annotated middle frame from broadcast recordings of international indoor volleyball, with player boxes and action labels. The footage is YouTube-derived and is used here for research only; we redistribute no frames. Player tracks cover only ten frames either side of the annotated frame, and ball positions come from a separate per-frame ball annotation. For four videos, EPFL ground-truth player positions on the court are available and serve to check the calibration.

From all spike clips we keep those with a valid court homography at contact, an identified attacker and three plausibly placed diggers. This leaves **900** usable samples from **54** videos (by attack zone: back: 211, z2: 232, z3: 111, z4: 346). Of these, **569** have a usable arrival point (224 of good quality), which is what the arrival model is trained and evaluated on. The share of attacks labelled as dug is 60% and of kills 6%. Outcomes are inferred from the sequence of annotated actions rather than from scoring data; kills are rare because the annotated rallies are biased towards long rallies.

## 4 Method

### 4.1 Court calibration

For every frame we estimate a homography H that maps image pixels to the floor plane in metres (court length 0..18 m, width 0..9 m). Candidate homographies are fitted to detected white court lines, refined against a line-distance map, chained between frames with image registration, temporally smoothed, and scored by line agreement and by how many player feet fall inside the court. A frame is used only when its homography is flagged valid; a clip is used only when the homography is valid at the contact frame and the clip score passes a threshold.

### 4.2 Pose, players and roles

Player boxes come from the dataset tracks. Keypoints (COCO-17) are estimated for every tracked player with RTMPose. Because the dataset is not a tracking benchmark, the floor position of a player is the projection of the bottom-centre of the box (or the ankles when visible) through H. The contact frame is located from the ball trajectory and the attacker's labels; the attacker is the spiking player, blockers are defenders within 2 m of the net near the attack point, and the three diggers are the remaining defenders who are not off-blockers, ordered left (L), middle (M) and right (R) across the court.

### 4.3 Canonical defending frame

All positions are re-expressed for the defending team: d is the distance from the net (0 at the net, 9 at the end line) and w the distance from the defenders' left sideline as they face the net. The attacker therefore has negative d. The transformation is a proper rotation for attacks from either side, so left stays left. Attacks are grouped into zones by the attacker's position: zone 4 (w > 6 m, the defenders' right), zone 3 (middle), zone 2 (w < 3 m, the defenders' left) and back-row attacks (attacker more than 2.5 m behind the net).

### 4.4 Arrival model

The arrival point is where the ball reaches the defending side: the feet of the defender who touched it, or the floor projection of the ball when nobody did. We compare an unconditional kernel density, a zone-conditional kernel density, a pooled model and a mixture density network, all evaluated by held-out log-likelihood with folds grouped by video. The model used for ghosts is `pool`. The arrival model takes only the attack context as input, but its training labels are not independent of positioning: for a touched ball the arrival label is the toucher's feet, so where defenders stood shapes where arrivals are recorded. We therefore also report a check restricted to arrivals that are not tied to a defender (Section 4.10).

### 4.5 Reach kernel

The probability that digger k reaches a ball arriving at distance r_k from them is a logistic reach kernel, logit q_k = a + r_k (b + c F0 / flight) + e speed_k with b, c <= 0, so q falls monotonically with distance and falls faster for short flights. Flight time is predicted from the attacker-to-arrival distance, because the observed flight is truncated by the touch. The parameters a, b, c, e and the leak below are fitted jointly on observed dig outcomes. The kernel source for this run is `fit` ("prior" means fixed prior parameters were used because the data could not support a fit).

### 4.6 Value function

For defensive positions P and attack context x, the value is the expected probability that at least one defender digs the ball, conditional on an in-court arrival:

V(P | x) = E over a ~ p(a | x) of [ 1 - (1 - leak) Π_k (1 - q(|a - p_k|, flight(a))) ],

where the product runs over the three diggers and the fixed off-blockers. The leak is the probability that a ball is kept in play although no modelled digger reaches it; it is fitted freely in (0, 0.9) and is not small (Section 5.4), so it bounds how much repositioning can change V. We rerun the pipeline with the leak fixed at 0 and at its old upper bound to show how much the gain depends on it. Expectations use 256 common Monte-Carlo arrival draws per sample, so V is a smooth deterministic function of positions.

### 4.7 Constrained ghost optimisation

The ghost maximises V over the three digger positions subject to: each digger within R m of their actual position (R in 0.5, 1, 1.5, 2 m), inside the defending half, and pairwise separation of at least 1.0 m (or the actual separation, if smaller). The actual configuration is always feasible, so under the optimising model the ghost is never worse than the actual positions. We solve this with multi-start projected gradient ascent.

### 4.8 Split-half, cross-fitted scoring

Scoring a ghost with the model that chose it is optimistic (a winner's curse). Every per-sample quantity therefore comes from models fitted on other videos (5 outer folds grouped by video). Within each outer fold the training videos are split into two halves, and each half gets its own arrival model, reach kernel and flight-time model. The ghost is optimised with the half-1 models and scored, together with the actual positions, with the half-2 models, so the scorer shares no fitted component with the optimiser. We call V_ghost - V_actual under this scoring the *model-internal gain*: it removes the winner's curse but is still measured in the model's own currency, not in observed digs. The *naive* gain optimises and scores with the same model and is reported only to show the optimism. Confidence intervals come from 400 bootstrap resamples of whole videos with the fitted models held fixed.

### 4.9 Imitation baseline

Following the ghosting idea of Le et al. (2017), an imitation model predicts the average professional positions from the attack context alone (best candidate on held-out error: `lgbm`). Its positions are scored with the same split-half scorer, which tells us how much of the ghost's model-internal gain an "average team" would already capture; the ghost-minus-imitation contrast is the part of the gain that imitation does not explain.

### 4.10 Realised-arrival check

The model-internal gain averages over a modelled arrival distribution. As a check that uses the data more directly, we also evaluate the out-of-fold (half-2) reach kernel at the ball's *observed* arrival point and compare the probability that the ghost versus the actual positions reach it. Over all usable arrivals this is biased towards the actual positions, because for touched balls the arrival label is the toucher's feet. The *independent* variant keeps only floor landings and arrivals that are not attached to a defender track; it is unbiased in this respect but small.

### 4.11 Controls

We rerun the pipeline at R in {1, 2} m under three controls. *Context-free arrival* (kde_uncond) keeps the real kernel and flight model but uses one unconditional arrival density, so the ghost cannot use attack context. *Arrival permuted* keeps the real kernel and flight model but trains the arrival models on arrival points permuted across rows. *All arrival columns shuffled* shuffles every arrival column for every model, so the kernel itself is refit on noise and flattens; it shows only that the pipeline does not manufacture gains from a meaningless value function, not whether attack context matters. A ghost that relies on reading the attack should lose most of its gain under the first two.

### 4.12 Calibration and robustness

The value model is checked against observed dig outcomes by AUC and by the Brier score compared with predicting the constant base rate. Isotonic and Platt recalibration maps are fitted on the other folds' out-of-fold V; we report their scores, but all gains stay on the raw model scale. Finally an outer loop reruns the whole pipeline (folds, models, optimisation) with new random seeds and on video-bootstrap resamples, to show how much the estimates move when the models themselves are refitted; the clustered CI above does not capture this.

### 4.13 3D ball-trajectory attempt

To get arrival labels that do not depend on the defenders' feet, we tried to lift the ball to 3D. The camera is recovered from the floor homography with a pinhole model (median focal length 2103 px over clips); the recovered camera sits about 23 m behind the sideline and 10.7 m up, and player heights reproject to a median of 1.82 m, a plausible check. Footage: 52 videos at 25 fps, 2 videos at 30 fps. The ball's image track after contact is fitted with a ballistic model with quadratic drag. Of 1070 clips, 80 fits are rated good, 204 approximate and 786 failed (too few ball observations or no convergence). Validation against true floor landings and against the touching defender (`scripts/eval_ball3d.py`): the landing error along the court is about 0.15-0.57 m but 1.7-2.4 m across it, because the across-court axis is the camera's depth axis, which a single sideline view barely constrains; fitted from the first 3-6 frames only, as a pre-landing read would need, the error is about 7-9 m; and only 18-26% of dug balls pass within reach of the toucher at touch time. We therefore use the 3D fit only for the along-court depth label in Section 7, never for the across-court position or for the ghost.

## 5 Results

### 5.1 What the evidence supports

Under the value model, moving each digger at most R = 1.0 m raises the expected dig probability by 1.8 pp (95% CI 1.4 to 2.2) (the interval is above zero; scored by a split-half model that shares no fitted component with the optimiser; naive in-sample 2.9 pp (95% CI 2.4 to 3.4)). This is a model-internal quantity: it is what the model believes, not an observed change in digs.

A context-only imitation of average professional positions already gains 1.5 pp (95% CI 1.1 to 1.8) over the actual positions, i.e. 81% of the ghost's model-internal gain. The ghost beats the imitation by 0.36 pp (95% CI 0.16 to 0.62) on the main run, but across whole-pipeline reruns with new seeds the same contrast has mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs) and across video-bootstrap refits mean 0.09 pp (sd 0.54, range -1.12 to 0.91, 20 runs), so the margin over imitation is not stable: it is within run-to-run noise.

Scored instead at the ball's observed arrival point (out-of-fold kernel), the ghost changes the dig probability by -2.6 pp (95% CI -3.5 to -1.9) over all 547 samples with a usable arrival (53 videos; the interval is below zero). This variant is biased towards the actual positions: for touched balls the arrival label is the toucher's feet, so a defender stands on it by construction. On the 73 independent arrivals (41 videos; floor landings or arrivals not attached to a defender track) the change is -0.4 pp (95% CI -2.8 to 2.1) (the interval includes zero).

The value model itself is weak: on observed outcomes its AUC is 0.54 (95% CI 0.48 to 0.60) and its Brier score 0.114 (95% CI 0.103 to 0.124) against 0.097 for the constant base rate (Brier skill -0.17), i.e. worse than always predicting the base rate; mean V is 0.77 while 0.89 of these balls were dug. After cross-fold Platt recalibration the Brier score is 0.097 (95% CI 0.081 to 0.114) (skill -0.00) and the AUC 0.52 (95% CI 0.46 to 0.58): recalibration fixes the scale, not the ranking. All gains are reported on the raw model scale.

With a context-free arrival density the model-internal gain is 1.8 pp (95% CI 1.4 to 2.3) against 1.8 pp (95% CI 1.4 to 2.2) on the main run, so the gain does not need attack context: it comes from where balls land on average.

**Conclusion.** The data do not show that ghost positions would dig more balls: at the observed arrival point the independent-arrival estimate has an interval that includes zero, -0.4 pp (95% CI -2.8 to 2.1) (and -2.6 pp (95% CI -3.5 to -1.9) on all arrivals, a variant biased towards the actual positions). What the optimiser does consistently is move the middle-back digger 0.59 m shallower (closer to the net) and pinch the wings towards the middle by 0.48 m (left) and 0.47 m (right). These moves largely mirror league-average positioning: the imitation baseline alone accounts for 81% of the model-internal gain; ghost displacements correlate with the gap between the league-average role position and the actual one (r = 0.56).

![Figure: Left: model-internal gain (ghost - actual), ghost - imitation, and the realised-arrival check (all arrivals, biased towards actual positions; independent arrivals only) by movement radius R, mean in pp with 95% video-bootstrap CI. Right: the same quantities for the controls and leak modes at R = 1.0 m.](figures/evidence_by_radius.png)

### 5.2 Model checks

**Arrival model (held-out, grouped by video).**

| Model | Held-out log-lik. per arrival | Mean error (m) |
|---|---|---|
| kde_uncond | -4.45 | 3.08 |
| kde_zone | -4.47 | 3.06 |
| mdn | -4.36 | 3.06 |
| pool | -4.36 | 3.06 |

The best arrival model (pool) differs from the zone KDE by 0.11 (95% CI 0.08 to 0.14) nats.



**Discrimination checks.**

| Check | AUC (95% CI) | n |
|---|---|---|
| Value model, all labelled digs | 0.54 (95% CI 0.48 to 0.60) | 636 |
| Value model, ball in play | 0.52 (95% CI 0.45 to 0.59) | 483 |
| Digger-count-only baseline | 0.51 (95% CI 0.46 to 0.56) | - |
| Reach kernel (dug), held-out | 0.60 (95% CI 0.49 to 0.71) | 483 |
| Reach kernel (touched), held-out | 0.82 (95% CI 0.78 to 0.86) | 547 |



The AUC for the value of the actual positions vs. observed dig success is 0.54 (95% CI 0.48 to 0.60), not distinguishable from chance.



**Calibration of the value model.**

| Value model | AUC (95% CI) | Brier (95% CI) | Brier, base rate | Brier skill | Mean V | Observed dig rate |
|---|---|---|---|---|---|---|
| raw | 0.54 (95% CI 0.48 to 0.60) | 0.114 (95% CI 0.103 to 0.124) | 0.097 | -0.17 | 0.77 | 0.89 |
| isotonic | 0.49 (95% CI 0.43 to 0.55) | 0.099 (95% CI 0.083 to 0.116) | 0.097 | -0.02 | 0.89 | 0.89 |
| platt | 0.52 (95% CI 0.46 to 0.58) | 0.097 (95% CI 0.081 to 0.114) | 0.097 | -0.00 | 0.89 | 0.89 |

Recalibration: maps fit on other folds' out-of-fold V; gains stay on the raw model scale. All gains in this paper stay on the raw model scale.

Distance between actual and ghost positions (R = 2.0 m) vs. dig success: correlation -0.01 (95% CI -0.08 to 0.06), no reliable association.

Pipeline notes: kept 900/1265 rows with usable=True; rows=900, videos=54, usable arrival rows=569.

### 5.3 Model-internal gain by movement radius

| R (m) | Model-internal mean gain (pp) | Share > 5 pp | Median (pp) | Naive in-sample gain (pp) |
|---|---|---|---|---|
| 0.5 | 1.3 (95% CI 1.0 to 1.5) | 2% (95% CI 1 to 4) | 0.8 | 1.8 (95% CI 1.5 to 2.1) |
| 1.0 | 1.8 (95% CI 1.4 to 2.2) | 10% (95% CI 5 to 14) | 1.1 | 2.9 (95% CI 2.4 to 3.4) |
| 1.5 | 1.9 (95% CI 1.5 to 2.4) | 12% (95% CI 7 to 17) | 1.0 | 3.5 (95% CI 3.0 to 4.1) |
| 2.0 | 1.8 (95% CI 1.4 to 2.3) | 12% (95% CI 7 to 17) | 0.9 | 3.9 (95% CI 3.3 to 4.6) |

The model-internal mean gain at R = 1.0 m is 1.8 pp (95% CI 1.4 to 2.2); the interval excludes zero under the model's own assumptions (a model-internal estimate, not an observed dig rate).

The naive in-sample estimate exceeds the split-half model-internal estimate (non-overlapping 95% intervals). The naive estimate scores the ghost with the same model that chose it and is shown only to quantify optimism.

**Whole-pipeline reruns next to the clustered CI.**

| Quantity | R (m) | Main run, clustered 95% CI | Seed reruns | Video-bootstrap refits |
|---|---|---|---|---|
| model-internal gain (ghost - actual) | 1.0 | 1.83 (95% CI 1.41 to 2.25) | mean 2.00 pp (sd 0.17, range 1.76 to 2.23, 5 runs) | mean 1.56 pp (sd 0.82, range 0.06 to 3.31, 20 runs) |
| model-internal gain (ghost - actual) | 2.0 | 1.82 (95% CI 1.40 to 2.30) | mean 1.69 pp (sd 0.43, range 1.30 to 2.38, 5 runs) | mean 1.56 pp (sd 1.17, range -0.36 to 3.89, 20 runs) |
| ghost - imitation (model-internal) | 1.0 | 0.36 (95% CI 0.16 to 0.62) | mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs) | mean 0.09 pp (sd 0.54, range -1.12 to 0.91, 20 runs) |
| ghost - imitation (model-internal) | 2.0 | 0.35 (95% CI 0.16 to 0.54) | mean -0.39 pp (sd 0.55, range -0.86 to 0.53, 5 runs) | mean 0.09 pp (sd 1.08, range -2.65 to 1.67, 20 runs) |
| realised arrival, all (biased to actual) | 1.0 | -2.64 (95% CI -3.50 to -1.86) | mean -2.10 pp (sd 0.37, range -2.74 to -1.83, 5 runs) | mean -1.63 pp (sd 1.14, range -3.71 to 0.02, 20 runs) |
| realised arrival, all (biased to actual) | 2.0 | -5.18 (95% CI -6.90 to -3.73) | mean -5.63 pp (sd 1.26, range -7.88 to -4.97, 5 runs) | mean -4.23 pp (sd 3.01, range -9.18 to 0.01, 20 runs) |
| realised arrival, independent arrivals | 1.0 | -0.42 (95% CI -2.82 to 2.11) | mean -0.30 pp (sd 0.61, range -1.03 to 0.40, 5 runs) | mean -0.29 pp (sd 1.83, range -4.84 to 3.40, 20 runs) |
| realised arrival, independent arrivals | 2.0 | -0.73 (95% CI -4.42 to 2.86) | mean -1.53 pp (sd 0.76, range -2.43 to -0.72, 5 runs) | mean -1.08 pp (sd 3.28, range -11.33 to 4.75, 20 runs) |

Seed reruns repeat the whole pipeline (folds, arrival models, kernels, optimisation) with new random seeds; video-bootstrap refits repeat it on resampled videos. The clustered bootstrap CI of the main run holds the fitted models fixed, so it understates the uncertainty when the rerun spread is wider (seed: 0 failed; video_bootstrap: 0 failed).

**How hard the optimiser pushes.**

| R (m) | Moves at the radius cap | Mean move (m) | Shrinkage corr. (pooled) | Shrinkage corr. L / M / R |
|---|---|---|---|---|
| 0.5 | 90% | 0.48 | 0.55 | 0.61 / 0.56 / 0.64 |
| 1.0 | 74% | 0.91 | 0.56 | 0.63 / 0.56 / 0.65 |
| 1.5 | 56% | 1.26 | 0.56 | 0.64 / 0.54 / 0.66 |
| 2.0 | 40% | 1.52 | 0.55 | 0.64 / 0.52 / 0.64 |

*Moves at the radius cap* is the share of digger moves that end on the R-metre limit: when it is high the optimiser wants to go further than allowed and the gain is set by R. *Shrinkage corr.* is the correlation between the ghost displacement and the gap between the out-of-fold league-average role position and the actual one: a high value means the ghost mostly pulls diggers towards average positioning.

![Figure: Model-internal mean gain in expected dig probability of the ghost over the actual positions, by movement radius R. Split-half = optimised and scored by models sharing no fitted component; naive = in-sample.](figures/improvement_vs_radius.png)

### 5.4 Controls and leak sensitivity

| Run | R (m) | Model-internal gain (pp) | Ghost - imitation (pp) | Realised, all (pp) | Realised, independent (pp) | Value AUC |
|---|---|---|---|---|---|---|
| main run | 1.0 | 1.83 (95% CI 1.41 to 2.25) | 0.36 (95% CI 0.16 to 0.62) | -2.64 (95% CI -3.50 to -1.86) | -0.42 (95% CI -2.82 to 2.11) | 0.54 (95% CI 0.48 to 0.60) |
| main run | 2.0 | 1.82 (95% CI 1.40 to 2.30) | 0.35 (95% CI 0.16 to 0.54) | -5.18 (95% CI -6.90 to -3.73) | -0.73 (95% CI -4.42 to 2.86) | 0.54 (95% CI 0.48 to 0.60) |
| context-free arrival (kde_uncond) | 1.0 | 1.84 (95% CI 1.41 to 2.27) | 0.43 (95% CI 0.26 to 0.65) | -2.73 (95% CI -3.59 to -1.96) | -0.95 (95% CI -3.11 to 1.07) | 0.54 (95% CI 0.49 to 0.60) |
| context-free arrival (kde_uncond) | 2.0 | 1.89 (95% CI 1.40 to 2.41) | 0.48 (95% CI 0.28 to 0.67) | -5.32 (95% CI -7.06 to -3.96) | -1.37 (95% CI -4.77 to 1.53) | 0.54 (95% CI 0.49 to 0.60) |
| arrival points permuted | 1.0 | 2.05 (95% CI 1.61 to 2.49) | 0.64 (95% CI 0.38 to 0.94) | -2.81 (95% CI -3.63 to -2.10) | -1.19 (95% CI -3.41 to 0.68) | 0.53 (95% CI 0.48 to 0.59) |
| arrival points permuted | 2.0 | 2.24 (95% CI 1.70 to 2.82) | 0.83 (95% CI 0.48 to 1.15) | -5.48 (95% CI -7.07 to -4.15) | -1.78 (95% CI -5.14 to 1.30) | 0.53 (95% CI 0.48 to 0.59) |
| all arrival columns shuffled | 1.0 | 0.26 (95% CI 0.18 to 0.34) | - | 0.17 (95% CI 0.06 to 0.31) | 0.11 (95% CI -0.10 to 0.34) | 0.53 (95% CI 0.46 to 0.58) |
| all arrival columns shuffled | 2.0 | 0.30 (95% CI 0.21 to 0.41) | - | 0.10 (95% CI -0.06 to 0.26) | -0.13 (95% CI -0.46 to 0.20) | 0.53 (95% CI 0.46 to 0.58) |

*Context-free arrival (kde_uncond)* keeps the real reach kernel and flight model but uses one arrival density for every attack. *Arrival permuted* keeps the kernel but trains only the arrival models on arrival points permuted across rows: its model-internal gain at R = 1.0 m is 2.0 pp (95% CI 1.6 to 2.5) against 1.8 pp (95% CI 1.4 to 2.2) on the main run. Neither control removes the gain, so it does not depend on attack-specific arrival information.

*All arrival columns shuffled* shuffles every arrival column for every model, so the reach kernel is refit on noise and flattens (gain 0.3 pp (95% CI 0.2 to 0.3)). It only shows that the pipeline does not manufacture gains from a meaningless value function; it does not test whether attack context matters.

**Leak sensitivity.**

| Leak mode | leak (final / mean scorer kernel) | Model-internal gain R = 1.0 m (pp) | Model-internal gain R = 2.0 m (pp) |
|---|---|---|---|
| leak fixed at 0 | 0.00 | 2.86 (95% CI 2.53 to 3.16) | 3.24 (95% CI 2.87 to 3.67) |
| leak fitted freely (main) | 0.40 | 1.83 (95% CI 1.41 to 2.25) | 1.82 (95% CI 1.40 to 2.30) |
| leak at the old upper bound | 0.15 | 2.76 (95% CI 2.44 to 3.10) | 3.09 (95% CI 2.72 to 3.53) |

The leak (the probability that a ball is kept in play without any digger reaching it) is now fitted freely in (0, 0.9); the final kernel has leak 0.40 and c is still at its bound of 0, so the fitted kernel has no flight-time dependence. Per-fold leak (full training data) ranges from 0.19 to 0.68; c sits at 0 in 4/5 folds. The split-half kernels (optimiser and scorer) are less stable: leak 0.00 to 0.80, c at 0 in 7/10. The leak is therefore not a small floor: with leak L, a share L of balls counts as dug whatever the positions, which caps how much repositioning can change V. Fixing it at 0 or at the old bound changes the model-internal gain as shown.

### 5.5 Where does the optimiser move the diggers?

![Figure: Mean actual (hollow) and ghost (filled) positions by attack zone, R = 1.0 m. Canonical frame: net at top, d metres from the net, w from the defenders' left sideline.](figures/radar_R1.0.png)

| Attack | Digger | dd (m, + deeper) | dw (m, + to defenders' right) | Reading |
|---|---|---|---|---|
| all | left digger | -0.09 (95% CI -0.15 to -0.04) | 0.48 (95% CI 0.42 to 0.55) | 0.09 m closer to the net and 0.48 m towards the defenders' right |
| all | middle digger | -0.59 (95% CI -0.66 to -0.50) | -0.08 (95% CI -0.11 to -0.04) | 0.59 m closer to the net and 0.08 m towards the defenders' left |
| all | right digger | -0.18 (95% CI -0.24 to -0.12) | -0.47 (95% CI -0.55 to -0.40) | 0.18 m closer to the net and 0.47 m towards the defenders' left |
| zone 4 | left digger | -0.04 (95% CI -0.12 to 0.04) | 0.45 (95% CI 0.36 to 0.55) | 0.45 m towards the defenders' right |
| zone 4 | middle digger | -0.65 (95% CI -0.73 to -0.56) | -0.00 (95% CI -0.06 to 0.06) | 0.65 m closer to the net |
| zone 4 | right digger | -0.17 (95% CI -0.26 to -0.09) | -0.54 (95% CI -0.62 to -0.46) | 0.17 m closer to the net and 0.54 m towards the defenders' left |
| zone 3 | left digger | 0.04 (95% CI -0.07 to 0.16) | 0.32 (95% CI 0.17 to 0.44) | 0.32 m towards the defenders' right |
| zone 3 | middle digger | -0.41 (95% CI -0.55 to -0.26) | -0.13 (95% CI -0.25 to -0.02) | 0.41 m closer to the net and 0.13 m towards the defenders' left |
| zone 3 | right digger | -0.12 (95% CI -0.23 to -0.02) | -0.47 (95% CI -0.60 to -0.35) | 0.12 m closer to the net and 0.47 m towards the defenders' left |
| zone 2 | left digger | -0.25 (95% CI -0.33 to -0.16) | 0.62 (95% CI 0.54 to 0.70) | 0.25 m closer to the net and 0.62 m towards the defenders' right |
| zone 2 | middle digger | -0.53 (95% CI -0.63 to -0.42) | -0.11 (95% CI -0.19 to -0.01) | 0.53 m closer to the net and 0.11 m towards the defenders' left |
| zone 2 | right digger | -0.13 (95% CI -0.23 to -0.04) | -0.44 (95% CI -0.55 to -0.32) | 0.13 m closer to the net and 0.44 m towards the defenders' left |
| back row | left digger | -0.07 (95% CI -0.15 to 0.00) | 0.46 (95% CI 0.36 to 0.56) | 0.46 m towards the defenders' right |
| back row | middle digger | -0.65 (95% CI -0.72 to -0.57) | -0.14 (95% CI -0.23 to -0.05) | 0.65 m closer to the net and 0.14 m towards the defenders' left |
| back row | right digger | -0.28 (95% CI -0.38 to -0.18) | -0.42 (95% CI -0.52 to -0.32) | 0.28 m closer to the net and 0.42 m towards the defenders' left |

Model-recommended shifts (R = 1.0 m; model-internal, only shift components whose CI excludes 0):

- Against zone 4 attacks: left digger 0.45 m towards the defenders' right; middle digger 0.65 m closer to the net; right digger 0.17 m closer to the net and 0.54 m towards the defenders' left.
- Against zone 3 attacks: left digger 0.32 m towards the defenders' right; middle digger 0.41 m closer to the net and 0.13 m towards the defenders' left; right digger 0.12 m closer to the net and 0.47 m towards the defenders' left.
- Against zone 2 attacks: left digger 0.25 m closer to the net and 0.62 m towards the defenders' right; middle digger 0.53 m closer to the net and 0.11 m towards the defenders' left; right digger 0.13 m closer to the net and 0.44 m towards the defenders' left.
- Against back row attacks: left digger 0.46 m towards the defenders' right; middle digger 0.65 m closer to the net and 0.14 m towards the defenders' left; right digger 0.28 m closer to the net and 0.42 m towards the defenders' left.

Averaged over all attacks the middle digger moves furthest.

![Figure: Mean model-recommended shift per digger and zone with 95% bootstrap CI (resampling videos). Accent = CI excludes zero. These are model-internal recommendations, not shown to dig more balls (Section 5.1).](figures/digger_shifts.png)

![Figure: Smoothed density of usable arrival points by attack zone, with mean actual digger positions.](figures/arrival_heatmaps.png)

### 5.6 Examples

![Figure: Example clips (good court calibration, good arrival quality, a deep back row), ranked by model-internal gain; titles also give the realised-arrival change when the arrival point is usable. Left: top-down view; right: broadcast frame at contact with positions drawn through the court homography when it is valid for that frame.](figures/examples.png)

## 6 What diggers can read

Labels: **robust** = Benjamini-Hochberg q < 0.05 and CI excludes 0; **suggestive** = raw p < 0.10; otherwise *no reliable effect*. Effects are associations, estimated with whole-video resampling; they are not causal.

### 6.1 Attacker, setter and ball cues

*Ball cross-court position* (n = 520 attacks, 53 videos; held-out R^2 full ridge 0.20 vs. context only 0.21; MSE gain over context -0.093 (95% CI -0.359 to 0.205), i.e. no reliable information beyond context).

- **suggestive**: when the block width increases by 1 m, the ball lands 0.34 m further down the line (95% CI -0.72 to -0.05 m; q = 0.264).
- **suggestive**: when the hitting elbow angle increases by 10 deg, the ball lands 0.05 m further cross-court (95% CI +0.01 to +0.10 m; q = 0.264).
- **suggestive**: when the number of blockers increases by 1 blockers, the ball lands 0.39 m further cross-court (95% CI +0.03 to +0.85 m; q = 0.293).
- No reliable effect: approach speed towards net, set vertical speed, torso lean (to cross), contact height (reach), set lateral travel (to cross), block offset towards cross, shoulder line angle (to cross), shoulder-hip twist (to cross), set speed along net (to cross), right-arm hitter, hitting arm abduction, approach drift towards cross.

*Ball depth* (n = 569 attacks, 53 videos; held-out R^2 full ridge 0.02 vs. context only -0.00; MSE gain over context 0.094 (95% CI -0.061 to 0.247), i.e. no reliable information beyond context).

- **robust**: when the number of blockers increases by 1 blockers, the ball lands 0.55 m deeper (95% CI +0.28 to +0.81 m; q < 0.001).
- **suggestive**: when the block offset towards cross increases by 1 m, the ball lands 0.31 m deeper (95% CI +0.07 to +0.55 m; q = 0.158).
- No reliable effect: hitting arm abduction, block width, shoulder-hip twist (to cross), set speed along net (to cross), contact height (reach), set vertical speed, approach speed towards net, approach drift towards cross, right-arm hitter, set lateral travel (to cross), shoulder line angle (to cross), torso lean (to cross), hitting elbow angle.

Combined 2D arrival error drops by 0.01 m (95% CI -0.04 to 0.05) when cues are added to context.

| Target | Cue family | Held-out MSE gain when added (95% CI) | Label |
|---|---|---|---|
| cross-court position | approach | -0.035 (95% CI -0.168 to 0.103) | none |
| cross-court position | set | -0.052 (95% CI -0.137 to 0.045) | none |
| cross-court position | block | -0.001 (95% CI -0.155 to 0.146) | none |
| cross-court position | pose | -0.079 (95% CI -0.219 to 0.064) | none |
| depth | approach | -0.044 (95% CI -0.106 to 0.012) | none |
| depth | set | -0.030 (95% CI -0.097 to 0.033) | none |
| depth | block | 0.175 (95% CI 0.055 to 0.302) | robust |
| depth | pose | 0.006 (95% CI -0.065 to 0.079) | none |

![Figure: Effect of each pre-contact cue on where the ball arrives (per stated step), 95% CI, coloured by evidence label; context controls in blue-grey.](figures/cue_forest.png)

### 6.2 When does the information appear?

- pose cues about the ball's cross-court position: never reliably beat the context-only baseline in the window -10..+3 frames.
- ball cues about the ball's cross-court position: informative from frame +3 relative to contact (about +100 to +120 ms at 25-30 fps).
- diggers cues about the ball's cross-court position: never reliably beat the context-only baseline in the window -10..+3 frames.
- pose cues about the ball's depth: never reliably beat the context-only baseline in the window -10..+3 frames.
- ball cues about the ball's depth: informative from frame +1 relative to contact (about +33 to +40 ms at 25-30 fps).
- diggers cues about the ball's depth: informative from frame +0 relative to contact (about +0 to +0 ms at 25-30 fps).
- Diggers: 2560/2700 exceed 0.05 m/frame; median movement onset -7 frames (IQR -9.0 to -4.0).

![Figure: Information gain over context by frame offset (from the analysis step).](figures/analysis_information_vs_time.png)

![Figure: Digger movement onset relative to contact (from the analysis step).](figures/analysis_digger_movement_onset.png)

### 6.3 Digger readiness

*Per digger* (n = 1485, 53 videos; AUC controls only 0.98, with posture 0.98; log-loss gain over controls 0.001 (95% CI -0.008 to 0.009), no reliable gain).

- **suggestive**: digger speed at contact +0.05 m/frame raises the odds of a successful dig by a factor of 1.29 (95% CI 1.04 to 1.93; q = 0.461).
- **suggestive**: hand height +0.25 torso lengths (+ = hands lower) lowers the odds of a successful dig by a factor of 0.73 (95% CI 0.53 to 0.99; q = 0.461).
- No reliable effect: crouch ratio, knee angle, stance width, hands apart, moving towards the ball.

*Nearest digger only* (n = 495, 53 videos; AUC controls only 0.55, with posture 0.56; log-loss gain over controls -0.008 (95% CI -0.028 to 0.007), no reliable gain).

- No posture variable has a reliable association with dig success.
- No reliable effect: digger speed at contact, crouch ratio, knee angle, stance width, hand height, hands apart, moving towards the ball.

![Figure: Readiness odds ratios (from the analysis step).](figures/analysis_readiness_odds_ratios.png)

## 7 Reading the attack: what can be called, and when

Section 5 found that the ghost's gain is mostly average positioning, and the realised-arrival check does not support it. Here we ask the question underneath: what can a digger actually call about the coming ball, and at which frame. Every model is cross-validated by whole video (5 folds); intervals resample whole videos; cue sets are compared with the context baseline by held-out log-loss, with Benjamini-Hochberg (BH) correction over offsets.

### 7.1 Targets and label sources

- **Depth** short (< 3.5 m from the net) / medium / deep (>= 6.5 m): n = 311 (50 videos; short 74, medium 132, deep 105). Source: a true floor landing where one exists (76), else the along-court axis of the 3D ball fit (235; the axis that validates, Section 4.13). Block-touched or returned balls are excluded (330), and 259 have neither source.
- **Who plays it** (left / middle / right digger, or a front-row player for tips and short balls): n = 518 (53 videos; digL 148, digM 88, digR 132, front 150).
- **Line vs cross** relative to the attacker's side (middle attacks excluded): n = 470 (53 videos; line 138, cross 332).
- Unreturned balls' landing depth: n = 31 (24 videos; short 7, medium 9, deep 15); too few to test reliably.
- *Why not floor coordinates tied to the feet:* for a touched ball the arrival point used in Sections 4-5 is the toucher's feet, so it records where a defender stood as much as where the ball went. Predicting it from cues would partly predict the defence itself. The labels above use the ball's own path or a categorical receiver instead.

### 7.2 Cues, offsets and baselines

Feature rows at offset k use only frames up to contact + k (k = -8..+4, i.e. -320 to +160 ms). Families: **set** (speed, angle, tempo and placement of the set relative to the hitter); **hitter's body** (temporal arm-swing kinematics: wrist speed and direction, elbow angle and rate, swing angle and rate; trunk-rotation proxies: shoulder and hip width and their rates, lean; jump height and velocity); **block** (number of blockers, block position relative to the cross angle, block span, part of context); **ball off the hand** (velocity, speed and heading over the first frames after contact, only for k >= +1). Lengths are in attacker torso lengths. Baselines: the commonest class; **context** (attack zone, hitter's take-off spot and approach, block); and the **diggers' own movement** (velocity and displacement of the three diggers), which asks whether the professionals' early movement reveals a read the cues miss.

### 7.3 When can it be called?

| Target | k (frames) | n | Commonest class | Context | + set | + body | + ball | All cues | Diggers' movement |
|---|---|---|---|---|---|---|---|---|---|
| Depth (short / medium / deep) | -4 | 311 | 42% | 41% | 37% | 42% | - | 39% | 40% |
| Depth (short / medium / deep) | +0 | 311 | 42% | 41% | 37% | 44% | - | 45% | 38% |
| Depth (short / medium / deep) | +2 | 311 | 42% | 41% | 37% | 42% | 53%* | 54%* | 38% |
| Who plays it (L / M / R digger / front) | -4 | 518 | 25% | 33% | 31% | 31% | - | 29% | 30% |
| Who plays it (L / M / R digger / front) | +0 | 518 | 25% | 33% | 32% | 33% | - | 33% | 31% |
| Who plays it (L / M / R digger / front) | +2 | 518 | 25% | 33% | 32% | 33% | 43%* | 36% | 27% |
| Line vs cross | -4 | 470 | 71% | 71% | 71% | 70% | - | 69% | 71% |
| Line vs cross | +0 | 470 | 71% | 71% | 71% | 71% | - | 71% | 73% |
| Line vs cross | +2 | 470 | 71% | 71% | 71% | 72% | 69% | 69% | 73% |

Held-out accuracy (regularised logistic regression). k is the frame offset from the hitter's contact at 25 fps (1 frame = 40 ms). * = the cue set beats context on held-out log-loss, BH q < 0.05 over offsets. Accuracy is shown for readability; the test is on log-loss. The ball columns exist only from k = +1.

No cue set beats the context baseline at or before contact for any of the three targets after BH correction. The ball off the hand beats context for depth from k = +1; who plays it from k = +1; line vs cross is never called better than context.

- Depth (short / medium / deep) from the ball off the hand: beats context from k = +1 (+40 ms); accuracy 49% vs 41%, log-loss change -0.162.
- Depth (short / medium / deep) from all cues together: beats context from k = +2 (+80 ms); accuracy 54% vs 41%, log-loss change -0.089.
- Who plays it (L / M / R digger / front) from the ball off the hand: beats context from k = +1 (+40 ms); accuracy 40% vs 33%, log-loss change -0.041.

![Figure: Held-out accuracy by frame offset for each cue set and target, with the commonest-class and context baselines.](figures/read_accuracy_vs_time.png)

![Figure: Held-out log-loss increase when one cue family is shuffled in the all-cues model (* BH q < 0.05). This measures reliance, not usefulness: the ablation test above decides usefulness.](figures/read_feature_importance.png)

![Figure: Confusion matrices at k = 0 and k = +2.](figures/read_confusion.png)

### 7.4 Place vs pace

Continuous landing depth (metres from the net, same labels): held-out R^2 [95% CI] by offset; the pre-contact columns stay near zero, and all cues separate from context from k = +2.

| k | Context | All cues | Diggers' movement |
|---|---|---|---|
| -4 | 0.02 [-0.09, 0.11] | -0.15 [-0.43, 0.02] | -0.12 [-0.36, 0.04] |
| +0 | 0.02 [-0.10, 0.10] | 0.00 [-0.16, 0.12] | -0.05 [-0.17, 0.04] |
| +1 | 0.02 [-0.08, 0.10] | 0.23 [0.10, 0.34] | -0.05 [-0.17, 0.04] |
| +2 | 0.02 [-0.07, 0.10] | 0.40 [0.31, 0.47] | -0.05 [-0.18, 0.05] |
| +4 | 0.02 [-0.08, 0.11] | 0.50 [0.43, 0.56] | -0.03 [-0.14, 0.07] |

**Pace is the exception.** The ball's speed off the hand (image speed over its first three frames, in attacker torso lengths per frame) is predicted by the hitter's arm-swing and trunk kinematics: held-out R^2 0.30 [0.24, 0.37] with body cues at contact vs 0.12 [0.08, 0.16] for context alone. Four frames (160 ms) before contact the point estimate is already higher (0.19 [0.12, 0.24] vs 0.12 [0.08, 0.16]), but the intervals overlap, so no reliable pre-contact gain is shown; the intervals separate from k = -3 (-120 ms). A one-off control in the read step (reported in `read/findings.md`, not regenerated here) adds the attacker's apparent size, the shared normaliser of label and features, and leaves this unchanged, so it is not a zoom artefact.

### 7.5 Does the read help positioning?

Rule: shift each digger by at most 1 m towards the predicted landing spread, using the read available at offset k.

- k = +0: on 76 true floor landings (42 videos) the nearest-digger distance changes by -0.03 m (95% CI -0.19 to +0.12) vs where the diggers actually stood (no reliable gain) and by -0.08 m (95% CI -0.17 to +0.00) vs the same rule using context only. On receiver positions (518 balls) every rule is worse than the actual positions (+0.22 m (95% CI +0.18 to +0.26)): receivers had already moved to the ball.
- k = +2: on 76 true floor landings (42 videos) the nearest-digger distance changes by -0.16 m (95% CI -0.33 to -0.00) vs where the diggers actually stood (a small gain whose interval only just excludes zero) and by -0.21 m (95% CI -0.33 to -0.10) vs the same rule using context only. On receiver positions (518 balls) every rule is worse than the actual positions (+0.17 m (95% CI +0.12 to +0.22)): receivers had already moved to the ball.

### 7.6 Caveats and coaching takeaway

- *Receiver label is partly circular:* a digger standing in the ball's path receives it, so 'who plays it' mixes ball direction with where the defence already stood. Depth labels avoid this by using the ball itself.
- Context is measured around take-off and contact but treated as known at every offset, which makes the baseline harder to beat.
- Hitter kinematics come from one sideline camera at 25 fps in the image plane; a wrist snap of a few degrees is below what the video resolves, so 'no cue' means no cue visible in this footage.

**Coaching takeaway: read the arm for pace, the ball for place.** A short, slow arm swing signals an off-speed shot before contact; where the ball goes is only visible from the ball itself, one to two frames (40-80 ms) after it leaves the hand.

## 8 Hindsight gaps on missed balls

**This section uses hindsight.** It looks up where the ball actually landed and asks how far the nearest digger was from that spot at attack contact. It is an upper bound on what better positioning could have saved, not a prediction: no digger could have known the landing spot at contact (Section 7), and a digger who moved would also have changed the attacker's choice.

The automatic floor flag (`arr_floor`, arrival inside the defending half court, 0-9 m deep and wide) selects 62 clips. We audited these 62 clips by eye. Verdicts: 9 floor, untouched; 9 floor after a touch; 17 dug; 3 blocked or other; 24 unclear. So 17 of the 62 flagged clips were in fact dug and 24 could not be decided. The unaudited figure (before audit) was a median gap of 1.79 m on all 62; it should not be used. The analysis set is the 18 clips from 17 videos judged to be floor balls, untouched or after a touch (primary); the strict subset keeps only balls nobody touched. The samples are small, so all intervals are wide. The clip list of missed balls used for the companion reel (`miss_clips.csv`) has 48 clips, 30 with a reliable landing.

| Subset | n (videos) | Median gap | Within 1 m | Within 2 m | Within 3 m |
|---|---|---|---|---|---|
| untouched + after touch (primary) | 18 (17) | 2.01 m (95% CI 1.26 to 2.51) | 22% (95% CI 5 to 41) | 50% (95% CI 29 to 70) | 89% (95% CI 71 to 100) |
| untouched only (strict) | 9 (9) | 2.51 m (95% CI 1.67 to 3.22) | 0% (95% CI 0 to 0) | 22% (95% CI 0 to 56) | 78% (95% CI 44 to 100) |

*Remaining gap after a shift of at most R metres* (primary set, n = 18; the nearest digger moves straight towards the landing):

| Shift cap R | Landings fully closed (gap <= R) | Median gap left after shift |
|---|---|---|
| 0.5 m | 11% (95% CI 0 to 29) | 1.51 m (95% CI 0.76 to 2.01) |
| 1 m | 22% (95% CI 5 to 41) | 1.01 m (95% CI 0.26 to 1.51) |
| 1.5 m | 33% (95% CI 11 to 59) | 0.51 m (95% CI 0.00 to 1.01) |
| 2 m | 50% (95% CI 29 to 70) | 0.11 m (95% CI 0.00 to 0.51) |

![Figure: Distance from each audited floor landing to the nearest digger at contact (grey), and the distance left if that digger had moved at most R m towards it (red, R = 0.5-2 m). Hindsight: uses the observed landing.](figures/hindsight_gap_ecdf.png)

Reading: on the 18 balls that, by eye, landed on the floor inside the court (a small sample), the nearest digger stood a median 2.01 m from the landing, and a shift of at most 1 m would have put a digger on the landing spot in 22% of them (95% CI 5 to 41%). Because the shift is aimed at the known landing, these shares are the most that any positioning rule restricted to R metres could achieve on these balls; the read-based rule of Section 7.5, which does not know the landing, recovers only a small part of it.

## 9 Limitations

- **Camera and projection error.** All positions come from a single sideline broadcast camera. Foot points projected through the homography have a median error of about 0.35 m against EPFL ground truth on the four videos where it exists; errors grow towards the far side of the court and for players in the air.
- **Calibration quality.** Homographies are marginal on some videos (unusual zoom, few visible lines, occlusion by graphics); such clips are dropped, which may bias the sample towards wide, stable shots.
- **Short tracks.** Player boxes exist only for ten frames either side of the annotated frame, which limits the timing analysis and the movement features.
- **Weak 3D ball.** The ghost's arrival point is the feet of the player who touched the ball or the floor projection of the ball. A ballistic 3D fit from the single sideline camera (Section 4.13) is usable only along the court (about 0.15-0.57 m landing error) and not across it (1.7-2.4 m), is far off from the first few frames (7-9 m), and puts only 18-26% of dug balls within reach of the toucher; it serves only the depth label of Section 7. Arrival height and the across-court direction of the ball are not modelled reliably.
- **Outcome labels.** Dig outcomes are inferred from the annotated action sequence, not from scoring data. Kills are rare (6% here) because annotated rallies skew long, so the reach kernel has few failures to learn from.
- **Sample size.** 900 usable clips from 54 videos, of which 569 have a usable arrival point. Intervals resample whole videos and are wide; rare zones are especially fragile.
- **Counterfactual, model-internal value.** The ghost gain is measured by the value model; its discrimination of observed digs is not distinguishable from chance and its Brier score is worse than the base rate's (Section 5.2). The only check against observed arrivals that is not biased towards the actual positions uses 73 arrivals. The gain has not been validated by intervention (e.g. by asking a team to stand at ghost positions), and it ignores what a moved digger would do to the attacker's choice.
- **Arrival labels depend on positioning.** For touched balls the arrival point is the toucher's feet, so arrival labels, and therefore the arrival model and the realised-arrival check over all arrivals, are shaped by where defenders actually stood. Section 7 avoids this for depth and line/cross; its receiver label ('who plays it') remains partly circular.
- **Automatic arrival and landing detection is unreliable.** In the by-eye audit of the 62 clips flagged as floor landings, the arrival frame was correct in only 36 of 62. Any analysis that depends on it, including the earlier value-model evaluation on independent arrivals, inherits that noise.
- **Hindsight is not prediction.** Section 8 uses the observed landing, so its gaps bound what positioning could save; they do not show that any rule available at contact would save it.
- **Kernel identification.** Kills are few, so the reach kernel is weakly identified: the fitted leak ranges from 0.19 to 0.68 across folds and the flight-time term c sits at its bound of 0 in 4 of 5 folds. The model-internal gain depends on the leak (Section 5.4).
- **Model uncertainty.** Clustered bootstrap CIs hold the fitted models fixed; whole-pipeline reruns with new seeds or resampled videos can move the estimates by more than the main-run CI suggests (compare the columns of the robustness table in Section 5.3).
- **Ghosts and average positioning.** The imitation baseline reproduces 81% of the model-internal gain at R = 1.0 m, so the ghost is better read as 'stand where an average professional team stands' than as an optimal positioning.
- **Compute.** The GPU is an AMD card, so pose inference ran through ONNX Runtime with DirectML; all model training ran on the CPU.

## 10 Conclusion

A broadcast-only pipeline (court calibration, pose, roles, an arrival model and a reach kernel) is enough to pose the ghost-defender question for volleyball back-row defence, but not to answer it in the optimiser's favour. Under the model, the ghost raises the expected dig probability at R = 1.0 m by 1.8 pp (95% CI 1.4 to 2.2) (naive in-sample 2.9 pp (95% CI 2.4 to 3.4)); this is a model-internal estimate, not an observed change in digs. Most of it is imitation of average positioning: a context-only imitation baseline captures 81% of the gain, and the ghost beats it by 0.36 pp (95% CI 0.16 to 0.62), a margin whose sign whole-pipeline seed reruns do not reproduce (mean -0.07 pp (sd 0.31, range -0.46 to 0.38, 5 runs)). Scored at the ball's observed arrival point instead, the ghost changes the dig probability by -2.6 pp (95% CI -3.5 to -1.9) over all 547 usable arrivals (biased towards the actual positions, because a touched ball's arrival label is the toucher's feet) and by -0.4 pp (95% CI -2.8 to 2.1) over the 73 independent arrivals from 41 videos.

The root cause is that, from a single sideline broadcast camera, where the ball arrives is not predictable before contact, and the arrival labels used for the ghost are tied to the toucher's feet and hence partly to where the defence already stood. Reading the attack with temporal kinematics and an offset sweep (-8..+4 frames at 25 fps), no attacker, setter, block or digger-movement cue set beats a context baseline (zone, hitter's spot, block) at or before contact after multiple-testing correction. The ball's first frames after contact do: depth from +1 frame; who plays it from +1 frame; line vs cross is never called better than context. Continuous landing depth reaches held-out R^2 0.40 two frames after contact. The one body cue that carries information is pace: arm-swing kinematics predict the ball's speed off the hand (R^2 0.30 vs 0.12 for context at contact).

In hindsight, on the 18 balls that, by eye, landed on the floor inside the court (a small sample), the nearest digger stood a median 2.01 m from the landing, and a shift of at most 1 m would have put a digger on the landing spot in 22% of them (95% CI 5 to 41%); this uses the outcome and bounds what positioning could save rather than predicting it.

For coaching, the evidence supports a modest message: **read the arm for pace, the ball for place.** Base positions close to the league average are hard to beat from this footage, and the one pre-contact cue we can see tells a digger how hard the ball will come, not where. Answering where to stand needs ball tracking in 3D (a second camera or higher frame rate) and labels that do not depend on the defenders' feet.

## 11 Reproducibility

Code lives in the `vbghost` package. Every number, table and figure in this document is regenerated from the result files of the modelling and analysis steps (`metrics.json`, `ghosts.parquet`, `analysis/cues.json`, `analysis/timing.json`, `analysis/readiness.json`, `read/metrics.json`, `read/importance.json`, `ghosts_hindsight.parquet`, `miss_clips.csv`, and `../arrival3d.parquet` for the 3D-ball counts). The read analysis itself is produced by `scripts\run_read_model.py`, the 3D ball fit by `scripts\run_ball3d.py` and validated by `scripts\eval_ball3d.py` (console output only; its figures are quoted as constants and flagged in `notes_for_author.md`):

1. `scripts\make_figures.py --results <results dir> --out paper\figures`
2. `scripts\make_paper.py --results <results dir> --out paper`

Random seed: 0; folds: 5; bootstrap resamples: 400; movement radii: 0.5, 1, 1.5, 2 m; headline radius: 1.0 m. Results directory used for this build: `D:\Data\vball-ghost-defender\derived\results`. Sections that the result files mark as skipped are reported as *not estimable* rather than filled in.

Companion videos (not embedded in the HTML): `paper\video\ghost_reel.mp4` (actual vs ghost positions on example attacks), `paper\video\ghost_diggers_60s.mp4` (a 60-second overview), and `paper\video\replay3d\` (3D replays of the fitted ball trajectory for selected clips).

## References

- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289-300.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. and Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1-C68.
- Fernández, J. and Bornn, L. (2018). Wide Open Spaces: A statistical technique for measuring space creation in professional soccer. *MIT Sloan Sports Analytics Conference*.
- Hartley, R. and Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press.
- Ibrahim, M. S., Muralidharan, S., Deng, Z., Vahdat, A. and Mori, G. (2016). A hierarchical deep temporal model for group activity recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
- Jiang, T. et al. (2023). RTMPose: Real-time multi-person pose estimation based on MMPose. arXiv:2303.07399.
- Le, H. M., Carr, P., Yue, Y. and Lucey, P. (2017). Data-driven ghosting using deep imitation learning. *MIT Sloan Sports Analytics Conference*.
- Lin, T.-Y. et al. (2014). Microsoft COCO: Common objects in context. *European Conference on Computer Vision (ECCV)*.
