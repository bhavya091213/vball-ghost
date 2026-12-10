## 4 Method

### 4.1 Court calibration

For every frame we estimate a homography H that maps image pixels to the floor plane in metres (court length 0..18 m, width 0..9 m). Candidate homographies are fitted to detected white court lines, refined against a line-distance map, chained between frames with image registration, temporally smoothed, and scored by line agreement and by how many player feet fall inside the court. A frame is used only when its homography is flagged valid; a clip is used only when the homography is valid at the contact frame and the clip score passes a threshold.

### 4.2 Pose, players and roles

Player boxes come from the dataset tracks. Keypoints (COCO-17) are estimated for every tracked player with RTMPose. Because the dataset is not a tracking benchmark, the floor position of a player is the projection of the bottom-centre of the box (or the ankles when visible) through H. The contact frame is located from the ball trajectory and the attacker's labels; the attacker is the spiking player, blockers are defenders within 2 m of the net near the attack point, and the three diggers are the remaining defenders who are not off-blockers, ordered left (L), middle (M) and right (R) across the court.

### 4.3 Canonical defending frame

All positions are re-expressed for the defending team: d is the distance from the net (0 at the net, 9 at the end line) and w the distance from the defenders' left sideline as they face the net. The attacker therefore has negative d. The transformation is a proper rotation for attacks from either side, so left stays left. Attacks are grouped into zones by the attacker's position: zone 4 (w > 6 m, the defenders' right), zone 3 (middle), zone 2 (w < 3 m, the defenders' left) and back-row attacks (attacker more than 2.5 m behind the net).

### 4.4 Arrival model

The arrival point is where the ball reaches the defending side: the feet of the defender who touched it, or the floor projection of the ball when nobody did. We compare an unconditional kernel density, a zone-conditional kernel density, a pooled model and a mixture density network, all evaluated by held-out log-likelihood with folds grouped by video. The model used for ghosts is `{{ghost_arrival_model}}`. The arrival model takes only the attack context as input, but its training labels are not independent of positioning: for a touched ball the arrival label is the toucher's feet, so where defenders stood shapes where arrivals are recorded. We therefore also report a check restricted to arrivals that are not tied to a defender (Section 4.10).

### 4.5 Reach kernel

The probability that digger k reaches a ball arriving at distance r_k from them is a logistic reach kernel, logit q_k = a + r_k (b + c F0 / flight) + e speed_k with b, c <= 0, so q falls monotonically with distance and falls faster for short flights. Flight time is predicted from the attacker-to-arrival distance, because the observed flight is truncated by the touch. The parameters a, b, c, e and the leak below are fitted jointly on observed dig outcomes. The kernel source for this run is `{{kernel_source}}` ("prior" means fixed prior parameters were used because the data could not support a fit).

### 4.6 Value function

For defensive positions P and attack context x, the value is the expected probability that at least one defender digs the ball, conditional on an in-court arrival:

V(P | x) = E over a ~ p(a | x) of [ 1 - (1 - leak) Π_k (1 - q(|a - p_k|, flight(a))) ],

where the product runs over the three diggers and the fixed off-blockers. The leak is the probability that a ball is kept in play although no modelled digger reaches it; it is fitted freely in (0, 0.9) and is not small (Section 5.4), so it bounds how much repositioning can change V. We rerun the pipeline with the leak fixed at 0 and at its old upper bound to show how much the gain depends on it. Expectations use {{n_mc}} common Monte-Carlo arrival draws per sample, so V is a smooth deterministic function of positions.

### 4.7 Constrained ghost optimisation

The ghost maximises V over the three digger positions subject to: each digger within R m of their actual position (R in {{radii}} m), inside the defending half, and pairwise separation of at least {{min_sep}} m (or the actual separation, if smaller). The actual configuration is always feasible, so under the optimising model the ghost is never worse than the actual positions. We solve this with multi-start projected gradient ascent.

### 4.8 Split-half, cross-fitted scoring

Scoring a ghost with the model that chose it is optimistic (a winner's curse). Every per-sample quantity therefore comes from models fitted on other videos ({{n_folds}} outer folds grouped by video). Within each outer fold the training videos are split into two halves, and each half gets its own arrival model, reach kernel and flight-time model. The ghost is optimised with the half-1 models and scored, together with the actual positions, with the half-2 models, so the scorer shares no fitted component with the optimiser. We call V_ghost - V_actual under this scoring the *model-internal gain*: it removes the winner's curse but is still measured in the model's own currency, not in observed digs. The *naive* gain optimises and scores with the same model and is reported only to show the optimism. Confidence intervals come from {{n_boot}} bootstrap resamples of whole videos with the fitted models held fixed.

### 4.9 Imitation baseline

Following the ghosting idea of Le et al. (2017), an imitation model predicts the average professional positions from the attack context alone (best candidate on held-out error: `{{imitation_best}}`). Its positions are scored with the same split-half scorer, which tells us how much of the ghost's model-internal gain an "average team" would already capture; the ghost-minus-imitation contrast is the part of the gain that imitation does not explain.

### 4.10 Realised-arrival check

The model-internal gain averages over a modelled arrival distribution. As a check that uses the data more directly, we also evaluate the out-of-fold (half-2) reach kernel at the ball's *observed* arrival point and compare the probability that the ghost versus the actual positions reach it. Over all usable arrivals this is biased towards the actual positions, because for touched balls the arrival label is the toucher's feet. The *independent* variant keeps only floor landings and arrivals that are not attached to a defender track; it is unbiased in this respect but small.

### 4.11 Controls

We rerun the pipeline at R in {1, 2} m under three controls. *Context-free arrival* (kde_uncond) keeps the real kernel and flight model but uses one unconditional arrival density, so the ghost cannot use attack context. *Arrival permuted* keeps the real kernel and flight model but trains the arrival models on arrival points permuted across rows. *All arrival columns shuffled* shuffles every arrival column for every model, so the kernel itself is refit on noise and flattens; it shows only that the pipeline does not manufacture gains from a meaningless value function, not whether attack context matters. A ghost that relies on reading the attack should lose most of its gain under the first two.

### 4.12 Calibration and robustness

The value model is checked against observed dig outcomes by AUC and by the Brier score compared with predicting the constant base rate. Isotonic and Platt recalibration maps are fitted on the other folds' out-of-fold V; we report their scores, but all gains stay on the raw model scale. Finally an outer loop reruns the whole pipeline (folds, models, optimisation) with new random seeds and on video-bootstrap resamples, to show how much the estimates move when the models themselves are refitted; the clustered CI above does not capture this.

### 4.13 3D ball-trajectory attempt

To get arrival labels that do not depend on the defenders' feet, we tried to lift the ball to 3D. The camera is recovered from the floor homography with a pinhole model (median focal length {{b3d_focal}} px over clips); the recovered camera sits about {{b3d_cam_back_m}} m behind the sideline and {{b3d_cam_up_m}} m up, and player heights reproject to a median of {{b3d_player_height_m}} m, a plausible check. Footage: {{b3d_fps}}. The ball's image track after contact is fitted with a ballistic model with quadratic drag. Of {{b3d_n}} clips, {{b3d_good}} fits are rated good, {{b3d_approx}} approximate and {{b3d_none}} failed (too few ball observations or no convergence). Validation against true floor landings and against the touching defender (`scripts/eval_ball3d.py`): the landing error along the court is about {{b3d_err_along}} m but {{b3d_err_across}} m across it, because the across-court axis is the camera's depth axis, which a single sideline view barely constrains; fitted from the first 3-6 frames only, as a pre-landing read would need, the error is about {{b3d_err_early}} m; and only {{b3d_reach_share}} of dug balls pass within reach of the toucher at touch time. We therefore use the 3D fit only for the along-court depth label in Section 7, never for the across-court position or for the ghost.
