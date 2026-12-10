# Pipeline contract (shared by all modules)

Goal: for every spike clip in the Ibrahim Volleyball dataset, recover where the three
back-row diggers stood at attack contact, where the ball went, and whether it was dug;
then learn (a) an imitation ghost, (b) a value-optimal ghost, (c) which cues predict
the attack.

## Paths
- Repo: `D:\dev\vball-ghost-defender` (code only). Venv: `.venv\Scripts\python.exe`.
- Data root: env `VBGHOST_DATA`, default `D:\Data\vball-ghost-defender`.
  - `kaggle\...` raw Volleyball dataset (frames + `annotations.txt`), read-only.
  - `extras\tracking\volleyball_tracking_annotation\<vid>\<clip>\<clip>.txt`
    lines: `track_id x1 y1 x2 y2 frame lost grouping generated action`
  - `extras\ball\volleyball_ball_annotation\<vid>\<clip>.txt` 41 lines `x y` (0 0 = not visible)
  - `extras\epfl\final_version\<vid>\{calibration,homography_rectified_template,player_positions,player_positions_image,poses}.json` (videos 1, 2, 28, 29)
  - `models\` downloaded weights. `derived\` everything we compute.
- Never write into `kaggle\` or `extras\`.

## Clip indexing
A clip is `(vid:int, clip:int)`; `clip` is the frame id of the annotated middle frame.
Frames on disk are `<clip-20>.jpg .. <clip+20>.jpg` (41). Arrays indexed by frame use
length 41 with index `i = frame_id - (clip - 20)`; index 20 is the annotated frame.
Missing data is NaN (floats) or False in a paired `ok` mask.

## World court frame (metres)
- `X` along the court length, 0..18. `X=0` is the end line of the team on the LEFT of
  the image, net at `X=9`.
- `Y` across the court, 0..9. `Y=0` is the sideline NEAREST the camera (bottom of image).
- Homography `H` (3x3) maps image pixels (x, y, 1) to world (X, Y, 1) on the floor plane.

## Canonical defending frame (metres)
Per attack, coordinates are re-expressed for the defending team:
- `d` = distance from the net, 0..9 (0 at net, 9 at defending end line).
- `w` = lateral position 0..9 measured from the defending team's LEFT sideline when
  they face the net.
- Attack from the left (`l_spike`, defenders on X in [9,18] facing -X, their left is
  the near/camera sideline Y=0): `d = X - 9`, `w = Y`; inverse `X = 9 + d`, `Y = w`.
- Attack from the right (`r_spike`, defenders on X in [0,9] facing +X, their left is
  the far sideline Y=9): `d = 9 - X`, `w = 9 - Y`; inverse `X = 9 - d`, `Y = 9 - w`.
- Both are proper rotations (linear part +I / -I, det +1), never mirrors, so left stays
  left for the defenders. `vbghost.geometry.court.world_to_canonical` /
  `canonical_to_world` implement this and are the single source of truth.

## Annotation coverage (verified on the real extras)
- Tracking files cover only 20 frames, `clip-10 .. clip+9` (indices 10..29); other
  indices are NaN. 4830 files, mostly 12 tracks (ids 0..11). `lost`=box outside view,
  `grouping`=in primary group activity, `generated`=interpolated (~80% of rows).
  Actions can change over time; `vbghost.io.tracks` reports the middle-frame label.
- Ball files: 41 lines for all 4830 clips; ~86% of clips have >= 40 visible frames.

## Derived artefacts
- `derived\court\<vid>\<clip>.npz`: `H` float64 [41,3,3], `ok` bool [41], `score` float [41].
- `derived\pose\<vid>\<clip>.npz`: `kpts` float32 [n_tracks,41,17,3] (x, y in image px,
  conf; COCO-17 order), `track_ids` int [n_tracks].
- `derived\samples.parquet`: one row per spike clip (schema owned by `vbghost.features`).

## Code rules
- Package `src/vbghost`, small focused files (<400 lines), type hints, no mutation of
  inputs, explicit errors, pytest tests under `tests/`.
- GPU = AMD RX 6900 XT: inference through `onnxruntime-directml`
  (`providers=["DmlExecutionProvider","CPUExecutionProvider"]`, fixed batch size).
  Never `pip install onnxruntime` or `onnxruntime-gpu` into `.venv` (conflicts).
- Never run `rm`; move things to `D:\Data\vball-ghost-defender\_retired\` instead.

## `derived\samples.parquet` schema (one row per spike clip; canonical frame, metres)
All court quantities are in the canonical defending frame (`d` from net, `w` from the
defenders' left). Attackers are on the other side of the net, so their `d` is NEGATIVE
(`d = -2` means 2 m from the net on the attacking side). Time is in frames (`fps` is
unknown, about 25-30); `c` = contact frame index.
- ids / quality: `vid, clip, attack_from` (`left`/`right`), `c, contact_method,
  court_ok` (homography `ok` at `c`), `court_score` (clip `ref_score`, else the frame
  score), `court_frame_score, court_ok_frac, court_src_gap, roles_valid, roles_reason,
  attack_w, n_def, n_att, n_off, img_w, img_h, usable, unusable_reason` (`;`-joined:
  no_ball_at_contact, no_tracks, no_court, court_bad, court_not_ok_at_c,
  court_low_score [< `--min-court-score`, default 0.4], no_attacker, roles_invalid,
  digger_out_of_bounds [digger outside d -1..13, w -3..12], diggers_too_shallow
  [deepest digger < 3 m from the net: a squashed homography])
- attacker: `att_d, att_w` (feet at take-off = lowest box bottom in the 8 frames before
  `c`), `att_vd, att_vw` (approach velocity m/frame before take-off), `att_reach_rel`
  (ball height above the attacker box bottom at `c` / box height), pose at `c`:
  `att_shoulder_ang` (deg, image), `att_hip_ang`, `att_sh_hip_twist` (difference),
  `att_torso_lean`, `att_arm_elbow_ang` (hitting arm = higher wrist), `att_arm_side`
  (L/R hitting arm, NA without pose), `att_arm_abduction`, `att_pose_conf`; direction-
  normalised copies `att_shoulder_ang_n, att_hip_ang_n, att_sh_hip_twist_n,
  att_torso_lean_n, att_arm_dir_n` (image x mirrored for `right` so +x faces the
  defence); `att_idx` (take-off frame)
- set / ball before contact: `set_vx, set_vy` (image px/frame over the 5 frames before
  `c`, divided by the image width), `set_dw` (lateral travel of the ball's floor
  projection proxy over the 10 frames before `c`, metres along `w`, signed),
  `ball_c_x, ball_c_y` (px), `post_vx, post_vy` (same normalisation, after `c`).
  `set_vx, post_vx` are raw image directions, NOT direction-normalised (flip the sign
  for `right` attacks to get "towards the defence")
- block: `n_block` (0..3: defenders within 2 m of the net and 2.5 m in `w` of the
  attack point, `blocking` labels first), `block_w_min, block_w_max, block_w_mean,
  block_rel_w`
  (= `block_w_mean - att_w`), `block_span`
- diggers k in {L, M, R} (ordered by `w`): `dig{k}_d, dig{k}_w` at `c`; the same at
  `c-5` as `dig{k}_d_m5, dig{k}_w_m5`; `dig{k}_speed` (m/frame over the 3 frames before
  `c`); pose at `c`: `dig{k}_crouch` (hip-to-ankle height / shoulder-to-ankle height),
  `dig{k}_knee_ang`, `dig{k}_stance_w` (ankle distance / torso length),
  `dig{k}_wrist_rel_hip` (mean wrist y minus hip y over torso length; positive = hands
  below hips), `dig{k}_hands_apart` (wrist distance / shoulder width), `dig{k}_pose_conf`
- off-blockers (defending, non-blocker, non-digger), up to 3, ordered by `w`:
  `off{j}_d, off{j}_w`; with 6 defenders there are `3 - n_block` of them, so `off1/off2`
  are usually NaN
- outcome: `next_outcome` (dug/blocked_or_covered/kill/attack_error_or_block/
  terminal_unknown; rule in `vbghost.events.rally_outcome`), `outcome` (same value,
  Categorical), `outcome_source` (rally_next/winpoint/winpoint_standalone/next_rally/
  none), `outcome_conf` (heuristic 0..1), `terminal` (spike ended the annotated rally),
  `next_gap`,
  `arr_idx, arr_reason, arr_track_role` (digL/digM/digR/off/blocker/attacker_side/none),
  `arr_d, arr_w` (court position where the ball arrived: the toucher's feet, or the
  floor projection of the ball; NaN with `arr_oob` = True when outside d -10..13,
  w -3..12), `arr_quality` (good/approx/none), `arr_floor`, `arr_block_touch` (ball
  clearly deflected by a blocker), `arr_block_pass` (ball flew past a blocker box),
  `flight_frames`
  (= `arr_idx - c`), `touched` (bool: a defender got to the ball), `dug` (nullable
  bool: True for `dug`, False for `kill`, `<NA>` with `dug_source='excluded'` for
  `blocked_or_covered`/`attack_error_or_block`, image fallback for `terminal_unknown`;
  rule in `vbghost.features.labels`, with `dug_strict` = `next_outcome == "dug"`),
  `dug_source`, `label_conflict`, `dig{k}_tid`.
- `derived\sequences.npz`: per-sample time series aligned on `c` with offsets -10..+9
  (NaN-padded): `att_kpts` [N,20,17,3] normalised to the attacker box, `dig_dw`
  [N,3,20,2] (NaN outside the digger plausibility box), `ball_px` [N,20,2] (divided by
  image width, NOT mirrored for `right` attacks), `row` [N] index into samples.
