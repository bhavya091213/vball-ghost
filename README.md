# vball-ghost — ghost diggers for indoor volleyball

A computer-vision and modelling pipeline over broadcast video of professional indoor
volleyball. For every spike clip it calibrates the court, locates the players and their
17-point (COCO) pose around attack contact, follows the ball, and builds one sample per
attack describing the three back-row diggers. A "ghost" is where the diggers would have
needed to stand, under a learned value model, to give the best modelled chance of
reaching the ball when each digger may shift at most R metres.

The accompanying write-up is `paper/paper.md`. All numbers below are taken from it.

## Findings

- 1,265 spike clips were processed; 900 from 54 videos had a valid court calibration at
  contact, an identified attacker and three plausibly placed diggers. 569 of these have a
  usable ball arrival point.
- Under the model, the ghost raises the expected dig probability at R = 1.0 m by 1.8
  percentage points (95% CI 1.4 to 2.2). This is a model-internal estimate. A context-only
  imitation of average professional positioning captures 81% of that gain.
- Scored at the ball's observed arrival point, the ghost does not dig more balls: -0.4 pp
  (95% CI -2.8 to 2.1) over the 73 independent arrivals from 41 videos.
- Where the ball goes is not predictable from the attacker's body before contact. No
  attacker, setter, block or digger-movement cue set beats a context baseline (zone,
  hitter's spot, block) at or before contact after multiple-testing correction. The
  ball's first frames after contact do carry depth and receiver information; line vs
  cross is never called better than context.
- Pace is the exception: arm-swing kinematics predict the ball's speed off the hand
  (held-out R^2 0.30 vs 0.12 for context at contact), with intervals separating from
  three frames (about 120 ms) before contact.
- In hindsight, on 18 hand-verified balls that landed on the floor inside the court, the
  nearest digger stood a median 2.0 m from the landing (95% CI 1.26 to 2.51). A shift of
  at most 1 m would have reached the landing in 22% of them (95% CI 5 to 41%). This uses
  the outcome and bounds what positioning could save; it is not a prediction.

The paper's summary for coaching: read the arm for pace, the ball for place.

## Limitations

- Single sideline broadcast camera. Foot positions projected through the court
  homography have a median error of about 0.35 m where ground truth exists, worse on the
  far side and for airborne players. Clips with poor calibration are dropped.
- Short tracks: player boxes exist only for ten frames either side of the annotated
  frame, so tracks end shortly after contact.
- Automatic arrival and landing detection is unreliable. In a by-eye audit of 62 clips
  flagged as floor landings, the arrival frame was correct in 36. The 3D ball fit is
  usable only along the court, not across it.
- Arrival labels for touched balls are the toucher's feet, so they partly reflect where
  the defence already stood.
- Small samples: 900 clips from 54 videos, 73 independent arrivals, 18 audited floor
  landings. Intervals resample whole videos and are wide.
- The value model does not discriminate observed digs better than chance, and the ghost
  gain has not been validated by intervention.

## Repository layout

```
src/vbghost/        Python package
  io/               loaders for annotations, tracks, ball positions, frames
  geometry/         court model and homographies
  cv/               court keypoints and pose inference (ONNX Runtime)
  events/           spike contact, outcome and role extraction
  features/         per-spike feature extraction (derived/samples.parquet)
  models/           arrival model, reach kernel, ghost optimiser, imitation, evaluation
  analysis/         cue, timing and readiness analyses
  read/             read model: what can be called about the attack, and when
  viz/, viz3d/      figures, paper generation, video and replay rendering
  edit/             compositor for the summary video
scripts/            command-line entry points (see below)
tests/              pytest suite (synthetic scenes; some tests need the real data)
paper/              paper.md, section templates and figures
docs/               pipeline-contract.md: data layout, frames of reference, schemas
```

## Running

Requires Python 3.12 (3.11+ per `pyproject.toml`) on Windows.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pip install scikit-learn lightgbm torch matplotlib pyarrow pillow tqdm joblib
.venv\Scripts\python.exe -m pip install onnxruntime-directml   # AMD/other DirectML GPUs
```

Pose inference uses `onnxruntime-directml`; do not install `onnxruntime` or
`onnxruntime-gpu` into the same environment. Pose weights (RTMPose, exported to ONNX) and
the court keypoint model are expected under `<data root>\models\`.

Set the data root with the `VBGHOST_DATA` environment variable (the default is
`D:\Data\vball-ghost-defender`). The expected layout is described in
`docs/pipeline-contract.md`. Main steps, in order:

1. `scripts\run_court.py` - per-frame court homographies (`scripts\eval_court.py` checks them)
2. `scripts\run_ball3d.py` - 3D ballistic ball arrival (`scripts\eval_ball3d.py` validates it)
3. `scripts\run_pose.py --only-with-court` - RTMPose on player boxes
4. `scripts\build_samples.py --only-with-court` - one row per spike clip
5. `scripts\train_models.py` - arrival model, reach kernel, ghosts, controls
6. `scripts\run_analysis.py` - cue, timing and readiness analyses
7. `scripts\run_read_model.py --out <data root>\derived\results\read` - read model
8. `scripts\make_figures.py --results <results dir> --out paper\figures`
9. `scripts\make_paper.py --results <results dir> --out paper`

Steps 3-6 are wrapped in `scripts\run_all.ps1`. Tests: `.venv\Scripts\python.exe -m pytest -q`.

## Data

No footage, frames or rendered videos are included in this repository. The source
material is the Volleyball dataset of Ibrahim et al. (CVPR 2016), which is YouTube-derived
and for research use only, together with its per-frame player tracking and ball
annotations and the EPFL ground-truth court positions for four of its videos. Obtain all
of these from their original sources and place them under the data root as described in
`docs/pipeline-contract.md`.

Figures that show broadcast frames (`paper/figures/examples.*`) and the self-contained
`paper/paper.html` are omitted from the repository for licensing reasons; `paper.md`
still references them. They are regenerated by `make_figures.py` and `make_paper.py`.
