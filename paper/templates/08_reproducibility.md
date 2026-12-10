## 11 Reproducibility

Code lives in the `vbghost` package. Every number, table and figure in this document is regenerated from the result files of the modelling and analysis steps (`metrics.json`, `ghosts.parquet`, `analysis/cues.json`, `analysis/timing.json`, `analysis/readiness.json`, `read/metrics.json`, `read/importance.json`, `ghosts_hindsight.parquet`, `miss_clips.csv`, and `../arrival3d.parquet` for the 3D-ball counts). The read analysis itself is produced by `scripts\run_read_model.py`, the 3D ball fit by `scripts\run_ball3d.py` and validated by `scripts\eval_ball3d.py` (console output only; its figures are quoted as constants and flagged in `notes_for_author.md`):

1. `scripts\make_figures.py --results <results dir> --out paper\figures`
2. `scripts\make_paper.py --results <results dir> --out paper`

Random seed: {{seed}}; folds: {{n_folds}}; bootstrap resamples: {{n_boot}}; movement radii: {{radii}} m; headline radius: {{headline_R}} m. Results directory used for this build: `{{results_dir}}`. Sections that the result files mark as skipped are reported as *not estimable* rather than filled in.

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
