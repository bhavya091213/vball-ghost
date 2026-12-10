## 2 Related work

**Ghosting.** Le et al. (2017) introduced data-driven ghosting: deep imitation learning on tracking data to show where an average team's defenders would have been in a given situation. Our imitation baseline follows that idea in a much smaller setting. Our main ghost is different in kind: it optimises an explicit value function under a movement constraint, so it asks what *should* have happened under the model rather than what typically happens.

**Space and control models.** Fernández and Bornn (2018) quantified space occupation and creation in professional soccer from tracking data. Our reach kernel and coverage value play a similar role for volleyball defence: they turn positions and a distribution of where the ball will go into an expected probability of control.

**Volleyball video.** Ibrahim et al. (2016) released the Volleyball dataset with player boxes and individual and group-activity labels for group activity recognition. We reuse its clips, boxes and labels, but for court-level geometry rather than recognition.

**Pose and geometry.** Player keypoints come from an RTMPose model (Jiang et al., 2023) producing COCO-17 keypoints (Lin et al., 2014). Court calibration uses planar homographies (Hartley and Zisserman, 2004). Cross-fitting follows the sample-splitting logic of Chernozhukov et al. (2018), and multiple testing is controlled with the Benjamini-Hochberg procedure (Benjamini and Hochberg, 1995).
