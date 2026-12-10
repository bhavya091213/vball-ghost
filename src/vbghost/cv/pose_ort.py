"""Top-down RTMPose (COCO-17, SimCC head) inference through onnxruntime-DirectML.

Pre/post-processing mirrors rtmlib / mmpose: box -> centre/scale (padding 1.25,
aspect-ratio fix), affine warp, RGB mean/std normalisation, SimCC argmax decode
(split ratio 2.0, confidence = min of the x/y peak values).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_MEAN_T = tuple(float(x) for x in MEAN)
_STD_CHW = STD[:, None, None]
DML = "DmlExecutionProvider"
DEFAULT_PROVIDERS = (DML, "CPUExecutionProvider")
NUM_KPTS = 17


def boxes_to_center_scale(
    boxes_xyxy: np.ndarray, input_wh: tuple[int, int], padding: float = 1.25
) -> tuple[np.ndarray, np.ndarray]:
    """Boxes [n,4] -> centre [n,2], scale [n,2] with the model aspect ratio enforced."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    center = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    scale = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1) * padding
    aspect = input_wh[0] / input_wh[1]
    wide = scale[:, 0] > scale[:, 1] * aspect
    out = scale.copy()
    out[wide, 1] = scale[wide, 0] / aspect
    out[~wide, 0] = scale[~wide, 1] * aspect
    return center, out


def warp_matrix(center: np.ndarray, scale: np.ndarray, input_wh: tuple[int, int]) -> np.ndarray:
    """2x3 affine mapping image px -> model-input px for one (centre, scale)."""
    s = input_wh[0] / scale[0]  # aspect already fixed so x/y factors are equal
    return np.array(
        [[s, 0.0, input_wh[0] / 2 - s * center[0]], [0.0, s, input_wh[1] / 2 - s * center[1]]],
        dtype=np.float64,
    )


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    input_wh: tuple[int, int],
    split_ratio: float = 2.0,
) -> np.ndarray:
    """SimCC logits [n,K,Wx],[n,K,Wy] -> keypoints [n,K,3] (x, y image px, conf)."""
    ix = simcc_x.argmax(-1)
    iy = simcc_y.argmax(-1)
    vx = np.take_along_axis(simcc_x, ix[..., None], -1)[..., 0]
    vy = np.take_along_axis(simcc_y, iy[..., None], -1)[..., 0]
    conf = np.minimum(vx, vy)
    loc = np.stack([ix, iy], -1).astype(np.float64) / split_ratio  # model-input px
    wh = np.asarray(input_wh, dtype=np.float64)
    xy = loc / wh * scale[:, None, :] + center[:, None, :] - scale[:, None, :] / 2
    return np.concatenate([xy, conf[..., None]], -1).astype(np.float32)


class PoseEstimator:
    def __init__(
        self,
        model_path: str | Path,
        batch_size: int = 64,
        providers: Sequence[str] = DEFAULT_PROVIDERS,
        allow_cpu: bool = False,
    ) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), opts, providers=list(providers))
        active = self.session.get_providers()
        if not allow_cpu and (not active or active[0] != DML):
            raise RuntimeError(
                f"{DML} is not the active first provider (got {active}). Install "
                "onnxruntime-directml only, or pass allow_cpu=True to run on CPU."
            )
        self.providers = active
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_hw = (int(inp.shape[2]), int(inp.shape[3]))
        self.input_wh = (self.input_hw[1], self.input_hw[0])
        fixed = inp.shape[0]
        self.batch_size = int(fixed) if isinstance(fixed, int) else int(batch_size)
        self._buf = np.zeros((self.batch_size, 3, *self.input_hw), dtype=np.float32)

    # ---- preprocessing -------------------------------------------------
    def preprocess(self, image_bgr: np.ndarray, boxes_xyxy: np.ndarray):
        """Return (inputs [n,3,H,W] float32, centre [n,2], scale [n,2])."""
        boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
        center, scale = boxes_to_center_scale(boxes, self.input_wh)
        inputs = np.empty((len(boxes), 3, *self.input_hw), dtype=np.float32)
        for i in range(len(boxes)):
            m = warp_matrix(center[i], scale[i], self.input_wh)
            crop = cv2.warpAffine(image_bgr, m, self.input_wh, flags=cv2.INTER_LINEAR)
            blob = cv2.dnn.blobFromImage(crop, 1.0, self.input_wh, _MEAN_T, swapRB=True)[0]
            blob /= _STD_CHW  # (x - mean) / std, RGB, CHW (identical to the numpy form)
            inputs[i] = blob
        return inputs, center, scale

    # ---- inference -------------------------------------------------------
    def predict(self, inputs: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Run preprocessed crops in fixed-size batches (last batch zero-padded)."""
        n = len(inputs)
        out = np.empty((n, NUM_KPTS, 3), dtype=np.float32)
        b = self.batch_size
        for s in range(0, n, b):
            e = min(s + b, n)
            self._buf[: e - s] = inputs[s:e]
            if e - s < b:
                self._buf[e - s :] = 0.0
            sx, sy = self.session.run(None, {self.input_name: self._buf})
            out[s:e] = decode_simcc(
                sx[: e - s], sy[: e - s], center[s:e], scale[s:e], self.input_wh
            )
        return out

    def infer(self, image_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """All boxes of one image -> [n,17,3]."""
        boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, NUM_KPTS, 3), dtype=np.float32)
        return self.predict(*self.preprocess(image_bgr, boxes))

    def infer_crops(self, crops: Sequence[tuple[np.ndarray, Sequence[float]]]) -> np.ndarray:
        """Batched over (image, box) pairs, possibly from different images."""
        if not crops:
            return np.zeros((0, NUM_KPTS, 3), dtype=np.float32)
        parts = [self.preprocess(img, np.asarray(box)[None]) for img, box in crops]
        return self.predict(
            np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
        )
