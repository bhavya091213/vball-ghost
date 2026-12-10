"""Court keypoint detector (YOLO11n-pose exported to ONNX) run with onnxruntime-directml.

Output per image: the best court detection's 14 keypoints as [14,3] (x, y, conf) in
original image pixels, plus the box confidence. Index semantics are mapped to court
landmarks by the caller (see ``vbghost.geometry.homography`` / scripts/run_court.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROVIDERS = ["DmlExecutionProvider", "CPUExecutionProvider"]


@dataclass(frozen=True)
class CourtKeypoints:
    kpts: np.ndarray     # [K,3] x, y, conf in original pixels
    box_conf: float


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size x size (value 114)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, (left, top)


class CourtKeypointModel:
    """Fixed-batch ONNX runner. ``predict`` accepts any number of BGR images."""

    def __init__(self, onnx_path: str | Path, n_kpts: int = 14, threads: int = 0) -> None:
        """``threads``: ORT intra/inter-op threads (0 = ORT default, all cores)."""
        import onnxruntime as ort  # lazy: only the main venv's onnxruntime-directml

        path = Path(onnx_path)
        if not path.exists():
            raise FileNotFoundError(f"court keypoint ONNX not found: {path}")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads > 0:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=PROVIDERS)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.batch = int(inp.shape[0]) if isinstance(inp.shape[0], int) else 1
        self.size = int(inp.shape[2])
        self.n_kpts = n_kpts

    def _decode(self, out: np.ndarray, r: float, pad: tuple[int, int]) -> CourtKeypoints:
        # out: [C, N] with C = 4 + 1 + 3K  (cx, cy, w, h, cls, k0x, k0y, k0c, ...)
        conf = out[4]
        j = int(np.argmax(conf))
        k = out[5:5 + 3 * self.n_kpts, j].reshape(self.n_kpts, 3).astype(np.float64)
        xy = (k[:, :2] - np.array(pad, np.float64)) / r
        return CourtKeypoints(np.c_[xy, k[:, 2]], float(conf[j]))

    def predict(self, images: list[np.ndarray]) -> list[CourtKeypoints]:
        results: list[CourtKeypoints] = []
        for s in range(0, len(images), self.batch):
            chunk = images[s:s + self.batch]
            metas, blobs = [], []
            for im in chunk:
                lb, r, pad = letterbox(im, self.size)
                blobs.append(lb[..., ::-1].transpose(2, 0, 1))
                metas.append((r, pad))
            while len(blobs) < self.batch:  # fixed batch: pad with copies
                blobs.append(blobs[-1])
            x = np.ascontiguousarray(np.stack(blobs), dtype=np.float32) / 255.0
            out = self.sess.run(None, {self.input_name: x})[0]
            results.extend(self._decode(out[i], *metas[i]) for i in range(len(chunk)))
        return results
