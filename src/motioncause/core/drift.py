"""Heatmap permission H + placement field V with temporal drift."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from motioncause.core.signals import MotionSignals


class HeatmapDrift:
    """Lightweight organic H·V drift (standalone; NFS has richer SVD/IV modes)."""

    def __init__(self, *, temporal_smooth: float = 0.72) -> None:
        self.temporal_smooth = float(np.clip(temporal_smooth, 0.0, 0.99))
        self._H: np.ndarray | None = None
        self._V: np.ndarray | None = None  # HxWx2
        self._t = 0

    def reset(self) -> None:
        self._H = None
        self._V = None
        self._t = 0

    def step_warp(
        self, frame_bgr: np.ndarray, signals: MotionSignals
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        h, w = frame_bgr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.42
        sigma = min(w, h) * 0.28

        H_new = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)).astype(np.float32)
        H_new /= max(float(H_new.max()), 1e-6)
        H_new *= float(0.55 + 0.45 * np.clip(signals.arousal, 0, 1))

        amp = float(2.0 + 10.0 * signals.motion + 6.0 * signals.arousal)
        ang = float(signals.valence) * 0.4
        fx = amp * np.cos(xx / max(w, 1) * np.pi + self._t * 0.15 + ang) * H_new
        fy = amp * np.sin(yy / max(h, 1) * np.pi + self._t * 0.12) * H_new
        mouth = np.exp(
            -(
                (xx - cx) ** 2 / (2 * (sigma * 0.7) ** 2)
                + (yy - (cy + h * 0.12)) ** 2 / (2 * (sigma * 0.4) ** 2)
            )
        )
        fy = fy + mouth * signals.valence * 6.0 * H_new
        V_new = np.stack([fx, fy], axis=-1).astype(np.float32)

        a = self.temporal_smooth
        if self._H is None or self._H.shape != H_new.shape:
            self._H, self._V = H_new, V_new
        else:
            self._H = a * self._H + (1 - a) * H_new
            self._V = a * self._V + (1 - a) * V_new

        self._t += 1
        map_x = (xx + self._V[:, :, 0]).astype(np.float32)
        map_y = (yy + self._V[:, :, 1]).astype(np.float32)
        warped = cv2.remap(
            frame_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        meta = {
            "t": self._t,
            "caption": "H gates | V places",
            "emotion": signals.emotion,
            "drift_magnitude": round(float(np.linalg.norm(self._V, axis=-1).mean()), 4),
        }
        return warped, self._H.copy(), self._V.copy(), meta
