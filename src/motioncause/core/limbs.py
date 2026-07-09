"""Humanoid limb kinematics — organic joint drift + stick-figure render."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from motioncause.core.signals import MotionSignals

JOINTS = (
    "root",
    "spine",
    "neck",
    "head",
    "l_shoulder",
    "l_elbow",
    "l_wrist",
    "r_shoulder",
    "r_elbow",
    "r_wrist",
    "l_hip",
    "l_knee",
    "l_ankle",
    "r_hip",
    "r_knee",
    "r_ankle",
)

BONES = (
    ("root", "spine"),
    ("spine", "neck"),
    ("neck", "head"),
    ("spine", "l_shoulder"),
    ("l_shoulder", "l_elbow"),
    ("l_elbow", "l_wrist"),
    ("spine", "r_shoulder"),
    ("r_shoulder", "r_elbow"),
    ("r_elbow", "r_wrist"),
    ("root", "l_hip"),
    ("l_hip", "l_knee"),
    ("l_knee", "l_ankle"),
    ("root", "r_hip"),
    ("r_hip", "r_knee"),
    ("r_knee", "r_ankle"),
)


@dataclass
class JointTrajectory:
    """Joint angles (radians) + gait phase."""

    angles: dict[str, float] = field(default_factory=dict)
    t: int = 0
    phase: float = 0.0
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "angles": {k: round(v, 4) for k, v in self.angles.items()},
            "t": self.t,
            "phase": round(self.phase, 4),
            "confidence": round(self.confidence, 4),
        }

    @staticmethod
    def neutral() -> JointTrajectory:
        return JointTrajectory(angles={j: 0.0 for j in JOINTS}, t=0, phase=0.0, confidence=0.5)


def _behavior_pose(behavior: str, intent: str, emotion: str) -> dict[str, float]:
    b = (behavior or "").lower()
    i = (intent or "").lower()
    e = (emotion or "").lower()
    pose = {j: 0.0 for j in JOINTS}

    if b == "crisis" or e in ("fear", "angry"):
        pose["l_shoulder"] = -0.55
        pose["r_shoulder"] = -0.55
        pose["l_elbow"] = 0.9
        pose["r_elbow"] = 0.9
        pose["spine"] = 0.15
    elif e == "happy" or b == "creative":
        pose["l_shoulder"] = 0.35
        pose["r_shoulder"] = 0.45
        pose["l_elbow"] = 0.4
        pose["r_elbow"] = 0.5
        pose["spine"] = -0.05
    elif i in ("question", "assist"):
        pose["r_shoulder"] = 0.55
        pose["r_elbow"] = 0.85
        pose["neck"] = 0.1
    elif e == "sad":
        pose["spine"] = 0.25
        pose["neck"] = 0.2
        pose["l_shoulder"] = -0.2
        pose["r_shoulder"] = -0.2
    return pose


class HumanoidBody:
    """Damped joint integrator driven by MotionSignals."""

    def __init__(self, *, damp: float = 0.78) -> None:
        self.damp = damp
        self.state = JointTrajectory.neutral()

    def reset(self) -> None:
        self.state = JointTrajectory.neutral()

    def step(self, signals: MotionSignals) -> JointTrajectory:
        target = _behavior_pose(signals.behavior, signals.intent, signals.emotion)
        gait = 0.15 + 0.55 * float(np.clip(signals.motion, 0, 1)) + 0.2 * signals.arousal
        # Do not mutate prior returned state in-place (callers may hold references).
        phase = float(self.state.phase) + gait

        # Walking cycle on legs
        target["l_hip"] = 0.35 * math.sin(phase)
        target["r_hip"] = 0.35 * math.sin(phase + math.pi)
        target["l_knee"] = 0.45 * max(0.0, math.sin(phase))
        target["r_knee"] = 0.45 * max(0.0, math.sin(phase + math.pi))
        target["l_shoulder"] = target.get("l_shoulder", 0.0) + 0.25 * math.sin(phase + math.pi)
        target["r_shoulder"] = target.get("r_shoulder", 0.0) + 0.25 * math.sin(phase)

        new_angles: dict[str, float] = {}
        for j in JOINTS:
            cur = self.state.angles.get(j, 0.0)
            tgt = target.get(j, 0.0)
            new_angles[j] = self.damp * cur + (1.0 - self.damp) * tgt

        self.state = JointTrajectory(
            angles=new_angles,
            t=self.state.t + 1,
            phase=phase,
            confidence=float(0.45 + 0.4 * min(1.0, signals.arousal + signals.motion)),
        )
        return self.state


def step_humanoid(signals: MotionSignals, body: HumanoidBody | None = None) -> JointTrajectory:
    """Convenience: one limb step (creates body if needed)."""
    body = body or HumanoidBody()
    return body.step(signals)


def _fk_points(traj: JointTrajectory, width: int, height: int) -> dict[str, tuple[int, int]]:
    """Very simple 2D FK for stick figure."""
    cx, cy = width // 2, int(height * 0.55)
    scale = min(width, height) * 0.22
    a = traj.angles

    def offset(base: tuple[float, float], ang: float, length: float) -> tuple[float, float]:
        return (base[0] + math.sin(ang) * length, base[1] - math.cos(ang) * length)

    root = (float(cx), float(cy))
    spine = offset(root, a.get("spine", 0.0), scale * 0.9)
    neck = offset(spine, a.get("neck", 0.0), scale * 0.35)
    head = offset(neck, a.get("head", 0.0), scale * 0.35)

    l_sh = offset(spine, -0.9 + a.get("l_shoulder", 0.0), scale * 0.45)
    l_el = offset(l_sh, -0.5 + a.get("l_elbow", 0.0), scale * 0.4)
    l_wr = offset(l_el, a.get("l_wrist", 0.0), scale * 0.35)

    r_sh = offset(spine, 0.9 + a.get("r_shoulder", 0.0), scale * 0.45)
    r_el = offset(r_sh, 0.5 + a.get("r_elbow", 0.0), scale * 0.4)
    r_wr = offset(r_el, a.get("r_wrist", 0.0), scale * 0.35)

    l_hip = offset(root, -0.35 + a.get("l_hip", 0.0), scale * 0.15)
    l_knee = offset(l_hip, 0.15 + a.get("l_knee", 0.0), scale * 0.5)
    l_ankle = offset(l_knee, a.get("l_ankle", 0.0), scale * 0.45)

    r_hip = offset(root, 0.35 + a.get("r_hip", 0.0), scale * 0.15)
    r_knee = offset(r_hip, -0.15 + a.get("r_knee", 0.0), scale * 0.5)
    r_ankle = offset(r_knee, a.get("r_ankle", 0.0), scale * 0.45)

    pts = {
        "root": root,
        "spine": spine,
        "neck": neck,
        "head": head,
        "l_shoulder": l_sh,
        "l_elbow": l_el,
        "l_wrist": l_wr,
        "r_shoulder": r_sh,
        "r_elbow": r_el,
        "r_wrist": r_wr,
        "l_hip": l_hip,
        "l_knee": l_knee,
        "l_ankle": l_ankle,
        "r_hip": r_hip,
        "r_knee": r_knee,
        "r_ankle": r_ankle,
    }
    return {k: (int(v[0]), int(v[1])) for k, v in pts.items()}


def render_stick_figure(
    width: int,
    height: int,
    traj: JointTrajectory,
    *,
    caption: str = "",
    bg_bgr: np.ndarray | None = None,
) -> np.ndarray:
    if bg_bgr is not None:
        img = bg_bgr.copy()
        if img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height))
    else:
        img = np.full((height, width, 3), 28, dtype=np.uint8)

    pts = _fk_points(traj, width, height)
    for a, b in BONES:
        cv2.line(img, pts[a], pts[b], (180, 220, 255), 2, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, p, 3, (120, 200, 255), -1, cv2.LINE_AA)
    cv2.circle(img, pts["head"], 10, (200, 230, 255), 2, cv2.LINE_AA)
    if caption:
        cv2.putText(
            img,
            caption[:60],
            (12, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
    return img
