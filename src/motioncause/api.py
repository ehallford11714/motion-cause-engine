"""Public SDK surface for MotionCause."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from motioncause.adapters.nfs import try_import_nfs_motion
from motioncause.core.drift import HeatmapDrift
from motioncause.core.limbs import HumanoidBody, JointTrajectory, render_stick_figure
from motioncause.core.signals import MotionSignals


@dataclass
class MotionStep:
    """One engine output step."""

    face_bgr: np.ndarray | None = None
    body_bgr: np.ndarray | None = None
    H_mean: float = 0.0
    V_mean: float = 0.0
    limbs: JointTrajectory | None = None
    backend: str = "motioncause"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "H_mean": round(self.H_mean, 4),
            "V_mean": round(self.V_mean, 4),
            "backend": self.backend,
            "meta": self.meta,
        }
        if self.limbs is not None:
            out["limbs"] = self.limbs.to_dict()
        out["has_face"] = self.face_bgr is not None
        out["has_body"] = self.body_bgr is not None
        return out


class MotionCauseEngine:
    """Causal loop: signals → H/V drift → face warp and/or humanoid limbs.

    Prefer thin re-export of NextFrameSeq ``motion`` when installed; otherwise
    use the built-in core (same conceptual loop, lighter implementation).
    """

    def __init__(self, *, prefer_nfs: bool = True, temporal_smooth: float = 0.72) -> None:
        self.prefer_nfs = prefer_nfs
        self.temporal_smooth = temporal_smooth
        self._nfs = try_import_nfs_motion() if prefer_nfs else None
        self._drift = HeatmapDrift(temporal_smooth=temporal_smooth)
        self._body = HumanoidBody()
        self._nfs_loop = None
        if self._nfs is not None:
            try:
                self._nfs_loop = self._nfs["CausalMotionLoop"](use_infill=False, temporal_smooth=temporal_smooth)
            except Exception:
                self._nfs_loop = None

    @property
    def backend(self) -> str:
        if self._nfs_loop is not None:
            return "nextframeseq"
        return "motioncause"

    def reset(self) -> None:
        self._drift.reset()
        self._body.reset()
        if self._nfs_loop is not None:
            self._nfs_loop.reset()

    def step_face(self, frame_bgr: np.ndarray, signals: MotionSignals | None = None) -> MotionStep:
        signals = signals or MotionSignals()
        if self._nfs_loop is not None:
            return self._step_face_nfs(frame_bgr, signals)
        return self._step_face_local(frame_bgr, signals)

    def step_body(
        self,
        signals: MotionSignals | None = None,
        *,
        width: int = 480,
        height: int = 360,
    ) -> MotionStep:
        signals = signals or MotionSignals()
        if self._nfs_loop is not None:
            return self._step_body_nfs(signals, width=width, height=height)
        return self._step_body_local(signals, width=width, height=height)

    def _step_face_local(self, frame_bgr: np.ndarray, signals: MotionSignals) -> MotionStep:
        warped, H, V, meta = self._drift.step_warp(frame_bgr, signals)
        v_mag = float(np.linalg.norm(V, axis=-1).mean()) if V is not None else 0.0
        return MotionStep(
            face_bgr=warped,
            H_mean=float(H.mean()) if H is not None else 0.0,
            V_mean=v_mag,
            backend="motioncause",
            meta=meta,
        )

    def _step_body_local(
        self, signals: MotionSignals, *, width: int, height: int
    ) -> MotionStep:
        traj = self._body.step(signals)
        body = render_stick_figure(width, height, traj, caption=f"t={traj.t} · {signals.emotion}")
        return MotionStep(
            body_bgr=body,
            limbs=traj,
            H_mean=0.35,
            backend="motioncause",
            meta={"caption": "organic joint drift"},
        )

    def _step_face_nfs(self, frame_bgr: np.ndarray, signals: MotionSignals) -> MotionStep:
        nfs = self._nfs
        assert nfs is not None and self._nfs_loop is not None
        sig = nfs["CausalMotionSignals"](
            valence=signals.valence,
            arousal=signals.arousal,
            motion=signals.motion,
            emotion=signals.emotion,
            behavior=signals.behavior,
            intent=signals.intent,
            horizon=signals.horizon,
        )
        aspects = nfs["aspects_from_signals"](
            valence=signals.valence,
            arousal=signals.arousal,
            emotion=signals.emotion,
            motion=signals.motion,
            horizon=signals.horizon,
        )
        mf = self._nfs_loop.step_face(frame_bgr, aspects, sig, apply_infill=False)
        return MotionStep(
            face_bgr=mf.face_bgr,
            H_mean=float(mf.H.mean()) if mf.H is not None else 0.0,
            V_mean=float(np.linalg.norm(mf.V, axis=-1).mean()) if mf.V is not None else 0.0,
            backend="nextframeseq",
            meta=mf.meta_dict() if hasattr(mf, "meta_dict") else {},
        )

    def _step_body_nfs(
        self, signals: MotionSignals, *, width: int, height: int
    ) -> MotionStep:
        nfs = self._nfs
        assert nfs is not None and self._nfs_loop is not None
        sig = nfs["CausalMotionSignals"](
            valence=signals.valence,
            arousal=signals.arousal,
            motion=signals.motion,
            emotion=signals.emotion,
            behavior=signals.behavior,
            intent=signals.intent,
            horizon=signals.horizon,
        )
        mf = self._nfs_loop.step_body(sig, width=width, height=height)
        limbs = None
        if mf.limbs is not None:
            limbs = JointTrajectory(
                angles=dict(mf.limbs.angles),
                t=int(mf.limbs.t),
                phase=float(mf.limbs.phase),
                confidence=float(mf.limbs.confidence),
            )
        return MotionStep(
            body_bgr=mf.body_bgr,
            limbs=limbs,
            H_mean=float(mf.H.mean()) if mf.H is not None else 0.0,
            backend="nextframeseq",
            meta=mf.meta_dict() if hasattr(mf, "meta_dict") else {},
        )


def rollout_face(
    frame_bgr: np.ndarray,
    signals: MotionSignals,
    *,
    steps: int = 4,
    prefer_nfs: bool = True,
) -> list[MotionStep]:
    """Roll organic face transitions for ``steps`` horizons."""
    eng = MotionCauseEngine(prefer_nfs=prefer_nfs)
    out: list[MotionStep] = []
    current = frame_bgr
    for i in range(steps):
        sig = MotionSignals(
            valence=signals.valence,
            arousal=min(1.0, signals.arousal + 0.06 * i),
            motion=signals.motion + 0.03 * i,
            emotion=signals.emotion,
            behavior=signals.behavior,
            intent=signals.intent,
            horizon=i + 1,
        )
        step = eng.step_face(current, sig)
        if step.face_bgr is not None:
            current = step.face_bgr
        out.append(step)
    return out


def rollout_body(
    signals: MotionSignals,
    *,
    steps: int = 8,
    width: int = 480,
    height: int = 360,
    prefer_nfs: bool = True,
) -> list[MotionStep]:
    """Roll humanoid limb trajectory."""
    eng = MotionCauseEngine(prefer_nfs=prefer_nfs)
    eng.reset()
    out: list[MotionStep] = []
    for i in range(steps):
        sig = MotionSignals(
            valence=signals.valence,
            arousal=min(1.0, signals.arousal + 0.04 * i),
            motion=signals.motion + 0.03 * i,
            emotion=signals.emotion,
            behavior=signals.behavior,
            intent=signals.intent,
            horizon=i + 1,
        )
        out.append(eng.step_body(sig, width=width, height=height))
    return out
