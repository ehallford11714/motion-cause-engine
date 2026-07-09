"""Offline tests for MotionCause Engine."""

from __future__ import annotations

import json

import numpy as np

from motioncause import MotionCauseEngine, MotionSignals, rollout_body, rollout_face
from motioncause.adapters.nfs import nfs_available
from motioncause.core.limbs import HumanoidBody, step_humanoid


def _face(h: int = 90, w: int = 120) -> np.ndarray:
    return np.full((h, w, 3), 90, dtype=np.uint8)


def test_engine_face_offline():
    eng = MotionCauseEngine(prefer_nfs=False)
    assert eng.backend == "motioncause"
    step = eng.step_face(_face(), MotionSignals(valence=0.5, arousal=0.4, emotion="happy"))
    assert step.face_bgr is not None
    assert step.face_bgr.shape == (90, 120, 3)
    assert step.H_mean > 0
    assert "caption" in step.meta or step.meta.get("t", 0) >= 0


def test_engine_body_offline():
    eng = MotionCauseEngine(prefer_nfs=False)
    step = eng.step_body(MotionSignals(emotion="happy", behavior="creative", motion=0.2))
    assert step.body_bgr is not None
    assert step.limbs is not None
    assert "l_knee" in step.limbs.angles
    d = step.to_dict()
    assert d["has_body"] is True


def test_rollout_face_continuity():
    frames = rollout_face(
        _face(),
        MotionSignals(valence=0.3, arousal=0.4, motion=0.1),
        steps=3,
        prefer_nfs=False,
    )
    assert len(frames) == 3
    assert all(f.face_bgr is not None for f in frames)


def test_rollout_body_trajectory_jsonable():
    steps = rollout_body(
        MotionSignals(emotion="happy", motion=0.15),
        steps=4,
        prefer_nfs=False,
    )
    payload = [s.limbs.to_dict() for s in steps if s.limbs]
    raw = json.dumps(payload)
    assert "angles" in raw
    assert len(payload) == 4


def test_humanoid_step_advances():
    body = HumanoidBody()
    a = step_humanoid(MotionSignals(motion=0.2), body)
    b = step_humanoid(MotionSignals(motion=0.2), body)
    assert b.t == a.t + 1
    assert b.phase > a.phase


def test_nfs_adapter_optional():
    # Should not raise whether NFS is present or not
    _ = nfs_available()
