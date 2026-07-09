"""Example: render a few frames + dump joint trajectory JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from motioncause import MotionSignals, rollout_body, rollout_face


def main() -> None:
    out = ROOT / "examples" / "out"
    out.mkdir(parents=True, exist_ok=True)

    sig = MotionSignals(
        valence=0.45,
        arousal=0.55,
        motion=0.14,
        emotion="happy",
        behavior="creative",
        intent="express",
    )

    h, w = 180, 240
    face = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.ellipse(face, (w // 2, h // 2), (55, 70), 0, 0, 360, (205, 185, 165), -1)

    for i, step in enumerate(rollout_face(face, sig, steps=4, prefer_nfs=False)):
        cv2.imwrite(str(out / f"ex_face_{i+1}.jpg"), step.face_bgr)

    traj = []
    for i, step in enumerate(rollout_body(sig, steps=6, prefer_nfs=False)):
        cv2.imwrite(str(out / f"ex_body_{i+1}.jpg"), step.body_bgr)
        if step.limbs:
            traj.append(step.limbs.to_dict())

    (out / "ex_joints.json").write_text(
        json.dumps({"signals": sig.to_dict(), "frames": traj}, indent=2),
        encoding="utf-8",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
