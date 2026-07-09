"""MotionCause CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _synthetic_face(w: int = 240, h: int = 180) -> np.ndarray:
    img = np.full((h, w, 3), 36, dtype=np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (55, 70), 0, 0, 360, (200, 180, 160), -1)
    cv2.circle(img, (w // 2 - 18, h // 2 - 15), 7, (30, 30, 30), -1)
    cv2.circle(img, (w // 2 + 18, h // 2 - 15), 7, (30, 30, 30), -1)
    return img


def cmd_demo(args: argparse.Namespace) -> int:
    from motioncause import MotionCauseEngine, MotionSignals, rollout_body, rollout_face

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    signals = MotionSignals(
        valence=args.valence,
        arousal=args.arousal,
        motion=args.motion,
        emotion=args.emotion,
        behavior=args.behavior,
        intent=args.intent,
    )

    eng = MotionCauseEngine(prefer_nfs=not args.offline)
    print(f"backend={eng.backend}")

    # Face rollout
    base = _synthetic_face()
    faces = rollout_face(base, signals, steps=args.steps, prefer_nfs=not args.offline)
    for i, step in enumerate(faces):
        if step.face_bgr is not None:
            cv2.imwrite(str(out_dir / f"face_{i+1:02d}.jpg"), step.face_bgr)

    # Body rollout + joint JSON
    bodies = rollout_body(signals, steps=args.steps, prefer_nfs=not args.offline)
    traj = []
    for i, step in enumerate(bodies):
        if step.body_bgr is not None:
            cv2.imwrite(str(out_dir / f"body_{i+1:02d}.jpg"), step.body_bgr)
        if step.limbs is not None:
            traj.append(step.limbs.to_dict())

    traj_path = out_dir / "joint_trajectory.json"
    traj_path.write_text(json.dumps({"signals": signals.to_dict(), "frames": traj}, indent=2), encoding="utf-8")
    print(f"Wrote {len(faces)} face frames, {len(bodies)} body frames -> {out_dir}")
    print(f"Joint trajectory -> {traj_path}")
    return 0


def cmd_sota(_: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parents[2]
    path = root / "docs" / "SOTA.md"
    if path.is_file():
        print(path.read_text(encoding="utf-8"))
        return 0
    print("docs/SOTA.md not found", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="motioncause", description="MotionCause Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Render face + body rollout + joint JSON")
    d.add_argument("--out-dir", type=str, default="examples/out")
    d.add_argument("--steps", type=int, default=5)
    d.add_argument("--valence", type=float, default=0.4)
    d.add_argument("--arousal", type=float, default=0.5)
    d.add_argument("--motion", type=float, default=0.12)
    d.add_argument("--emotion", type=str, default="happy")
    d.add_argument("--behavior", type=str, default="creative")
    d.add_argument("--intent", type=str, default="express")
    d.add_argument("--offline", action="store_true", help="Force built-in core (skip NFS)")
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("sota", help="Print SOTA research notes")
    s.set_defaults(func=cmd_sota)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
