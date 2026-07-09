<p align="center">
  <img src="assets/logo.svg" alt="MotionCause Engine" width="96" height="96" />
</p>

# MotionCause Engine

**SDK for organic face + humanoid limb motion** from a causal world-model loop: **H** (permission heatmap) ∧ **V** (placement field) ∧ **drift** ∧ optional **infill**.

Standalone library sibling to [NextFrameSeq](../NextFrameSeq) `motion/`. Prefer **thin re-exports** when NFS is installed; otherwise a clean built-in core with the same public API.

Does **not** bind a demo port by default (library-first). Optional HF infill extras available; generative backends typically run via NextFrameSeq.

## Product pitch

MotionCause turns affect / intent instruments into continuous motion — not teleporting keyframes:

```text
MotionSignals (v, a, emotion, behavior, intent)
    → HeatmapDrift (H gates | V places)
    → face warp  and/or  humanoid FK + stick render
    → optional NFS CausalMotionLoop / HF infill
```

Use it as the motion backend for avatars, FaceCause steering rollouts, or robotics-style joint trajectory dumps.

## Install

```powershell
cd MotionCauseEngine
pip install -e ".[dev]"
```

## Quick start

```powershell
# Offline demo: face frames + body frames + joint_trajectory.json
python -m motioncause demo --offline --steps 5 --out-dir examples/out

# Or:
motioncause demo --emotion happy --behavior creative --steps 8
```

## Docs

- [SOTA notes](docs/SOTA.md)

## License

MIT
