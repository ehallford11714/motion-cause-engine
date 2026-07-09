# MotionCause Engine — SOTA notes

Research framing for **P4 MotionCause Engine**: causal dynamics for organic face + humanoid motion.

**Related:** NextFrameSeq [`ORGANIC_CAUSAL_MOTION.md`](../../NextFrameSeq/docs/ORGANIC_CAUSAL_MOTION.md), [`WORLD_MODEL.md`](../../NextFrameSeq/docs/WORLD_MODEL.md), [`HEATMAP_DRIFT_CAUSAL.md`](../../NextFrameSeq/docs/HEATMAP_DRIFT_CAUSAL.md).

---

## 1. World models for motion

Modern video / agent world models (Dreamer-style RSSMs, DIAMOND, V-JEPA, Genie) learn latent dynamics \(s_{t+1}=f(s_t,a_t)\). MotionCause instantiates a **domain-specific** loop:

| Symbol | Role |
|--------|------|
| \(H\) | Permission heatmap — *where* change is allowed |
| \(V\) | Placement / flow field — *how* pixels/joints move |
| Drift | Temporal smoothing so transitions are organic |
| Signals | Affect / intent instruments (slow context) |
| Infill | Optional generative fill inside \(H\) |

This is closer to **structured causal world models** than pure pixel diffusion: instruments → constrained dynamics → observation.

---

## 2. MeshGraphNets & geometric learning

[MeshGraphNets](https://arxiv.org/abs/2010.03409) (Pfaff et al.) learn physics on meshes via message passing. Relevance:

- Humanoid limbs as a **graph** (joints = nodes, bones = edges)
- Face aspects as a coarse mesh / landmark graph
- MVP uses analytic FK + damped integration; later: learned residual on the same graph

Related: Graph Network Simulators, Neural ODEs on SE(3), SMPL-X parameter dynamics.

---

## 3. Motion diffusion

| Lineage | Idea | Fit |
|---------|------|-----|
| MDM / MotionDiffuse | Diffusion over joint sequences | Body prior for `rollout_body` |
| Human Motion Diffusion / EgoEgo | Text-conditioned motion | Map intent labels → trajectories |
| Face diffusion / LivePortrait | Expression / head motion | Face branch + infill |
| ControlNet / IP-Adapter inpaint | Region-gated generation | **Infill** inside \(H\) |

MVP: analytic warp + procedural gait. Later: distill diffusion samples into the causal loop as proposals, still gated by \(H\).

---

## 4. Causal dynamics (identification)

Treat motion as effects of latent thought/affect \(T\) under confounders \(U\) (camera, clothing, contact):

\[
X_{t+1} = g(X_t, T_t, U_t) + \varepsilon
\]

Instruments \(Z\) (text, task cues, lagged KPIs) support IV-style lift of which signal channels actually drive \(H\)/\(V\) (see NFS `causal/iv_lift.py`). MotionCause exposes a clean `MotionSignals` API so FaceCause / NFS can share the same instruments.

---

## 5. Roadmap

| Phase | Deliverable |
|-------|-------------|
| **MVP** | Built-in drift + limbs, NFS adapter, joint JSON demo |
| P4.1 | Path-dep re-export of full `MotionSuite` + infill conditioning |
| P4.2 | MeshGraphNet residual on joint graph |
| P4.3 | Motion-diffusion proposal + H-gate accept/reject |
| P4.4 | Contact / balance constraints for humanoid |

---

## 6. Ethics

Organic face motion + expression transfer enables deepfakes. Prefer provenance, consent, and clear “synthetic motion” labeling when shipping avatar products. Do not market joint trajectories as biometric identity.
