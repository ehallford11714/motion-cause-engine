"""Optional NextFrameSeq motion adapters (path-dep, never required)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _ensure_nfs_on_path() -> None:
    """Add sibling NextFrameSeq/src if present (dev convenience)."""
    here = Path(__file__).resolve()
    # MotionCauseEngine/src/motioncause/adapters → research/
    research = here.parents[4]
    nfs_src = research / "NextFrameSeq" / "src"
    if nfs_src.is_dir() and str(nfs_src) not in sys.path:
        sys.path.insert(0, str(nfs_src))


def try_import_nfs_motion() -> dict[str, Any] | None:
    """Return dict of NFS motion symbols, or None if unavailable."""
    _ensure_nfs_on_path()
    try:
        from nextframeseq.demo.face_aspects import aspects_from_signals
        from nextframeseq.motion.suite import CausalMotionLoop
        from nextframeseq.motion.types import CausalMotionSignals

        return {
            "CausalMotionLoop": CausalMotionLoop,
            "CausalMotionSignals": CausalMotionSignals,
            "aspects_from_signals": aspects_from_signals,
        }
    except Exception:
        return None


def nfs_available() -> bool:
    return try_import_nfs_motion() is not None
