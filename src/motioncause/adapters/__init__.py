"""Adapters package."""

from motioncause.adapters.nfs import nfs_available, try_import_nfs_motion

__all__ = ["nfs_available", "try_import_nfs_motion"]
