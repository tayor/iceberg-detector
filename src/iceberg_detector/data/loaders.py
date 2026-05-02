"""Compatibility data loader helpers for iceberg detector data module."""

from __future__ import annotations

try:
    from torch.utils.data import DataLoader as _TorchDataLoader
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - optional dependency
    _TorchDataLoader = None
    Dataset = None


if _TorchDataLoader is not None:
    class DataLoader(_TorchDataLoader):
        """Public DataLoader alias for project-level imports."""

else:  # pragma: no cover - exercised when torch is unavailable

    class DataLoader:
        """Fallback DataLoader when optional torch dependency is missing."""

        def __init__(self, *args, **kwargs) -> None:
            raise ImportError("torch is required to use DataLoader")


__all__ = ["DataLoader", "Dataset"]
