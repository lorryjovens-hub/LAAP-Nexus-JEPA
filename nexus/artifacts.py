"""Atomic artifact helpers shared by the research trainers."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


def atomic_save(data: Any, path: str | Path) -> None:
    """Write a torch payload through a sibling temp file and atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, target)


def atomic_write_text(text: str, path: str | Path) -> None:
    """Write UTF-8 text through a sibling temp file and atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def write_json_atomic(value: Any, path: str | Path) -> None:
    """Serialize ``value`` as strict JSON (no NaN/Infinity) and write it atomically."""
    atomic_write_text(json.dumps(value, indent=2, allow_nan=False), path)


def ensure_fresh(out: str | Path, filename: str) -> Path:
    """Create ``out`` and refuse to overwrite an existing ``filename`` artifact."""
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.exists():
        raise FileExistsError(
            f"output already exists: {target}; choose a fresh directory or resume"
        )
    return target
