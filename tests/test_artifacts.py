import json

import pytest
import torch

from nexus.artifacts import atomic_save, atomic_write_text, ensure_fresh, write_json_atomic


def test_ensure_fresh(tmp_path):
    target = ensure_fresh(tmp_path, "model.pt")
    assert target == tmp_path / "model.pt" and not target.exists()
    target.write_text("x")
    with pytest.raises(FileExistsError):
        ensure_fresh(tmp_path, "model.pt")


def test_atomic_writers_leave_no_temp_files(tmp_path):
    atomic_save({"weight": torch.ones(2)}, tmp_path / "model.pt")
    write_json_atomic({"ok": True}, tmp_path / "metrics.json")
    atomic_write_text("hello", tmp_path / "notes.txt")
    assert torch.equal(torch.load(tmp_path / "model.pt", weights_only=True)["weight"],
                       torch.ones(2))
    assert json.loads((tmp_path / "metrics.json").read_text()) == {"ok": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metrics.json", "model.pt", "notes.txt"]
    with pytest.raises(ValueError):
        write_json_atomic({"bad": float("nan")}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
