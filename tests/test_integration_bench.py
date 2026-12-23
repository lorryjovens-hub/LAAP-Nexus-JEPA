import json

import pytest
import torch

from nexus.integration_bench import (
    MODELS,
    GRUModel,
    NexusModel,
    advance,
    closed_loop,
    fixture,
    media_from_positions,
    run,
    to_nexus_batch,
    train_model,
)


def test_fixture_shapes_and_determinism():
    a = fixture(0, 8, 7)
    b = fixture(0, 8, 7)
    for key in a:
        assert torch.equal(a[key], b[key])
    assert a["states"].shape == (8, 7, 2)
    assert a["obs"].shape == (8, 7, 1)
    assert a["actions"].shape == (8, 7, 1)
    assert (a["actions"][:, -1] == 0).all()
    assert (a["dt"][:, -1] == 0).all()
    assert torch.equal(a["obs"][..., 0], a["states"][..., 0])
    assert a["times"].shape == (8, 7)


def test_advance_action_effect_and_single_world():
    state = torch.zeros(3, 2)
    family = torch.zeros(3, dtype=torch.long)
    damping = torch.ones(3)
    gain = torch.ones(3)
    coupling = torch.zeros(3)
    plus = advance(state, torch.ones(3), torch.ones(3), family, damping, gain, coupling)
    minus = advance(state, -torch.ones(3), torch.ones(3), family, damping, gain, coupling)
    assert torch.allclose(plus[:, 1] - minus[:, 1], torch.full((3,), 2.))
    zero = advance(state, torch.ones(3), torch.zeros(3), family, damping, gain, coupling)
    assert torch.allclose(zero, state)


def test_media_and_nexus_batch():
    data = fixture(1, 4, 6)
    batch = to_nexus_batch(data)
    assert batch["image"].shape == (4, 6, 3, 16, 16)
    assert batch["audio"].shape == (4, 6, 320)
    assert batch["words"].shape == (4, 6)
    assert batch["actions8"].shape == (4, 6,8)
    assert batch["words"].max() < 4096 and batch["words"].min() >= 0
    image, audio, words = media_from_positions(data["obs"][..., 0])
    assert image.shape == data["obs"].shape[:2] + (3, 16, 16)
    assert audio.shape == data["obs"].shape[:2] + (320,)
    assert words.shape == data["obs"].shape[:2]


def test_models_are_causal():
    data = fixture(2, 3, 7)
    later = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
    later["obs"] = later["obs"].clone()
    later["obs"][:, 4:] += 5.0
    for name in MODELS:
        model = train_model(name, 0, to_nexus_batch(data) if name == "nexus"
                            else data, steps=1, width=16, batch_size=2)
        with torch.no_grad():
            base = model.predict(data["obs"], data["actions"], data["dt"])[:, :4]
            changed = model.predict(later["obs"], data["actions"], data["dt"])[:, :4]
        assert torch.allclose(base, changed, atol=1e-6), name


@pytest.mark.parametrize("name", MODELS)
def test_model_predict_shapes(name):
    data = fixture(3, 2, 5)
    model = train_model(name, 0, to_nexus_batch(data) if name == "nexus"
                        else data, steps=1, width=16, batch_size=2)
    with torch.no_grad():
        pred = model.predict(data["obs"], data["actions"], data["dt"])
    assert pred.shape == (2, 5, 2)


def test_named_controllers_reduce_error():
    data = fixture(4, 8, 7)
    zero = closed_loop(None, data, policy="zero", horizon=4)
    oracle = closed_loop(None, data, policy="oracle", horizon=4)
    assert zero["mean_abs_x"] >= oracle["mean_abs_x"] - 1e-6


def test_run_smoke(tmp_path):
    result = run(tmp_path, seeds=(0,), steps=2, width=16, train_n=8, eval_n=6,
                 length=5, batch_size=4, horizon=2, control_n=4)
    assert result["synthetic"] is True
    assert set(result["summary"]["models"]) == set(MODELS)
    assert len(result["rows"]) == len(MODELS)
    assert (tmp_path / "results.json").exists()
    stored = json.loads((tmp_path / "results.json").read_text())
    assert stored["config"]["seeds"] == [0]
    assert set(stored["summary"]["controllers"]) == {"zero", "proportional", "oracle"}
    with pytest.raises(FileExistsError):
        run(tmp_path, seeds=(0,), steps=2, width=16, train_n=8, eval_n=6,
            length=5, batch_size=4, horizon=2, control_n=4)


def test_matched_gru_capacity():
    gru = sum(p.numel() for p in GRUModel(224).parameters())
    nexus = sum(p.numel() for p in NexusModel(32).parameters())
    assert abs(gru - nexus) < .05 * nexus
