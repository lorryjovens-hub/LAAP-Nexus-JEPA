import pytest

from nexus.cpc import Conflict, Journal
from nexus.cpc_bench import evaluate


def obs(j, event="o1", body="desktop", n=1, rev=0):
    return j.append(event, "observation", body, {"source_seq": n, "latent": [1., 2.]},
                    expected_revision=rev)


def proposal(j, event="p1", body="desktop", observation_revision=1, rev=1):
    return j.append(event, "proposal", body, {
        "observation_revision": observation_revision, "action": [.5], "model_id": "fixture-v1"
    }, expected_revision=rev)


def receipt(j, event, status, rev, body="desktop"):
    return j.append(event, "receipt", body, {
        "proposal_id": "p1", "status": status, "evidence_ref": "simulated-evidence"
    }, expected_revision=rev)


def test_restart_duplicate_and_conflict(tmp_path):
    path = tmp_path / "state.db"
    j = Journal(path, "agent")
    assert obs(j) == 1
    assert proposal(j) == 2
    reopened = Journal(path, "agent")
    assert reopened.state().proposals["p1"]["status"] == "proposed"
    assert obs(reopened) == 1
    with pytest.raises(Conflict):
        obs(reopened, n=2)
    with pytest.raises(Conflict):
        obs(reopened, event="o2", n=2, rev=0)
    assert reopened.state().revision == 2


def test_receipt_unknown_blocks_until_reconciled(tmp_path):
    j = Journal(tmp_path / "state.db", "agent")
    obs(j)
    proposal(j)
    receipt(j, "r1", "unknown", 2)
    obs(j, event="o2", n=2, rev=3)
    with pytest.raises(Conflict):
        proposal(j, event="p2", observation_revision=4, rev=4)
    receipt(j, "r2", "confirmed", 4)
    assert proposal(j, event="p2", observation_revision=4, rev=5) == 6
    with pytest.raises(Conflict):
        receipt(j, "r3", "failed", 6)
    assert receipt(j, "r2", "confirmed", 4) == 5


def test_body_and_agent_isolation(tmp_path):
    path = tmp_path / "state.db"
    j = Journal(path, "agent")
    obs(j)
    proposal(j)
    obs(j, event="o2", body="phone", rev=2)
    with pytest.raises(Conflict):
        receipt(j, "r1", "confirmed", 3, body="phone")
    with pytest.raises(Conflict):
        proposal(j, event="p2", body="phone", observation_revision=1, rev=3)
    assert proposal(j, event="p2", body="phone", observation_revision=3, rev=3) == 4
    assert Journal(path, "other").state().revision == 0


def test_invalid_and_out_of_order_observation(tmp_path):
    j = Journal(tmp_path / "state.db", "agent")
    obs(j)
    with pytest.raises(Conflict):
        obs(j, event="o2", n=1, rev=1)
    with pytest.raises(ValueError):
        j.append("bad", "observation", "desktop", {
            "source_seq": 2, "latent": [float("nan"), 1.]
        }, expected_revision=1)
    with pytest.raises(Conflict):
        j.append("bad2", "observation", "desktop", {
            "source_seq": 2, "latent": [1.]
        }, expected_revision=1)
    assert j.state().revision == 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_paired_intervention(seed):
    rows = {(r["varied_actions"], r["conditioned"]): r for r in evaluate(seed)}
    varied = rows[True, True]
    assert varied["paired_mse"] < 1e-20
    assert varied["effect_mae"] < 1e-10
    assert varied["action_coefficient"] == pytest.approx(.4)
    assert rows[True, False]["effect_mae"] == pytest.approx(.6)
    assert rows[False, True]["effect_mae"] > .1


def test_integrated_demo(tmp_path):
    from nexus.cpc_demo import run
    path = tmp_path / "demo.db"
    result = run(path, steps=4)
    assert result["revision"] == 26
    assert result["confirmed"] == 8
    assert result["prediction_mse"] < 1e-20
    assert set(result["bodies"]) == {"desktop-sim", "robot-sim"}
    with pytest.raises(ValueError):
        run(path, steps=4)
