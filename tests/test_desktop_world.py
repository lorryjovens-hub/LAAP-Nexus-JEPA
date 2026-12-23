import torch

from nexus.desktop_train import run
from nexus.desktop_world import Action, Desktop, fixture, paired, step


def test_save_and_discard():
    s=step(step(Desktop(),Action.OPEN),Action.EDIT)
    assert s.dirty
    prompt=step(s,Action.CLOSE)
    assert prompt.prompt and prompt.dirty
    saved=step(prompt,Action.SAVE)
    discarded=step(prompt,Action.DISCARD)
    assert saved.saved and not saved.opened
    assert not discarded.saved and not discarded.opened
    assert prompt.dirty

def test_focus_and_noop():
    s=step(step(Desktop(),Action.OPEN),Action.BLUR)
    assert step(s,Action.EDIT)==s
    assert step(s,Action.WAIT)==s
    assert len(paired(s))==8

def test_reproducible_fixture():
    a=fixture(1,2,5);b=fixture(1,2,5)
    for x,y in zip(a,b): torch.testing.assert_close(x,y)
    assert a[0].shape==(2,5,3,32,32)

def test_train(tmp_path):
    r=run(tmp_path,steps=2)
    assert r["simulated"] and r["zero_effect_mae"]>0
    assert (tmp_path/"model.pt").exists()
