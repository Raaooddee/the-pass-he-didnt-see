"""The browser model must agree with the Python model, or the demo shows different answers from the report."""
import json
import pickle
import shutil
import subprocess

import numpy as np
import pytest

from unseen import trust as T
from unseen.model import ROOT, WORK

pytestmark = pytest.mark.skipif(not (ROOT / "site/data.json").exists() or not shutil.which("node"), reason="needs site data and node")


def js(code):
    src = f"""import {{makeEngine}} from "{ROOT}/site/engine.js"; import fs from "fs";
const D=JSON.parse(fs.readFileSync("{ROOT}/site/data.json")),E=makeEngine(D);const split=S=>{{const A=[],O=[];S.pos.slice(1).forEach((p,i)=>(S.mate[i+1]?A:O).push(p));return [S.pos[0],A,O]}};{code}"""
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", src], capture_output=True, text=True, check=True).stdout)


def test_browser_and_python_agree():
    if not (WORK / "pass_model.pkl").exists():
        pytest.skip("model not built here")
    M = pickle.load(open(WORK / "pass_model.pkl", "rb"))
    out = js("console.log(JSON.stringify(D.scenes.map(S=>{const [s,A,O]=split(S);return E.plain(s,A,O,S.quad).map(r=>[r.p,r.ev])})))")
    for S, got in zip(json.load(open(ROOT / "site/data.json"))["scenes"], out):
        xy, mate = np.array(S["pos"]), np.array(S["mate"], bool)
        me, A, O = xy[0], xy[1:][mate[1:]], xy[1:][~mate[1:]]
        p, _, _, ev = (a[0] for a in M.rate(me[None], A[None], T.keeper(np.array(S["quad"]), O)[None]))
        assert np.allclose(np.array(got), np.c_[p, ev], atol=2e-4)


def test_every_scene_shows_the_state_it_is_named_for():
    out = js("""console.log(JSON.stringify(D.scenes.map(S=>{const [s,A,O]=split(S);const w=E.worlds(s,A,O,S.quad,S.sgn,S.noisy);return [S.kind,Math.max(...w.share)>=D.tau]})))""")
    assert all(ok == (k != "unsure") for k, ok in out if k != "film")


def test_browser_refuses_a_collapsed_team_split():
    out = js("""const s=[0,0],A=Array.from({length:14},(_,i)=>[i,5]);const q=[[-60,40],[-60,-40],[60,-40],[60,40]];const w=E.worlds(s,A,[[5,5]],q,1,true);console.log(JSON.stringify([w.unreadable,Math.max(...w.share)]))""")
    assert out == [True, 0]


def test_picture_and_map_are_the_same_way_round():
    for S in json.load(open(ROOT / "site/data.json"))["scenes"]:
        q = np.array(S["quad"])
        assert q[[0, 3], 1].mean() > q[[1, 2], 1].mean(), "camera side is at the bottom"
        assert q[:, 0] @ np.roll(q[:, 1], -1) - q[:, 1] @ np.roll(q[:, 0], -1) > 0, "not mirrored"
