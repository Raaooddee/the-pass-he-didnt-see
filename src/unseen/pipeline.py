"""The whole path on real pictures: video frame -> map -> best pass, compared with the same model fed the labels."""
import sys

import numpy as np
import pandas as pd

from . import trust as T
from .errors import load
from .model import WORK
from .vision import to_pitch


def view_quad(H, size):
    """Pitch area on screen, camera side y > 0. The top edge is lowered until it is below the horizon."""
    h, w = size
    lo = to_pitch(H, [[0, h], [w, h]])
    s = np.sign((H @ [w / 2, h, 1])[2])
    for v in np.linspace(0, 0.9 * h, 40):
        c = np.array([H @ [0, v, 1], H @ [w, v, 1]])
        p = c[:, :2] / c[:, 2:]
        if (np.sign(c[:, 2]) == s).all() and (np.abs(p[:, 1]) < 60).all() and (np.abs(p[:, 0]) < 120).all():
            return np.array([p[0], lo[0], lo[1], p[1]])
    return None


def sides(f, attack):
    """Colour group -> own team is the carrier's. Odd shirts deep in a half are taken as that end's goalkeeper; others are officials."""
    b = f["ball"]
    if b is None:
        return None
    men = np.where(f["team"] >= 0)[0]
    d = np.hypot(*(f["xy"][men] - b).T)
    if not len(d) or d.min() > 3:
        return None
    me = men[d.argmin()]
    side = np.where(f["team"] < 0, -1, (f["team"] == f["team"][me]).astype(int))
    x = f["xy"][:, 0] * attack
    side = np.where((side < 0) & (x > 36), 0, np.where((side < 0) & (x < -36), 1, side))
    return me, side


def one(j, G, rng, n=100, click=False):
    """click=True: a person taps the ball, so only the map, players and teams are automatic."""
    m = j["m"]
    row = dict(clip=m["clip"], match=m["game"], frame=m["frame"], stage="map", same=False, conf=0.0, on_map=j["ok"])
    if not j["ok"]:
        return row
    me = j["ids"].index(m["passer"])
    attack = -1 if j["team"][me] else 1  # the team labelled "left" attacks to the right; a viewer knows this, the model is told
    flip = np.array([attack, -1.0])  # labels put the camera at y > 0
    f = dict(j["fused"], ball=j["ball"]) if click else j["fused"]
    q = view_quad(f["H"], f["size"])
    if q is None:
        return row
    q = q * flip
    G_xy, V = j["truth"] * flip, f["xy"] * flip
    mate, opp = (j["team"] == j["team"][me]) & (np.arange(len(G_xy)) != me), j["team"] != j["team"][me]
    if not mate.any():
        return dict(row, stage="skip")
    lab = T.plain(G["M"], G_xy[me], G_xy[mate], G_xy[opp], q)
    best = np.where(mate)[0][lab.argmax()]
    s = sides(f, attack)
    if s is None:
        return dict(row, stage="ball")
    c, side = s
    if j["who"][c] != me:
        return dict(row, stage="carrier")
    tm, op = np.where((side == 1) & (np.arange(len(V)) != c))[0], np.where(side == 0)[0]
    if not len(tm):
        return dict(row, stage="teams")
    e = T.plain(G["M"], V[c], V[tm], V[op], q)
    pick = tm[e.argmax()]
    share = T.worlds(G["M"], V[c], V[tm], V[op], q, G["don"], G["mis"], rng, n=n, sgn=attack)
    b = tm[share[:-1].argmax()]
    lv = dict(zip(np.where(mate)[0], lab))
    w = j["who"][b]
    return dict(row, stage="answer", plain_same=bool(j["who"][pick] == best), same=bool(w == best), conf=float(share[:-1].max()), off=float(share[-1]),
                loss=float(lab.max() - lv[w]) if w in lv else np.nan, invented=bool(w not in lv), pick=int(b), best=int(best),
                played=j["ids"].index(m["receiver"]) if m["receiver"] in j["ids"] else -1)


def run(split, n=100, click=False):
    from . import sim

    sim.setup()
    if split == "valid":  # never judge a clip with an error library that contains it
        J = load(split)
        rows = []
        for g in sorted({j["m"]["game"] for j in J}):
            sim.G["mis"] = T.Mistakes([j for j in J if j["m"]["game"] != g])
            rows += [one(j, sim.G, np.random.default_rng(i), n, click) for i, j in enumerate(J) if j["m"]["game"] == g]
    else:
        rows = [one(j, sim.G, np.random.default_rng(i), n, click) for i, j in enumerate(load(split))]
    return pd.DataFrame([r for r in rows if r["stage"] != "skip"])


if __name__ == "__main__":
    for click in (False, True):
        R = run(sys.argv[1], click=click)
        R.to_pickle(WORK / f"pipeline_{sys.argv[1]}_{'click' if click else 'auto'}.pkl")
        print("one tap on the ball" if click else "automatic", R.stage.value_counts().to_dict(), "right", int(R.same.sum()), "of", len(R))
        print(R[R.stage == "answer"].select_dtypes(["number", "bool"]).mean().round(3).to_dict())
