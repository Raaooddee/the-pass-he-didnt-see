"""EXPLORATORY checks written after the locked result. None of them changes the main number."""
import json
import pickle
import sys

import numpy as np
import pandas as pd

from . import sim
from .model import DFL_TEST, LADDER, OUT, SC_TEST, WORK, PassModel, table
from .trust import full

TAU = json.load(open(OUT / "frozen.json"))["confidence_needed"]


def line(R):
    a = R.conf >= TAU
    return dict(always=round(float(R.plain_same.mean()), 4), answered=round(float(R.same[a].mean()), 4), coverage=round(float(a.mean()), 4))


def seeds():
    return [line(sim.run(DFL_TEST, seed=s, n=100, jobs=3, mistakes_from="test")) for s in (1, 2, 3)]


def zoom():
    out = {}
    from .camera import Camera

    keep = Camera.calibrate
    for z in (1.0, 1.1, 1.35):
        Camera.calibrate = lambda self, p, z=z: (setattr(self, "zoom", z), self)[1]
        out[str(z)] = line(sim.run(DFL_TEST, seed=5, n=100, jobs=3, mistakes_from="test"))
    Camera.calibrate = keep
    return out


def other_model():
    """Would a different, equally fair model name the same best pass, with everyone visible?"""
    M = pickle.load(open(WORK / "pass_model.pkl", "rb"))
    sc = [p for p in pickle.load(open(WORK / "passes_sc.pkl", "rb")) if p["match"] not in SC_TEST]
    F, y, _ = table(sc)
    B = PassModel(LADDER["boosted trees"]().fit(F, y), M.fwd, M.agn)
    P = [p for p in pickle.load(open(WORK / "passes_dfl.pkl", "rb")) if p["match"] in DFL_TEST]
    same, both = [], []
    for q in P:
        me = q["passer"]
        tm = np.where(q["mate"] & (np.arange(len(q["mate"])) != me))[0]
        a, b = (full(m, q["xy"][me], q["xy"][tm], q["xy"][~q["mate"]])[3][0].argmax() for m in (M, B))
        same.append(a == b)
        o = M.rate(q["xy"][me][None], q["xy"][tm][None], q["xy"][~q["mate"]][None])
        both.append((o[0][0, a], np.hypot(*(q["xy"][tm[a]] - q["xy"][me]))))
    b = np.array(both)
    return dict(two_models_agree=round(float(np.mean(same)), 4), best_pass_median_chance=round(float(np.median(b[:, 0])), 3), best_pass_median_metres=round(float(np.median(b[:, 1])), 1))


def who_gets_answers():
    R = pd.read_pickle(WORK / "final_tv.pkl")
    a = R.conf >= TAU
    third = pd.cut(R.x, [-60, -17.5, 17.5, 60], labels=["own", "middle", "attacking"])
    return dict(answered_when_best_on_screen=round(float(a[R.best_on_screen].mean()), 4), answered_when_best_off_screen=round(float(a[~R.best_on_screen].mean()), 4),
                always_when_best_on_screen=round(float(R.plain_same[R.best_on_screen].mean()), 4),
                by_third={k: dict(n=int(len(g)), always=round(float(g.plain_same.mean()), 3), coverage=round(float((g.conf >= TAU).mean()), 3), answered=round(float(g.same[g.conf >= TAU].mean()), 3)) for k, g in R.groupby(third, observed=True)},
                clear_favourites=dict(share=round(float((R.full_margin > 0.002).mean()), 3), always=round(float(R.plain_same[R.full_margin > 0.002].mean()), 4)),
                confidence_plus_naive_pick=round(float(R.plain_same[a].mean()), 4),
                match_level_range95_t=[round(float(v), 3) for v in tint(R.groupby("match").plain_same.mean())], answered_match_range95_t=[round(float(v), 3) for v in tint(R[a].groupby("match").same.mean())])


def tint(x):
    from scipy.stats import t

    h = t.ppf(0.975, len(x) - 1) * x.std() / len(x) ** 0.5
    return x.mean() - h, x.mean() + h


if __name__ == "__main__":
    from unseen import explore

    r = getattr(explore, sys.argv[1])()
    print(sys.argv[1], json.dumps(r, indent=1))
    json.dump(r, open(WORK / f"explore_{sys.argv[1]}.json", "w"))
