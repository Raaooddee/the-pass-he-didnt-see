"""Run the trust experiment over a set of full-pitch matches and return one row per pass."""
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import trust as T
from .camera import inside, library
from .errors import load
from .model import DFL_DEV, SC_TEST, WORK

G = {}


def setup(model="pass_model.pkl", noise=True, mistakes_from="valid"):
    """`mis` is what the confidence step knows (development clips); `real` is what actually goes wrong."""
    sc = pickle.load(open(WORK / "passes_sc.pkl", "rb"))
    train = [p for p in sc if p["match"] not in SC_TEST]
    G.update(M=pickle.load(open(WORK / model, "rb")), cam=library(sorted({p["match"] for p in train})).calibrate(train), don=T.Donors(train), mis=T.Mistakes(load("valid")) if noise else None)
    G["real"] = G["mis"] if mistakes_from == "valid" or not noise else T.Mistakes(load(mistakes_from))


def one(q, rng, hide=True, noise=True, n=60):
    M, sgn, me, mate = G["M"], q["sgn"], q["passer"], q["mate"]
    src = q["xy"][me]
    tm = np.where(mate & (np.arange(len(mate)) != me))[0]
    ev = T.full(M, src, q["xy"][tm], q["xy"][~mate])[3][0]
    best, val, s = tm[ev.argmax()], dict(zip(tm, ev)), np.sort(ev)
    row = dict(match=q["match"], period=q["period"], t=q["t"], x=src[0], ev_best=ev.max(), full_margin=s[-1] - s[-2], played_is_full_best=bool(q["target"] == best))
    # what TV shows, in raw pitch metres with the camera at y < 0
    raw = q["xy"] * sgn
    quad = G["cam"].sample(raw[[me]], rng)[0] if hide else np.array([[-90, 60], [-60, -40], [60, -40], [90, 60.0]])
    vis = inside(quad[None], raw[None])[0]
    if noise:
        obs, side, who = G["real"].corrupt(raw, mate, vis, me, quad, rng)
    else:
        o = np.where(vis & (np.arange(len(vis)) != me))[0]
        obs, side, who = np.r_[raw[[me]], raw[o]], np.r_[True, mate[o]], np.r_[me, o]
    obs, quad = obs * sgn, quad * sgn
    A, W, O = obs[1:][side[1:]], who[1:][side[1:]], obs[~side]
    row.update(seen_mates=len(A), seen_opps=len(O), best_on_screen=bool(vis[best]))
    if not len(A):
        return dict(row, plain_same=False, plain_loss=np.nan, plain_margin=0.0, conf=0.0, same=False, loss=np.nan, off=1.0, open_same=False, near_same=False)
    e = T.plain(M, obs[0], A, O, quad)
    i = e.argmax()
    share = T.worlds(M, obs[0], A, O, quad, G["don"], G["mis"] if noise else None, rng, n=n, sgn=sgn)
    j = share[:-1].argmax()
    gap = np.hypot(*(A[:, None] - O[None]).transpose(2, 0, 1)).min(1) if len(O) else np.full(len(A), 15.0)
    d = np.hypot(*(A - obs[0]).T)
    lose = lambda k: ev.max() - val[W[k]] if W[k] in val else np.nan  # NaN: the pick was an opponent or nobody
    return dict(row, plain_same=bool(W[i] == best), plain_loss=lose(i), plain_margin=float(np.sort(e)[-1] - np.sort(e)[-2]) if len(e) > 1 else 0.0,
                conf=float(share[:-1].max()), same=bool(W[j] == best), loss=lose(j), off=float(share[-1]),
                open_same=bool(W[gap.argmax()] == best), near_same=bool(W[np.where(gap > 3, d, d + 200).argmin()] == best))


def chunk(a):
    qs, seed, kw = a
    rng = np.random.default_rng(seed)
    return [one(q, rng, **kw) for q in qs]


def run(matches, seed=1, jobs=6, model="pass_model.pkl", mistakes_from="valid", **kw):
    P = [p for p in pickle.load(open(WORK / "passes_dfl.pkl", "rb")) if p["match"] in matches]
    setup(model, kw.get("noise", True), mistakes_from)
    from multiprocessing import get_context

    parts = [(P[i::24], [seed, i], kw) for i in range(24)]
    with ProcessPoolExecutor(jobs, mp_context=get_context("fork")) as ex:
        rows = [r for c in ex.map(chunk, parts) for r in c]
    return pd.DataFrame(rows).sort_values(["match", "t"]).reset_index(drop=True)


if __name__ == "__main__":
    R = run(DFL_DEV)
    R.to_pickle(WORK / "dev_trust.pkl")
    print(R.select_dtypes(["number", "bool"]).mean().round(4))
