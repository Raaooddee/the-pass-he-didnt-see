"""Pass model: chance a pass arrives, and what it does to the team's scoring chances.

Uses positions only, because one paused picture gives positions only.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
WORK, OUT = ROOT / "data/work", ROOT / "results"
SC_TEST = ["1886347", "1953632", "1996436", "2007448", "2011166", "2016236"]
DFL_DEV, DFL_TEST = ["J03WN1", "J03WOH", "J03WQQ"], ["J03WMX", "J03WOY", "J03WPY", "J03WR9"]
NAMES = ["dist", "dist2", "lane_angle", "lane_gap", "recv_gap", "log_recv_gap", "press", "forward", "back", "to_x", "to_wide"]


def features(src, to, opp):
    """src (B,2), to (B,R,2), opp (B,O,2) with NaN for absent people -> (B,R,11)."""
    src, to, opp = np.asarray(src, float)[:, None], np.asarray(to, float), np.asarray(opp, float)
    opp = np.concatenate([opp, np.full((len(opp), 1, 2), np.nan)], 1)  # nobody in view is a valid picture
    v = to - src
    d = np.sqrt((v**2).sum(-1)) + 1e-6
    u = v / d[..., None]
    w = opp - src  # (B,O,2)
    along = u @ np.swapaxes(w, 1, 2)  # (B,R,O)
    perp = np.abs(u[..., :1] * w[:, None, :, 1] - u[..., 1:] * w[:, None, :, 0])
    between = (along > 0) & (along < d[..., None])
    ang = np.where(between, np.degrees(np.arctan2(perp, np.maximum(along, 1e-6))), 45.0)
    seg = np.where(between, perp, 10.0)
    gap = np.sqrt(((to[:, :, None] - opp[:, None]) ** 2).sum(-1))
    low = lambda a, cap: np.minimum(np.where(np.isnan(a), cap, a).min(-1), cap)
    recv = low(gap, 15.0)
    press = low(np.sqrt((w**2).sum(-1)), 10.0)
    F = [d, d**2 / 30, low(ang, 45.0), low(seg, 10.0), recv, np.log(recv + 0.5), np.broadcast_to(press[:, None], d.shape),
         v[..., 0], np.maximum(-v[..., 0], 0), to[..., 0], np.abs(to[..., 1])]
    return np.stack(F, -1)


def offside(src_x, to_x, opp_x, slack=0.5):
    """Beyond the ball, in the opposing half and beyond the second-last visible opponent. (B,), (B,R), (B,O) -> (B,R)."""
    o = np.c_[np.full((len(opp_x), 2), -99.0), np.where(np.isnan(opp_x), -99.0, opp_x)]
    line = np.maximum(np.maximum(np.sort(o, -1)[:, -2], np.asarray(src_x)), 0.0)
    return to_x > line[:, None] + slack


def place(x, y):
    """Location terms for the threat surface; symmetric left and right."""
    x, y = np.asarray(x, float), np.abs(np.asarray(y, float))
    d = np.hypot(52.5 - x, y)
    return np.stack([d / 10, np.exp(-d / 12), y / 10, np.maximum(x, 0) / 10], -1)


class PassModel:
    def __init__(self, arrive, fwd, agn):
        self.arrive, self.fwd, self.agn = arrive, fwd, agn

    def p(self, F):
        s = F.shape
        return self.arrive.predict_proba(np.nan_to_num(F.reshape(-1, s[-1]), nan=0.0))[:, 1].reshape(s[:-1])

    def threat(self, x, y):
        """Expected goals for minus against in the next 15 seconds, for the team holding the ball at x, y."""
        G = place(x, y)
        s = G.shape
        f = lambda m: m.predict_proba(G.reshape(-1, s[-1]))[:, 1].reshape(s[:-1])
        return f(self.fwd) - f(self.agn)

    def rate(self, src, to, opp):
        """Chance, value if it arrives, value if lost, and expected change against keeping the ball where it is."""
        p = self.p(features(src, to, opp))
        off = offside(np.asarray(src)[:, 0], to[..., 0], np.asarray(opp)[..., 0])
        p = np.where(off, 0.0, p)
        good = self.threat(np.nan_to_num(to[..., 0]), np.nan_to_num(to[..., 1]))
        bad = -self.threat(-np.nan_to_num(to[..., 0]), np.nan_to_num(to[..., 1]))
        ev = p * good + (1 - p) * bad - self.threat(np.asarray(src)[:, 0], np.asarray(src)[:, 1])[:, None]
        return p, good, bad, np.where(np.isnan(to[..., 0]), -np.inf, ev)


def logit(cols=None):
    from sklearn.compose import ColumnTransformer

    pre = [ColumnTransformer([("k", "passthrough", cols)])] if cols else []
    return make_pipeline(*pre, StandardScaler(), LogisticRegression(alpha=1.0, max_iter=2000))


LADDER = {
    "average rate": lambda: logit([0]).set_params(logisticregression__alpha=1e9),
    "distance only": lambda: logit([0]),
    "geometry logistic": lambda: logit(),
    "boosted trees": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0),
}


def table(P):
    F = np.stack([features(p["xy"][p["passer"]][None], p["xy"][p["target"]][None, None], p["xy"][~p["mate"]][None])[0, 0] for p in P])
    return F, np.array([p["ok"] for p in P]), np.array([p["match"] for p in P])


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def shot_view(x, y):
    """Distance to goal and the angle the goal fills."""
    return np.stack([np.hypot(52.5 - x, y), np.degrees(np.arctan2(7.32 * np.maximum(52.5 - x, 0.1), (52.5 - x) ** 2 + y**2 - 3.66**2) % np.pi)], -1)


def what_happened(P, sp, xg, horizon=150):
    """Expected goals for minus against in the 15 s after each pass: the outcome the value model claims to predict."""
    out, X = np.zeros(len(P)), shot_view
    S = {k: g for k, g in sp[sp.end == "shot"].dropna(subset=["x1", "y1"]).groupby(["match", "period"])}
    tm = {(r.match, r.f1): r.team for r in sp.itertuples()}
    for i, p in enumerate(P):
        s = S.get((p["match"], p["period"]))
        if s is None:
            continue
        q = xg.predict_proba(X(s.x1.values, s.y1.values))[:, 1]
        w = (s.f1.values > p["t"]) & (s.f1.values <= p["t"] + horizon)
        mine = s.team.values == tm[(p["match"], p["t"])]
        out[i] = (q[w & mine].max() if (w & mine).any() else 0) - (q[w & ~mine].max() if (w & ~mine).any() else 0)
    return out


def fit_threat(sp, horizon=150):
    """15 s windows at 10 fps. Shots count by their scoring chance, so a tap-in weighs more than a long shot."""
    sh = sp[sp.end == "shot"].dropna(subset=["x1", "y1"])
    X = shot_view
    xg = make_pipeline(StandardScaler(), LogisticRegression()).fit(X(sh.x1.values, sh.y1.values), sh.goal.values)
    rows, sp = [], sp.dropna(subset=["x1", "y1"])
    for _, g in sp.groupby(["match", "period"]):
        s = g[g.end == "shot"]
        st, stm, sx = s.f1.values, s.team.values, xg.predict_proba(X(s.x1.values, s.y1.values))[:, 1] if len(s) else np.array([])
        for t, tm, x, y in zip(g.f1.values, g.team.values, g.x1.values, g.y1.values):
            w = (st >= t) & (st <= t + horizon)
            a, b = sx[w & (stm == tm)], sx[w & (stm != tm)]
            rows.append((x, y, a.max() if len(a) else 0.0, b.max() if len(b) else 0.0))
    R = np.array(rows)
    G, out = place(R[:, 0], R[:, 1]), []
    for k in (2, 3):  # fractional target -> weighted yes/no rows
        m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=2000))
        m.fit(np.r_[G, G], np.r_[np.ones(len(G)), np.zeros(len(G))], logisticregression__sample_weight=np.r_[R[:, k], 1 - R[:, k]])
        out.append(m)
    return out + [xg], dict(shots=len(sh), goals=int(sh.goal.sum()), spells=len(R))


def cv(F, y, m):
    """Leave-two-matches-out predictions."""
    ms = np.unique(m)
    out = {k: np.zeros(len(y)) for k in LADDER}
    for i in range(0, len(ms), 2):
        te = np.isin(m, ms[i : i + 2])
        for k, f in LADDER.items():
            out[k][te] = f().fit(F[~te], y[~te]).predict_proba(F[te])[:, 1]
    return out


def ece(y, p, bins=10):
    q = np.clip(np.searchsorted(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]), p), 0, bins - 1)
    return sum(abs(y[q == b].mean() - p[q == b].mean()) * (q == b).mean() for b in range(bins) if (q == b).any())


def main():
    P = pickle.load(open(WORK / "passes_sc.pkl", "rb"))
    tr = [p for p in P if p["match"] not in SC_TEST]
    F, y, m = table(tr)
    pr = cv(F, y, m)
    base = logloss(y, pr["geometry logistic"])
    res = {}
    for k, p in pr.items():
        d = pd.Series(logloss(y, p) - base).groupby(m).mean()
        res[k] = dict(logloss=float(logloss(y, p).mean()), ece=float(ece(y, p)), minus_geometry=float(d.mean()), se=float(d.std() / len(d) ** 0.5))
        print(k, {a: round(b, 4) for a, b in res[k].items()})
    win = res["boosted trees"]["minus_geometry"] + 1.96 * res["boosted trees"]["se"] < 0
    keep = "boosted trees" if win else "geometry logistic"
    sp = pd.read_pickle(WORK / "spells_sc.pkl")
    (fw, ag, xg), info = fit_threat(sp[~sp.match.isin(SC_TEST)])
    M = PassModel(LADDER[keep]().fit(F, y), fw, ag)
    pickle.dump(M, open(WORK / "pass_model.pkl", "wb"))
    pickle.dump(PassModel(LADDER["geometry logistic"]().fit(F, y), fw, ag), open(WORK / "pass_model_simple.pkl", "wb"))
    pickle.dump(xg, open(WORK / "xg.pkl", "wb"))
    OUT.mkdir(exist_ok=True)
    json.dump(dict(ladder=res, kept=keep, passes=len(y), matches=len(set(m)), threat=info), open(OUT / "dev_pass_model.json", "w"), indent=1)
    print("kept:", keep, info)
    print("threat by x, centre:", {x: round(float(M.threat(x, 0)), 4) for x in (-45, -20, 0, 20, 35, 45)}, "wide:", round(float(M.threat(45, 28)), 4))


if __name__ == "__main__":
    from unseen import model  # so the saved model is filed under its real module name

    model.main()
