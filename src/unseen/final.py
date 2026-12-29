"""The locked test. `python -m unseen.final freeze` fixes the threshold on development matches;
`python -m unseen.final run` opens the test data once. Later runs only check that the numbers reproduce."""
import json
import pickle
import sys

import numpy as np
import pandas as pd

from . import pipeline, sim
from .errors import load, summary
from .model import DFL_DEV, DFL_TEST, LADDER, SC_TEST, WORK, ece, logloss, table, what_happened, OUT
from .trust import full

N, SEED = 200, 2027


def boot(R, f, by, B=2000, seed=0):
    """95% range from resampling whole blocks (5-minute spells inside each match, or whole clips)."""
    rng, g = np.random.default_rng(seed), [x for _, x in R.groupby(by)]
    S = []
    for _ in range(B):
        S.append(f(pd.concat([g[i] for i in rng.integers(0, len(g), len(g))], ignore_index=True)))
    return [round(float(v), 4) for v in np.nanquantile(S, [0.025, 0.975])]


def fast(R, cols, by, B=4000, seed=0):
    """Same idea for a ratio of sums: cols = (numerator, denominator)."""
    g = R.groupby(by)[list(cols)].sum().values
    w = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), B)
    s = w @ g
    return [round(float(v), 4) for v in np.nanquantile(s[:, 0] / s[:, 1], [0.025, 0.975])]


def share(R, col, by, where=None):
    q = R.assign(_n=(R[col] & (where if where is not None else True)).astype(float), _d=(where if where is not None else pd.Series(True, R.index)).astype(float))
    return dict(value=round(float(q._n.sum() / max(q._d.sum(), 1)), 4), range95=fast(q, ("_n", "_d"), by), n=int(q._d.sum()))


def freeze():
    R = sim.run(DFL_DEV, seed=SEED, n=N)
    R.to_pickle(WORK / "dev_trust.pkl")
    tau = float(np.quantile(R.conf, 0.8))
    m = float(np.quantile(R.plain_margin, 0.8))
    out = dict(confidence_needed=tau, margin_rival=m, dev_always=float(R.plain_same.mean()), dev_answered=float(R.same[R.conf >= tau].mean()),
               dev_coverage=float((R.conf >= tau).mean()), dev_rival=float(R.plain_same[R.plain_margin >= m].mean()))
    json.dump(out, open(OUT / "frozen.json", "w"), indent=1)
    print(out)


def passes_report(P, M, tr):
    F, y, m = table(P)
    out = dict(passes=len(y), matches=len(set(m)), completed=float(y.mean()), models={})
    for k, f in LADDER.items():
        p = f().fit(tr[0], tr[1]).predict_proba(F)[:, 1]
        out["models"][k] = dict(logloss=round(float(logloss(y, p).mean()), 4), calibration_gap=round(float(ece(y, p)), 4))
    p = M.p(F)
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    out["bins"] = [dict(predicted=round(float(p[q == b].mean()), 4), happened=round(float(y[q == b].mean()), 4), n=int((q == b).sum())) for b in range(q.max() + 1)]
    return out


def rules(P, M):
    """How often each way of choosing picks the pass that was really played. Descriptive only: agreement is not quality."""
    hit = dict(best_value=[], likeliest_to_arrive=[], nearest_open=[], most_open=[], random=[])
    for q in P:
        me = q["passer"]
        tm = np.where(q["mate"] & (np.arange(len(q["mate"])) != me))[0]
        p, _, _, ev = (a[0] for a in full(M, q["xy"][me], q["xy"][tm], q["xy"][~q["mate"]]))
        d = np.hypot(*(q["xy"][tm] - q["xy"][me]).T)
        gap = np.hypot(*(q["xy"][tm][:, None] - q["xy"][~q["mate"]][None]).transpose(2, 0, 1)).min(1)
        for k, i in dict(best_value=ev.argmax(), likeliest_to_arrive=p.argmax(), nearest_open=np.where(gap > 3, d, d + 200).argmin(), most_open=gap.argmax()).items():
            hit[k].append(tm[i] == q["target"])
        hit["random"].append(1 / len(tm))
    return {k: round(float(np.mean(v)), 4) for k, v in hit.items()}


def value_check(P, M):
    sp = pd.read_pickle(WORK / "spells_sc.pkl")
    y = what_happened(P, sp, pickle.load(open(WORK / "xg.pkl", "rb")))
    ev = []
    for q in P:
        e = M.rate(q["xy"][q["passer"]][None], q["xy"][q["target"]][None, None], q["xy"][~q["mate"]][None])
        ev.append(e[0][0, 0] * e[1][0, 0] + (1 - e[0][0, 0]) * e[2][0, 0])
    ev, m = np.array(ev), np.array([q["match"] for q in P])
    q = pd.qcut(ev, 5, labels=False)
    return [dict(predicted=round(float(ev[q == b].mean()), 5), happened=round(float(y[q == b].mean()), 5), n=int((q == b).sum()),
                 se=round(float(pd.Series(y[q == b]).groupby(m[q == b]).mean().std() / len(set(m)) ** 0.5), 5)) for b in range(5)]


def trust_report(matches, frozen, mistakes_from="valid"):
    out, block = {}, lambda R: [R.match, R.period, (R.t // 7500)]
    for name, kw in dict(camera_only=dict(noise=False), mistakes_only=dict(hide=False), tv=dict()).items():
        R = sim.run(matches, seed=SEED, n=N, mistakes_from=mistakes_from, **kw)
        R.to_pickle(WORK / f"final_{name}.pkl")
        out[name] = share(R, "plain_same", block(R))
    a, b = R.conf >= frozen["confidence_needed"], R.plain_margin >= frozen["margin_rival"]
    z = R.assign(good=R.same & a, a=a, all=1.0, g=R.plain_same)
    gain = lambda x: x.good.sum() / max(x.a.sum(), 1) - x.g.mean()
    near = (R.plain_loss <= 0.002).astype(bool)
    out.update(best_on_screen=share(R, "best_on_screen", block(R)), always_averaged_pick=share(R, "same", block(R)), answered=share(R, "same", block(R), a), coverage=share(R.assign(a=a), "a", block(R)),
               gain=dict(value=round(float(gain(z)), 4), range95=boot(z, gain, block(z), 1000)), rival=share(R, "plain_same", block(R), b), rival_coverage=round(float(b.mean()), 4),
               refused_would_be_right=share(R, "same", block(R), ~a), per_match={m: dict(always=round(float(g.plain_same.mean()), 4), answered=round(float(g.same[g.conf >= frozen["confidence_needed"]].mean()), 4), coverage=round(float((g.conf >= frozen["confidence_needed"]).mean()), 4), n=len(g)) for m, g in R.groupby("match")},
               close_enough=share(R.assign(near=near), "near", block(R)), pick_was_not_a_teammate=round(float(R.plain_loss.isna().mean()), 4),
               seen=dict(mates=round(float(R.seen_mates.mean()), 2), opponents=round(float(R.seen_opps.mean()), 2)),
               confidence_bins=[dict(said=round(float(g.conf.mean()), 4), was=round(float(g.same.mean()), 4), n=len(g)) for _, g in R.groupby(pd.cut(R.conf, np.linspace(0, 1, 11), include_lowest=True), observed=True)],
               curve=[dict(coverage=c, answered=round(float(R.sort_values("conf", ascending=False).same.head(int(c * len(R))).mean()), 4),
                           rival=round(float(R.sort_values("plain_margin", ascending=False).plain_same.head(int(c * len(R))).mean()), 4)) for c in np.round(np.arange(0.05, 1.01, 0.05), 2)])
    return out


def pipe_report(split, frozen):
    out = {}
    for click in (False, True):
        R = pipeline.run(split, n=N, click=click)
        R.to_pickle(WORK / f"pipeline_{split}_{'click' if click else 'auto'}.pkl")
        R["plain_same"] = R.plain_same.fillna(False).astype(bool) if "plain_same" in R else False
        c = R.conf >= frozen["confidence_needed"]
        out["one_tap" if click else "automatic"] = dict(stages=R.stage.value_counts().to_dict(), right=share(R, "plain_same", R["clip"]), right_when_answered=share(R, "same", R["clip"], c), coverage=round(float(c.mean()), 4))
    return out


def main():
    dst = OUT / "final.json"
    again = dst.exists()
    frozen = json.load(open(OUT / "frozen.json"))
    M = pickle.load(open(WORK / "pass_model.pkl", "rb"))
    sc, d = (pickle.load(open(WORK / f"passes_{k}.pkl", "rb")) for k in ("sc", "dfl"))
    tr = table([p for p in sc if p["match"] not in SC_TEST])
    te, dt = [p for p in sc if p["match"] in SC_TEST], [p for p in d if p["match"] in DFL_TEST]
    res = dict(trust=trust_report(DFL_TEST, frozen, "test"), pass_model=dict(same_source=passes_report(te, M, tr), other_league=passes_report(dt, M, tr)),
               value=value_check(te, M), played_agreement=dict(same_source=rules(te, M), other_league=rules(dt, M)), vision=summary(load("test")), pipeline=pipe_report("test", frozen))
    res = json.loads(json.dumps(res, default=float))
    if again:
        old = json.load(open(dst))
        same = compare(old, res)
        print("reproduces the committed result" if same else "DIFFERS from the committed result")
        json.dump(res, open(WORK / "rerun.json", "w"), indent=1)
        sys.exit(0 if same else 1)
    json.dump(res, open(dst, "w"), indent=1)
    print(json.dumps(res, indent=1))


def compare(a, b, tol=0.01):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y, tol) for x, y in zip(a, b))
    return a == b or isinstance(a, (int, float)) and (abs(a - b) <= tol * max(1, abs(a)) or a != a and b != b)


if __name__ == "__main__":
    {"freeze": freeze, "run": main}[sys.argv[1]]()
