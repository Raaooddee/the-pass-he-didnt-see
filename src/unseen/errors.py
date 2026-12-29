"""Score the vision step against labels in metres, and keep its mistakes picture by picture."""
import json
import pickle
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from .vision import RAW, WORK, ROOT, fuse, kits


def judge(m, seen, split, centres, reach=5.0):
    """One moment. Errors are kept per labelled player so a whole picture's mistakes stay together."""
    lab = pickle.load(open(RAW / split / f"{m['clip']}.pkl", "rb"))["frames"][m["frame"]]
    men = [r for r in lab if r[1] in ("player", "goalkeeper")]
    other = np.array([r[3:5] for r in lab if r[1] in ("referee", "other")]).reshape(-1, 2)
    ball = [r[3:5] for r in lab if r[1] == "ball"][0]
    G = np.array([r[3:5] for r in men])
    out = dict(m=m, truth=G, team=np.array([r[2] == "right" for r in men]), gk=np.array([r[1] == "goalkeeper" for r in men]),
               ids=[r[0] for r in men], ball=np.array(ball), ok=False)
    f = fuse(seen, centres)
    if f is None:
        return out
    D = np.hypot(*(G[:, None] - f["xy"][None]).transpose(2, 0, 1))
    i, j = linear_sum_assignment(np.minimum(D, 50))
    hit = D[i, j] < reach
    i, j = i[hit], j[hit]
    err, lab_t = np.full((len(G), 2), np.nan), np.full(len(G), -1)
    err[i], lab_t[i] = f["xy"][j] - G[i], f["team"][j]
    who = np.full(len(f["xy"]), -1)
    who[j] = i
    # colour group 0 or 1 -> side: choose the naming that fits the labels best
    out_f = ~out["gk"][i] & (lab_t[i] >= 0)
    flip = (lab_t[i][out_f] == out["team"][i][out_f]).mean() < 0.5 if out_f.any() else False
    side = np.where(f["team"] < 0, -1, f["team"] ^ flip)
    spare = who < 0
    ref = np.hypot(*(f["xy"][spare][:, None] - other[None]).transpose(2, 0, 1)).min(1) < 3 if spare.any() and len(other) else np.zeros(spare.sum(), bool)
    out.update(ok=True, fused=f, err=err, side=side, who=who, team_ok=np.where(lab_t >= 0, (lab_t ^ flip) == out["team"], False), found=~np.isnan(err[:, 0]),
               extra=int(spare.sum()), extra_ref=int(ref.sum()), ball_err=np.nan if f["ball"] is None else float(np.hypot(*(f["ball"] - ball))))
    return out


def summary(J):
    ok = [j for j in J if j["ok"]]
    e = [np.hypot(*j["err"][j["found"]].T) for j in ok]
    allp = np.concatenate(e)
    b = np.array([j["ball_err"] for j in ok])
    return dict(moments=len(J), mapped=len(ok), clips=len({j["m"]["clip"] for j in J}), matches=len({j["m"]["game"] for j in J}), players=int(sum(len(j["truth"]) for j in ok)),
                error_median_m=float(np.median(allp)), error_p90_m=float(np.quantile(allp, 0.9)),
                shared_part=float(np.median([np.hypot(*np.median(j["err"][j["found"]], 0)) for j in ok if j["found"].any()])),
                found=float(np.concatenate([j["found"] for j in ok]).mean()),
                team_right=float(np.concatenate([j["team_ok"][j["found"] & ~j["gk"]] for j in ok]).mean()),
                extra_per_picture=float(np.mean([j["extra"] for j in ok])), extra_that_are_officials=float(np.mean([j["extra_ref"] for j in ok])),
                ball_found_within_2m=float(np.mean(np.nan_to_num(b, nan=99) < 2)))


def load(split):
    S = pickle.load(open(WORK / f"seen_{split}.pkl", "rb"))
    shirts = {}
    for m, seen in S:
        shirts.setdefault(m["game"], []).extend(x["shirt"][x["men"][:, 5] == 0] for x in seen)
    K = {g: kits(np.concatenate(v)) for g, v in shirts.items()}
    return [judge(m, s, split, K[m["game"]]) for m, s in S]


if __name__ == "__main__":
    J = load(sys.argv[1])
    s = summary(J)
    print(json.dumps(s, indent=1))
    if sys.argv[1] == "valid":
        json.dump(s, open(ROOT / "results/dev_vision.json", "w"), indent=1)
