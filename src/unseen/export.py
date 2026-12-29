"""Write everything the site needs: model weights, sample worlds, scenes and the locked results."""
import json
import pickle

import cv2
import numpy as np

from . import pipeline, sim, trust as T
from .camera import inside
from .model import DFL_DEV, SC_TEST, WORK, OUT, ROOT
from .vision import to_pitch

SITE = ROOT / "site"
r1 = lambda a, k=2: np.round(np.asarray(a, float), k).tolist()


def weights(M):
    f = lambda p: dict(mu=r1(p[0].mean_, 6), sd=r1(p[0].scale_, 6), w=r1(p[-1].coef_[0], 6), b=round(float(p[-1].intercept_[0]), 6))
    return dict(arrive=f(M.arrive), fwd=f(M.fwd), agn=f(M.agn))


def upright(quad):
    """Show the camera side at the bottom of the map, so picture and map agree. The model is symmetric left to right, so its answers do not change."""
    side = np.array([1.0, 1.0 if quad[[0, 3], 1].mean() > quad[[1, 2], 1].mean() else -1.0])
    quad = quad * side
    turn = quad[:, 0] @ np.roll(quad[:, 1], -1) - quad[:, 1] @ np.roll(quad[:, 0], -1)
    return (quad if turn > 0 else quad[::-1]), side  # corners run top left, bottom left, bottom right, top right


def tracked(rng):
    """Moments from development matches, chosen by rule rather than by eye: clear and right, clear and wrong, refused."""
    P = [p for p in pickle.load(open(WORK / "passes_dfl.pkl", "rb")) if p["match"] in DFL_DEV and len(p["xy"]) == 22 and p["mate"].sum() == 11]
    need, out = {"sure": 2, "wrong": 1, "unsure": 3}, []
    tau = json.load(open(OUT / "frozen.json"))["confidence_needed"]
    G = sim.G
    for i in rng.permutation(len(P)):
        q = P[i]
        me, sgn = q["passer"], q["sgn"]
        raw = q["xy"] * sgn
        quad = G["cam"].sample(raw[[me]], rng)[0]
        vis = inside(quad[None], raw[None])[0]
        vis[me] = True
        tm = np.where(q["mate"] & (np.arange(22) != me))[0]
        a, o = tm[vis[tm]], np.where(~q["mate"] & vis)[0]
        if not 4 <= len(a) or len(o) < 4 or q["target"] not in a:
            continue
        ev = T.full(G["M"], q["xy"][me], q["xy"][tm], q["xy"][~q["mate"]])[3][0]
        best = tm[ev.argmax()]
        sh = T.worlds(G["M"], q["xy"][me], q["xy"][a], q["xy"][o], quad * sgn, G["don"], None, rng, n=200, sgn=sgn)
        pick, c = a[sh[:-1].argmax()], sh[:-1].max()
        kind = ("sure" if pick == best else "wrong") if c > tau + 0.1 else "unsure" if c < 0.4 and not vis[best] else None
        if kind is None or need[kind] == 0 or (kind == "sure" and ev.max() < 0.004):
            continue
        need[kind] -= 1
        order = [me, *a, *o]
        quad, side = upright(quad * sgn)
        out.append(dict(kind=kind, sgn=int(sgn), quad=r1(quad), pos=r1(q["xy"][order] * side), mate=[int(q["mate"][k]) for k in order], hidden=r1(q["xy"][~vis] * side), hiddenMate=[int(v) for v in q["mate"][~vis]],
                        played=order.index(q["target"]), arrived=bool(q["ok"]), noisy=False))
        if not sum(need.values()):
            break
    return sorted(out, key=lambda s: ["sure", "unsure", "wrong"].index(s["kind"]))


def filmed(folder, picks):
    """Real frames of an openly licensed fan video. People were found by the open detector; pitch points and teams were set by hand."""
    out = []
    for p in picks:
        H, _ = cv2.findHomography(np.array(p["pitch_points_px"], float), np.array(p["pitch_points_m"], float), 0)
        flip = np.array([p["attack"], -1.0])  # the camera is at y > 0 in the hand-set points
        px = np.array([p["carrier"], *p["own"], *p["opp"]], float)
        y0, y1 = p["crop"]
        name, k = f"fan_{p['seg']}_{p['frame']}.jpg", 1920 / 1280
        h = round((y1 - y0) / k)
        if folder:
            im = cv2.imread(f"{folder}/{p['seg']}_{p['frame']:04d}.jpg")
            cv2.imwrite(str(SITE / "img" / name), cv2.resize(im[y0:y1], (1280, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
        P = np.linalg.inv(np.diag([*flip, 1]) @ H @ np.array([[k, 0, 0], [0, k, y0], [0, 0, 1.0]]))
        q = pipeline.view_quad(H @ np.array([[1, 0, 0], [0, 1, y0], [0, 0, 1.0]]), (y1 - y0, 1920))
        fit = np.hypot(*(to_pitch(H, p["pitch_points_px"]) - p["pitch_points_m"]).T)
        print(name, "pitch fit", fit.max().round(2), "m at worst")
        pos = np.clip(to_pitch(H, px) * flip, [-52.5, -34], [52.5, 34])
        out.append(dict(kind="film", sgn=int(p["attack"]), quad=r1(q * flip), pos=r1(pos), mate=[1] * (1 + len(p["own"])) + [0] * len(p["opp"]), hidden=[], hiddenMate=[], played=None, noisy="positions",
                        img=f"img/{name}", w=1280, h=h, P=(P / P[2, 2]).tolist(), added=p["opp_added_by_hand"], ball=[p["ball"][0] / k, (p["ball"][1] - y0) / k]))
    return out


def main(folder=None):
    rng = np.random.default_rng(4)
    sim.setup()
    G = sim.G
    pk = ROOT / "results/film_picks.json"
    film = filmed(folder, json.load(open(pk)))
    D = G["don"]
    ii = np.random.default_rng(0).choice(len(D.src), 900, replace=False)
    # keep-mistakes format: [dx from ball, dy, error x, error y, wrong team]
    L = [[[*r1(a, 1), *r1(b), int(w)] for a, b, w in zip(rel, np.nan_to_num(err), wrong)] for rel, err, wrong, _, _ in G["mis"].L]
    F = OUT / "final.json"
    data = dict(model=weights(G["M"]), donors=[dict(s=r1(D.src[i], 1), m=r1(D.mates[i][(D.mates[i] != D.src[i]).any(1)], 1), o=r1(D.opps[i], 1)) for i in ii],
                mistakes=L, fake=round(G["mis"].fake, 4), tau=json.load(open(OUT / "frozen.json"))["confidence_needed"], scenes=film + tracked(rng),
                final=json.load(open(F)) if F.exists() else None)
    json.dump(data, open(SITE / "data.json", "w"), separators=(",", ":"))
    print("scenes", [s["kind"] for s in data["scenes"]], "KB", (SITE / "data.json").stat().st_size // 1024)


if __name__ == "__main__":
    import sys

    from unseen import export

    export.main(*sys.argv[1:])
