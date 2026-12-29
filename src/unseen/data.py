"""Turn the two open tracking sets into one table of passes, each frozen at the moment of release.

Every pass is stored in the passer's attacking direction (goal at x = +52.5), pitch centre at 0,0.
"""
import json
import pickle
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK, RAW = ROOT / "data/work", ROOT / "data/raw"
SC = """1874553 1886347 1899585 1925299 1927964 1953632 1959846 1986691 1996435 1996436
        2006229 2006363 2007448 2007721 2010085 2011166 2013725 2015213 2016236 2017461""".split()
DFL = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]


def skillcorner(m):
    """Passes with the provider's intended target (named for failed passes too), plus possession spells."""
    d = dict(np.load(WORK / f"sc_{m}.npz"))  # load once: npz files unzip on every access
    info = json.load(open(RAW / f"skillcorner/{m}_match.json"))
    team = {p["id"]: p["team_id"] for p in info["players"]}
    gk = {p["id"] for p in info["players"] if p["player_role"]["acronym"] == "GK"}
    ids, at = d["ids"], {f: i for i, f in enumerate(d["frame"])}
    tm, isgk = np.array([team[i] for i in ids]), np.array([i in gk for i in ids])
    scale = np.array([105 / info["pitch_length"], 68 / info["pitch_width"]], np.float32)
    ev = pd.read_csv(RAW / f"skillcorner/{m}_dynamic_events.csv", low_memory=False)
    ev = ev[ev.event_type == "player_possession"].sort_values(["period", "frame_start"])
    out, spells = [], []
    for r in ev.itertuples():
        sgn = 1 if r.attacking_side == "left_to_right" else -1
        spells.append(dict(match=m, period=r.period, f0=r.frame_start, f1=r.frame_end, team=r.team_id, x0=r.x_start * scale[0],
                           y0=r.y_start * scale[1], x1=r.x_end * scale[0], y1=r.y_end * scale[1], end=r.end_type, goal=str(r.lead_to_goal) == "True"))
        if r.end_type != "pass" or pd.isna(r.player_targeted_id) or r.frame_end not in at:
            continue
        k = at[r.frame_end]
        on = ~np.isnan(d["xy"][k, :, 0])
        who = ids[on]
        if r.player_id not in who or r.player_targeted_id not in who or on.sum() < 20:
            continue
        xy = d["xy"][k][on] * scale * sgn
        out.append(dict(match=m, src="sc", t=int(r.frame_end), period=int(r.period), xy=xy, mate=tm[on] == r.team_id, gk=isgk[on],
                        passer=int(np.where(who == r.player_id)[0][0]), target=int(np.where(who == r.player_targeted_id)[0][0]),
                        ok=r.pass_outcome == "successful", offside=r.pass_outcome == "offside", det=d["det"][k][on], sgn=sgn,
                        ball=d["ball"][k, :2] * scale * sgn, corners=d["corners"][k].reshape(4, 2) * scale, high=str(r.high_pass) == "True",
                        setpiece=str(r.start_type) in ("throw_in_reception", "free_kick_reception", "corner_reception", "goal_kick_reception")))
    return out, spells


def dfl(m):
    """Open-play passes from full-pitch optical tracking. Failed passes have no named target, so it is inferred from the ball path."""
    d = dict(np.load(WORK / f"dfl_{m}.npz"))
    info = ET.parse(RAW / f"dfl/{m}_info.xml").getroot()
    gk = {p.get("PersonId") for p in info.iter("Player") if p.get("PlayingPosition") == "TW"}
    out, tried = [], 0
    root = ET.parse(RAW / f"dfl/{m}_events.xml").getroot()
    left = {}
    for k in root.iter("KickOff"):
        if k.get("GameSection"):
            left.setdefault(k.get("GameSection"), k.get("TeamLeft"))
    halves = {h: d[h + "_t0"].item() for h in ("firstHalf", "secondHalf")}
    plays = [(e, e.find("Play")) for e in root.iter("Event")]
    plays = [(e, p) for e, p in plays if p is not None and p.get("FromOpenPlay") == "true" and (p.find("Pass") is not None or p.find("Cross") is not None)]
    shift = {h: clock_shift(d, h, halves, plays) for h in halves}
    for e, p in plays:
        tried += 1
        t = datetime.fromisoformat(e.get("EventTime")).timestamp()
        h = "secondHalf" if t >= halves["secondHalf"] - 1 else "firstHalf"
        XY, B, ids, tm = d[h + "_xy"], d[h + "_ball"], d[h + "_ids"], d[h + "_team"]
        k0 = int(round((t - halves[h]) * 25)) + shift[h]
        if p.get("Player") not in ids or not 30 < k0 < len(B) - 60:
            continue
        a = int(np.where(ids == p.get("Player"))[0][0])
        k = release(XY[:, a], B, k0)
        if k is None:
            continue
        on = ~np.isnan(XY[k, :, 0])
        sgn = 1 if left[h] == p.get("Team") else -1
        idx = np.where(on)[0]
        xy, mate = XY[k][on] * sgn, tm[on] == p.get("Team")
        ok = p.get("Evaluation") == "successfullyCompleted"
        pas = int(np.where(idx == a)[0][0])
        if ok and p.get("Recipient") in ids:
            j = int(np.where(ids == p.get("Recipient"))[0][0])
            tgt = int(np.where(idx == j)[0][0]) if j in idx else None
        elif not ok:
            tgt = aim(xy, mate, pas, B[k : k + 50, :2] * sgn)
        else:
            tgt = None
        if tgt is None or tgt == pas or not mate[tgt]:
            continue
        out.append(dict(match=m, src="dfl", t=k, period=1 + (h == "secondHalf"), xy=xy, mate=mate, gk=np.array([ids[i] in gk for i in idx]),
                        passer=pas, target=tgt, ok=ok, offside=False, sgn=sgn, ball=B[k, :2] * sgn, reach=float(np.nanmin(np.hypot(*(XY[k : k + 125, idx[tgt]] - B[k : k + 125, :2]).T))), high=p.get("Height") == "high"))
    return out, tried


def clock_shift(d, h, halves, plays, span=75):
    """Frames to add to event times: the lag at which the ball most often leaves the named passer."""
    XY, B, ids, hit = d[h + "_xy"], d[h + "_ball"], d[h + "_ids"], []
    for e, p in plays:
        t = datetime.fromisoformat(e.get("EventTime")).timestamp()
        k = int(round((t - halves[h]) * 25))
        if (t >= halves["secondHalf"] - 1) != (h == "secondHalf") or p.get("Player") not in ids or not span < k < len(B) - span:
            continue
        a = np.where(ids == p.get("Player"))[0][0]
        near = np.hypot(*(XY[k - span : k + span, a] - B[k - span : k + span, :2]).T) < 2
        hit.append(near[:-1] & ~near[1:])
    return int(np.convolve(np.mean(hit, 0), np.ones(9), "same").argmax()) - span


def release(man, B, k0, near=2.0):
    """Last frame the ball is within reach of the passer before it leaves; event clocks drift by up to a second."""
    lo, hi = k0 - 25, k0 + 26
    d = np.hypot(*(man[lo:hi] - B[lo:hi, :2]).T)
    if np.isnan(d).any():
        return None
    close = np.where(d < near)[0]
    if not len(close):
        return None
    ends = [i for i in close if i + 1 < len(d) and d[i + 1] >= near]
    if not ends:
        return None
    return lo + min(ends, key=lambda i: abs(i - 25))


def aim(xy, mate, pas, path):
    """Label only, never a model input: the team-mate a failed pass was travelling towards."""
    path = path[~np.isnan(path[:, 0])]
    if len(path) < 10:
        return None
    v = path[min(15, len(path) - 1)] - path[0]
    if np.hypot(*v) < 2:
        return None
    w = xy - xy[pas]
    dist = np.hypot(*w.T)
    ang = np.degrees(np.arccos(np.clip((w @ v) / (dist * np.hypot(*v) + 1e-9), -1, 1)))
    c = np.where(mate & (dist > 1) & (ang < 25))[0]
    if not len(c):
        return None
    run = np.hypot(*(path - path[0]).T).max()
    return int(c[np.argmin(ang[c] / 10 + np.abs(dist[c] - run) / 15)])


def build():
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(5) as ex:
        s, d = list(ex.map(skillcorner, SC)), list(ex.map(dfl, DFL))
    pickle.dump([p for a, _ in s for p in a], open(WORK / "passes_sc.pkl", "wb"))
    pd.DataFrame([x for _, b in s for x in b]).to_pickle(WORK / "spells_sc.pkl")
    pickle.dump([p for a, _ in d for p in a], open(WORK / "passes_dfl.pkl", "wb"))
    for m, (a, n) in zip(DFL, d):
        print(m, "open-play passes", n, "kept", len(a), "completed", round(np.mean([p["ok"] for p in a]), 3))
    print("skillcorner", sum(len(a) for a, _ in s), "completed", round(np.mean([p["ok"] for a, _ in s for p in a]), 3))


if __name__ == "__main__":
    build()
