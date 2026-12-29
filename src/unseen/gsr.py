"""Fetch only the SoccerNet-GSR frames we need, using HTTP range requests into the public zip."""
import json
import pickle
import struct
import sys
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK, RAW = ROOT / "data/work", ROOT / "data/raw/gsr"
URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"
BURST = np.arange(-24, 1, 6)  # 5 frames ending at the pass: nothing after the pass is ever read


def member(split, rec, tries=4):
    name, off, csize, _, ctype = rec
    end = off + csize + 30 + len(name) + 200
    for k in range(tries):
        try:
            req = urllib.request.Request(URL.format(split), headers={"Range": f"bytes={off}-{end}"})
            b = urllib.request.urlopen(req, timeout=60).read()
            break
        except OSError:
            if k == tries - 1:
                raise
    n, m = struct.unpack("<HH", b[26:30])
    d = b[30 + n + m : 30 + n + m + csize]
    return zlib.decompress(d, -15) if ctype == 8 else d


def compact(js):
    """Label file -> per-frame people and ball positions in metres (pitch centre = 0,0)."""
    fr = {im["image_id"]: int(im["file_name"][:-4]) for im in js["images"]}
    out = {}
    for a in js["annotations"]:
        at = a.get("attributes") or {}
        role = at.get("role")
        if role is None or not a.get("bbox_pitch"):
            continue
        p, b = a["bbox_pitch"], a["bbox_image"]
        out.setdefault(fr[a["image_id"]], []).append(
            (a["track_id"], role, at.get("team"), p["x_bottom_middle"], p["y_bottom_middle"], b["x"], b["y"], b["w"], b["h"])
        )
    return {"info": js["info"], "frames": out}


def releases(frames, touch=1.5):
    """(frame, passer id, receiver id) each time the ball leaves one player and next reaches another."""
    held = []
    for f in sorted(frames):
        ball = [r for r in frames[f] if r[1] == "ball"]
        men = [r for r in frames[f] if r[1] in ("player", "goalkeeper")]
        if not ball or len(men) < 6:
            continue
        d = [np.hypot(m[3] - ball[0][3], m[4] - ball[0][4]) for m in men]
        i = int(np.argmin(d))
        if d[i] < touch:
            held.append((f, men[i][0], men[i][2]))
    out = []
    for a, b in zip(held, held[1:]):
        if a[1] != b[1] and b[0] - a[0] >= 5 and a[0] > 25:
            out.append((a[0], a[1], b[1], a[2] == b[2]))
    return out


def fetch(split, per_clip=2):
    idx = pickle.load(open(WORK / f"gsr_{split}_index.pkl", "rb"))
    by = {r[0]: r for r in idx}
    labs = [r for r in idx if r[0].endswith("Labels-GameState.json") and "MACOSX" not in r[0]]
    (RAW / split).mkdir(parents=True, exist_ok=True)

    def one(r):
        clip = r[0].split("/")[-2]
        p = RAW / split / f"{clip}.pkl"
        if not p.exists():
            pickle.dump(compact(json.loads(member(split, r))), open(p, "wb"))
        return clip, r[0].rsplit("/", 1)[0], pickle.load(open(p, "rb"))

    with ThreadPoolExecutor(8) as ex:
        clips = sorted(ex.map(one, labs), key=lambda c: c[0])
    rng, moments, jobs = np.random.default_rng(7), [], []
    for clip, folder, lab in clips:
        rel = releases(lab["frames"])
        for k in sorted(rng.choice(len(rel), min(per_clip, len(rel)), replace=False)) if rel else []:
            f, a, b, same = rel[k]
            moments.append(dict(clip=clip, game=lab["info"].get("game_id"), frame=int(f), passer=a, receiver=b, same_team=bool(same)))
            jobs += [(f"{folder}/img1/{g:06d}.jpg", RAW / split / f"{clip}_{g:06d}.jpg") for g in f + BURST]

    def grab(j):
        if not j[1].exists():
            j[1].write_bytes(member(split, by[j[0]]))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(grab, jobs))
    json.dump(moments, open(WORK / f"gsr_{split}_moments.json", "w"))
    print(split, len(clips), "clips", len(moments), "moments", len(jobs), "frames", "games", len({m["game"] for m in moments}))


if __name__ == "__main__":
    fetch(sys.argv[1])
