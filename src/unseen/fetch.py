"""Download everything open that the project needs. Big tracking files are streamed and shrunk, never stored whole.
`python -m unseen.fetch` gets all of it; finished pieces are skipped."""
import hashlib
import io
import json
import pickle
import re
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from . import gsr
from .data import DFL, SC
from .gsr import ROOT, URL, WORK

RAW = ROOT / "data/raw"
SKC = "https://{}.githubusercontent.com/{}SkillCorner/opendata/master/data/matches/{}/{}_{}"
FIG = "https://ndownloader.figshare.com/files/{}"
DFL_FILES = {"J03WMX": (51643475, 51643493, 51643514), "J03WN1": (51643472, 51643496, 51643517), "J03WOH": (51643478, 51643499, 51643520),
             "J03WOY": (51643481, 51643502, 51643523), "J03WPY": (51643487, 51643505, 51643526), "J03WQQ": (51643484, 51643508, 51643529), "J03WR9": (51643490, 51643511, 51643532)}
PNL = "https://github.com/mguti97/PnLCalib"
# name: (address, sha256). Weights are pickles, so an unexpected file must never be loaded.
MODELS = {
    "SV_kp": (PNL + "/releases/download/v1.0.0/SV_kp", "7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113"),
    "SV_lines": (PNL + "/releases/download/v1.0.0/SV_lines", "d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455"),
    "ball2.pt": ("https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection/resolve/main/box2boxcam-ball-v1.0.pt", "e09bb50954997082f96cdf139f737f6e656cb4d55b99c655b35fe57449e4df2c"),
    "player.pt": ("https://huggingface.co/izzicooki/yolo11-soccer-player-detection/resolve/main/best.pt", "97908c9ed674034d9b5156ad95dd0d39dbc62e49955c15bdb45fc6ab3268b90a"),
    "yolo11m.pt": ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt", "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"),
}


def get(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)


def model(name):
    url, want = MODELS[name]
    path = ROOT / "models" / name
    get(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{path} is not the file this project was built with")


def skillcorner(m, out=WORK):
    if (out / f"sc_{m}.npz").exists():
        return
    for s in ("match.json", "dynamic_events.csv"):
        get(SKC.format("raw", "", m, m, s), RAW / f"skillcorner/{m}_{s}")
    ids = [p["id"] for p in json.load(open(RAW / f"skillcorner/{m}_match.json"))["players"]]
    ix, num = {p: i for i, p in enumerate(ids)}, lambda v: np.nan if v is None else v
    F, period, B, C, X, D = [], [], [], [], [], []
    for line in urllib.request.urlopen(SKC.format("media", "media/", m, m, "tracking_extrapolated.jsonl"), timeout=120):
        r = json.loads(line)
        if not r["player_data"]:
            continue
        x, d, b = np.full((len(ids), 2), np.nan, np.float32), np.zeros(len(ids), bool), r["ball_data"]
        for q in r["player_data"]:
            x[ix[q["player_id"]]], d[ix[q["player_id"]]] = (q["x"], q["y"]), q["is_detected"]
        F.append(r["frame"]), period.append(r["period"] or 0), X.append(x), D.append(d)
        B.append([num(b["x"]), num(b["y"]), num(b["z"]), 1 if b["is_detected"] else 0])
        C.append([num(v) for v in r["image_corners_projection"].values()])
    np.savez_compressed(out / f"sc_{m}.npz", frame=np.array(F), period=np.array(period), ball=np.array(B, np.float32), corners=np.array(C, np.float32), xy=np.array(X), det=np.array(D), ids=np.array(ids))
    print("skillcorner", m, len(F), "frames", flush=True)


def dfl(m, out=WORK):
    if (out / f"dfl_{m}.npz").exists():
        return
    info, events, tracking = DFL_FILES[m]
    get(FIG.format(info), RAW / f"dfl/{m}_info.xml"), get(FIG.format(events), RAW / f"dfl/{m}_events.xml")
    head, row = re.compile(rb'<FrameSet GameSection="(\w+)".*?TeamId="([^"]+)" PersonId="([^"]+)"'), re.compile(rb'<Frame N="(\d+)" T="([^"]+)" X="([-\d.]+)" Y="([-\d.]+)"')
    height, status = re.compile(rb' Z="([-\d.]+)"'), re.compile(rb'BallStatus="(\d)"')
    sets, t0 = [], {}
    for line in urllib.request.urlopen(FIG.format(tracking), timeout=300):
        if a := row.search(line):
            n, sec = int(a[1]), sets[-1][0]
            t0.setdefault(sec, (n, datetime.fromisoformat(a[2].decode()).timestamp()))
            z, s = height.search(line), status.search(line)
            sets[-1][3].append((n, float(a[3]), float(a[4]), float(z[1]) if z else 0, int(s[1]) if s else 0))
        elif g := head.search(line):
            sets.append((g[1].decode(), g[2].decode(), g[3].decode(), []))
    res = {}
    for sec in ("firstHalf", "secondHalf"):
        S = [s for s in sets if s[0] == sec]
        lo, hi = min(s[3][0][0] for s in S), max(s[3][-1][0] for s in S)
        men, ball = [s for s in S if s[1].startswith("DFL-CLU")], np.array(next(s for s in S if s[1].upper() == "BALL")[3])
        X, b = np.full((hi - lo + 1, len(men), 2), np.nan, np.float32), np.full((hi - lo + 1, 4), np.nan, np.float32)
        for i, s in enumerate(men):
            a = np.array(s[3])
            X[a[:, 0].astype(int) - lo, i] = a[:, 1:3]
        b[ball[:, 0].astype(int) - lo] = ball[:, 1:5]
        res |= {sec + "_xy": X, sec + "_ball": b, sec + "_ids": np.array([s[2] for s in men]), sec + "_team": np.array([s[1] for s in men]), sec + "_t0": t0[sec][1] + (lo - t0[sec][0]) / 25}
    np.savez_compressed(out / f"dfl_{m}.npz", **res)
    print("dfl", m, flush=True)


class Remote(io.RawIOBase):
    """A web file that can be read in pieces, so a 10 GB zip can be indexed without downloading it."""

    def __init__(s, url):
        s.url, s.p = url, 0
        s.n = int(s.ask(0, 0).headers["Content-Range"].split("/")[1])

    def ask(s, a, b):
        return urllib.request.urlopen(urllib.request.Request(s.url, headers={"Range": f"bytes={a}-{b}"}), timeout=120)

    def seekable(s):
        return True

    readable = seekable

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = [0, s.p, s.n][w] + o
        return s.p

    def readinto(s, b):
        if s.p >= s.n:
            return 0
        d = s.ask(s.p, min(s.n, s.p + len(b)) - 1).read()
        b[: len(d)] = d
        s.p += len(d)
        return len(d)


def index(split):
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL.format(split)), 1 << 20))
    return [(i.filename, i.header_offset, i.compress_size, i.file_size, i.compress_type) for i in z.infolist()]


def frames(split):
    if (WORK / f"gsr_{split}_moments.json").exists():
        return
    pickle.dump(index(split), open(WORK / f"gsr_{split}_index.pkl", "wb"))
    gsr.fetch(split)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    third = ROOT / "third_party/PnLCalib"
    if not third.exists():
        subprocess.run(["git", "clone", "-q", PNL, str(third)], check=True)
        subprocess.run(["git", "-C", str(third), "checkout", "-q", "42088864170f75ea02e76d20e9a9a1db59edb3e3"], check=True)
    with ThreadPoolExecutor(4) as ex:
        jobs = [ex.submit(f, a) for f, A in ((model, MODELS), (skillcorner, SC), (dfl, DFL)) for a in A]
        for j in jobs:
            j.result()
    for split in ("valid", "test"):
        frames(split)


if __name__ == "__main__":
    main()
