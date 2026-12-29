"""One camera picture -> players, ball and teams in pitch metres.

Reused open models: PnLCalib (pitch mapping), three YOLO detectors (people, two for the ball).
Written here: team split, tracking in metres, and the one-second fusion that ends at the pass.
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
WORK, RAW = ROOT / "data/work", ROOT / "data/raw/gsr"
PNL = ROOT / "third_party/PnLCalib"


class Eyes:
    def __init__(self):
        import torch
        import yaml
        from ultralytics import YOLO

        sys.path.insert(0, str(PNL))
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l

        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.nets = []
        for get, w, c in ((get_cls_net, "SV_kp", "hrnetv2_w48"), (get_cls_net_l, "SV_lines", "hrnetv2_w48_l")):
            net = get(yaml.safe_load(open(PNL / f"config/{c}.yaml")))
            net.load_state_dict(torch.load(ROOT / "models" / w, map_location="cpu", weights_only=True))
            self.nets.append(net.to(self.dev).eval())
        self.men, self.ball, self.coco = (YOLO(ROOT / f"models/{n}.pt") for n in ("player", "ball2", "yolo11m"))

    def tiles(self, net, im, grid, size, **kw):
        """Detect on overlapping crops, because a TV ball is only about 10 pixels wide."""
        h, w = im.shape[:2]
        tw, th = min(w, int(w / grid[0] * 1.12)), min(h, int(h / grid[1] * 1.12))
        at = [(min(int(i * w / grid[0]), w - tw), min(int(j * h / grid[1]), h - th)) for i in range(grid[0]) for j in range(grid[1])]
        res = net.predict([im[y : y + th, x : x + tw] for x, y in at], imgsz=size, conf=0.05, verbose=False, device=self.dev, **kw)
        return np.concatenate([np.zeros((0, 5))] + [np.c_[r.boxes.xyxy.cpu().numpy() + [x, y, x, y], r.boxes.conf.cpu().numpy()] for r, (x, y) in zip(res, at) if len(r.boxes)])

    def find_ball(self, im, H, men):
        """Two detectors vote; only candidates on the pitch within 2.5 m of somebody's feet count, since we ask about a player on the ball."""
        a, b = self.tiles(self.coco, im, (3, 2), 960, classes=[32]), self.tiles(self.ball, im, (4, 2), 640)
        o = np.concatenate([a, b])
        for r in o[: len(a)]:
            d = np.hypot(b[:, 0] - r[0], b[:, 1] - r[1]) < 12
            r[4] += b[d, 4].max() if d.any() else 0
        if H is None or not len(o) or not len(men):
            return o[:0]
        q = to_pitch(H, np.c_[(o[:, 0] + o[:, 2]) / 2, o[:, 3]])
        near = np.hypot(*(q[:, None] - to_pitch(H, feet(men))[None]).transpose(2, 0, 1)).min(1) < 2.5
        return o[near & (np.abs(q[:, 0]) < 54) & (np.abs(q[:, 1]) < 36)]

    def pitch_map(self, im):
        """3x3 matrix from image pixels to pitch metres (camera side is y > 0), or None if no map is found."""
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (complete_keypoints, coords_to_dict, get_keypoints_from_heatmap_batch_maxpool,
                                         get_keypoints_from_heatmap_batch_maxpool_l)

        t = self.torch
        x = cv2.cvtColor(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = t.from_numpy(x).permute(2, 0, 1)[None].float().div(255).to(self.dev)
        with t.no_grad():
            a, b = (n(x).cpu() for n in self.nets)
        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(a[:, :-1]), threshold=0.3434)
        ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(b[:, :-1]), threshold=0.7867)
        kp, ln = complete_keypoints(kp[0], ln[0], w=960, h=540, normalize=True)
        cam = FramebyFrameCalib(iwidth=im.shape[1], iheight=im.shape[0], denormalize=True)
        cam.update(kp, ln)
        try:
            r = cam.heuristic_voting(refine_lines=True)
        except cv2.error:  # too few pitch lines to solve for a camera
            r = None
        if not r:
            return None, np.inf
        c = r["cam_params"]
        K = np.array([[c["x_focal_length"], 0, c["principal_point"][0]], [0, c["y_focal_length"], c["principal_point"][1]], [0, 0, 1]])
        E = np.eye(4)[:3]
        E[:, 3] = -np.array(c["position_meters"])
        P = K @ np.array(c["rotation_matrix"]) @ E
        try:
            return np.linalg.inv(P[:, [0, 1, 3]]), float(r["rep_err"])
        except np.linalg.LinAlgError:
            return None, np.inf

    def look(self, im, ball=True):
        H, err = self.pitch_map(im)
        m = self.men.predict(im, imgsz=1280, conf=0.25, iou=0.6, verbose=False, device=self.dev)[0].boxes
        men = np.c_[m.xyxy.cpu().numpy(), m.conf.cpu().numpy(), m.cls.cpu().numpy()] if len(m) else np.zeros((0, 6))
        return dict(H=H, err=err, men=men, ball=self.find_ball(im, H, men) if ball else np.zeros((0, 5)), shirt=np.array([shirt(im, r) for r in men]).reshape(-1, 6), size=im.shape[:2])


def shirt(im, r):
    """Median Lab colour of the shirt, then of the shorts, ignoring grass-coloured pixels."""
    (x0, y0, x1, y1), out = r[:4], []
    w, h = x1 - x0, y1 - y0
    for a, b in ((0.15, 0.5), (0.5, 0.72)):
        c = im[int(max(0, y0 + a * h)) : int(y0 + b * h) + 1, int(max(0, x0 + 0.2 * w)) : int(x1 - 0.2 * w) + 1]
        if c.size == 0:
            out += [0.0, 0.0, 0.0]
            continue
        c = cv2.resize(c, (12, 16), interpolation=cv2.INTER_AREA)
        hsv, lab = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3), cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        keep = ~((hsv[:, 0] > 32) & (hsv[:, 0] < 90) & (hsv[:, 1] > 50))
        out += np.median(lab[keep] if keep.sum() > 8 else lab, 0).astype(float).tolist()
    return out


def to_pitch(H, uv):
    p = np.c_[np.asarray(uv, float).reshape(-1, 2), np.ones(len(np.asarray(uv).reshape(-1, 2)))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:]


def feet(men):
    return np.c_[(men[:, 0] + men[:, 2]) / 2, men[:, 3]]


def link(points, reach=2.5):
    """Track people across frames in metres. points: list of (n,2) arrays -> list of id arrays."""
    ids, last, new = [], {}, 0
    for t, p in enumerate(points):
        got = np.full(len(p), -1)
        live = [k for k, (s, _) in last.items() if t - s <= 3]
        if live and len(p):
            D = np.hypot(*(np.array([last[k][1] for k in live])[:, None] - p[None]).transpose(2, 0, 1))
            for i, j in zip(*linear_sum_assignment(np.minimum(D, 99))):
                if D[i, j] < reach * (t - last[live[i]][0]) ** 0.5:
                    got[j] = live[i]
        for j in np.where(got < 0)[0]:
            got[j], new = new, new + 1
        for j, k in enumerate(got):
            last[k] = (t, p[j])
        ids.append(got)
    return ids


KIT = np.array([0.35, 1, 1, 0.2, 0.5, 0.5])  # lightness changes with shade and shorts are small, so both count less


def kits(shirts):
    """The two kit colours of a match, learned without labels from everyone seen in its clips."""
    from sklearn.cluster import KMeans

    return KMeans(2, n_init=10, random_state=0).fit(np.asarray(shirts) * KIT).cluster_centers_


def split_teams(shirts, centres):
    """0 or 1 for the nearer kit; -1 for shirts far from both (goalkeepers, officials)."""
    d = np.linalg.norm((np.asarray(shirts) * KIT)[:, None] - centres[None], axis=2)
    return np.where(d.min(1) > ODD * np.linalg.norm(centres[0] - centres[1]), -1, d.argmin(1))


ODD = 0.75


def fuse(seen, centres):
    """Up to five pictures ending at the pass -> one map at the pass, or None when the pitch map fails."""
    ok = [s for s in seen if s["H"] is not None]
    if not ok or seen[-1]["H"] is None:
        return None
    P, B = [], []
    for s in ok:
        on = to_pitch(s["H"], feet(s["men"]))
        keep = (np.abs(on[:, 0]) < 54.5) & (np.abs(on[:, 1]) < 36) & (s["men"][:, 5] == 0)
        P.append((on[keep], s["shirt"][keep], s["men"][keep]))
        if len(s["ball"]):
            b = s["ball"][s["ball"][:, 4].argmax()]
            B.append(((b[0] + b[2]) / 2, b[3], b[4]))
        else:
            B.append(None)
    ids = link([p[0] for p in P])
    now = ids[-1]
    if len(now) < 6:
        return None
    col = np.array([np.median([P[t][1][list(ids[t]).index(k)] for t in range(len(P)) if k in ids[t]], 0) for k in now])
    ball = None
    if B[-1] is not None:
        ball = to_pitch(ok[-1]["H"], [B[-1][:2]])[0]
    return dict(xy=P[-1][0], team=split_teams(col, centres), ball=ball, conf=B[-1][2] if B[-1] else 0.0, boxes=P[-1][2], ids=now,
                H=ok[-1]["H"], size=ok[-1]["size"], tracked=np.array([sum(k in i for i in ids) for k in now]))


def run(split):
    """One job at a time: two of these at once push a 16 GB Mac into swap. Restarts pick up where they stopped."""
    out = WORK / f"seen_{split}.pkl"
    mom = json.load(open(WORK / f"gsr_{split}_moments.json"))
    res = pickle.load(open(out, "rb")) if out.exists() else []
    eyes = Eyes()
    for i in range(len(res), len(mom)):
        m = mom[i]
        res.append((m, [eyes.look(cv2.imread(str(RAW / split / f"{m['clip']}_{m['frame'] + k:06d}.jpg")), ball=k == 0) for k in range(-24, 1, 6)]))
        if i % 10 == 9 or i + 1 == len(mom):
            pickle.dump(res, open(out, "wb"))
            print(split, i + 1, "/", len(mom), flush=True)
            eyes.torch.mps.empty_cache()


if __name__ == "__main__":
    run(sys.argv[1])
