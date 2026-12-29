"""What a TV camera would show: real camera footprints from SkillCorner, matched to the ball position."""
import numpy as np

from .data import SC, WORK, RAW


def footprints(matches, every=20):
    """(ball xy, 4 corners) samples in raw pitch metres, camera side y < 0, for wide shots with the ball in view."""
    B, C = [], []
    import json

    for m in matches:
        d = np.load(WORK / f"sc_{m}.npz")
        i = json.load(open(RAW / f"skillcorner/{m}_match.json"))
        s = np.array([105 / i["pitch_length"], 68 / i["pitch_width"]])
        b, c = d["ball"][::every], d["corners"][::every].reshape(-1, 4, 2) * s
        b_xy = b[:, :2] * s
        ok = (b[:, 3] == 1) & ~np.isnan(c).any((1, 2))
        ok[ok] &= inside(c[ok], b_xy[ok][:, None])[:, 0]
        B.append(b_xy[ok])
        C.append(c[ok])
    return np.concatenate(B), np.concatenate(C)


def inside(quad, pts):
    """quad (N,4,2) convex, pts (N,P,2) -> (N,P) bool."""
    a, b = quad[:, None], np.roll(quad, -1, 1)[:, None]
    p = pts[:, :, None]
    z = (b - a)[..., 0] * (p - a)[..., 1] - (b - a)[..., 1] * (p - a)[..., 0]
    return (z >= 0).all(-1) | (z <= 0).all(-1)


class Camera:
    zoom = 1.0  # set by calibrate(): random views ignore that operators frame the players, so they come out too tight

    def __init__(self, B, C):
        from scipy.spatial import cKDTree

        # a view of the left half is as plausible mirrored to the right half; the camera side never flips
        self.B, self.C = np.r_[B, B * [-1, 1]], np.r_[C, C * [-1, 1]]
        self.tree = cKDTree(self.B)

    def sample(self, ball, rng, k=60):
        """One real view whose ball was near this ball, nudged so the ball sits where it did in that view."""
        _, i = self.tree.query(ball, k=k)
        j = i[np.arange(len(ball)), rng.integers(0, k, len(ball))]
        return ball[:, None] + (self.C[j] - self.B[j][:, None]) * self.zoom

    def calibrate(self, passes, seed=0):
        """Choose the zoom at which simulated views show as many players as the real broadcast did at the same passes."""
        P = [p for p in passes if len(p["xy"]) == 22]
        raw = np.array([p["xy"] * p["sgn"] for p in P])
        ball = np.array([x[p["passer"]] for x, p in zip(raw, P)])
        real = np.mean([p["det"].sum() for p in P])
        lo, hi = 0.8, 1.6
        for _ in range(12):
            self.zoom = (lo + hi) / 2
            n = inside(self.sample(ball, np.random.default_rng(seed)), raw).sum(1).mean()
            lo, hi = (self.zoom, hi) if n < real else (lo, self.zoom)
        return self


def library(matches=None):
    return Camera(*footprints(matches or SC))
