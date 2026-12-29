"""Hide what TV hides, add the vision step's real mistakes, and ask whether the best pass survives."""
import numpy as np

from .camera import inside

KEEPER = np.array([48.0, 0.0])


class Mistakes:
    """Whole pictures of measured mistakes: shifted, missed, wrongly coloured and invented players, kept together."""

    def __init__(self, J):
        self.L, real, fake = [], 0, 0
        for j in J:
            if not j["ok"]:
                continue
            cam = np.array([1, -1])  # labels have the camera at y > 0; here it is y < 0
            err, wrong = j["err"] * cam, j["found"] & ~j["gk"] & ~j["team_ok"]
            side = np.full(len(err), -1)
            side[j["who"][j["who"] >= 0]] = j["side"][j["who"] >= 0]
            err = np.where((wrong & (side < 0))[:, None], np.nan, err)  # shirt matched neither team: dropped as an official
            mine = j["team"][j["ids"].index(j["m"]["passer"])]
            x = (j["who"] < 0) & (j["side"] >= 0)
            extra = (j["fused"]["xy"][x] - j["ball"]) * cam
            self.L.append(((j["truth"] - j["ball"]) * cam, err, wrong & (side >= 0), extra, j["side"][x] == mine))
            real, fake = real + int((~np.isnan(err[:, 0])).sum()), fake + int(x.sum())
        self.fake = fake / (real + fake)

    def _near(self, xy, ball, rng):
        rel, err, wrong, ex, exm = self.L[rng.integers(len(self.L))]
        m = np.array([-1, 1]) if rng.random() < 0.5 else np.array([1, 1])
        n = np.hypot(*((xy - ball)[:, None] - (rel * m)[None]).transpose(2, 0, 1)).argmin(1)  # nearest labelled player in the frame
        return err[n] * m, wrong[n], ex * m, exm

    def corrupt(self, xy, mate, vis, me, quad, rng):
        """What the vision step would report: positions, team, and who each one really is (-1 = invented). Row 0 is the passer."""
        e, w, ex, exm = self._near(xy, xy[me], rng)
        e[me] = np.nan_to_num(e[me])
        keep = vis & ~np.isnan(e[:, 0])
        keep[me] = False
        o = np.where(keep)[0]
        ex, exm = ex + xy[me], exm
        on = inside(quad[None], ex[None])[0] & (np.abs(ex) < [52.5, 34]).all(1) if len(ex) else np.zeros(0, bool)
        # "team-mate" means same colour as the passer, so a miscoloured passer flips everybody
        return np.r_[(xy + e)[[me]], (xy + e)[o], ex[on]], np.r_[True, mate[o] ^ w[o] ^ w[me], exm[on] ^ w[me]], np.r_[me, o, np.full(on.sum(), -1)]

    def undo(self, xy, rng):
        """One plausible truth behind an observed picture: shifted positions, swapped teams, invented players removed."""
        e, w, _, _ = self._near(xy, xy[0], rng)
        gone = rng.random(len(xy)) < self.fake
        gone[0] = False
        return xy + np.nan_to_num(e), w ^ w[0], gone


def readable(mates, opps):
    """A usable team split: at most 11 a side, and neither side a tiny remnant, which is how a failed colour split looks."""
    a, b = len(mates) + 1, len(opps)
    return a <= 11 and b <= 11 and min(a, b) >= 0.25 * (a + b)


class Donors:
    """Real 22-player moments used to guess where off-camera people are, given only what is on camera."""

    def __init__(self, passes):
        from scipy.spatial import cKDTree

        P = [p for p in passes if len(p["xy"]) == 22 and p["mate"].sum() == 11]
        self.match = np.array([p["match"] for p in P])
        self.src = np.array([p["xy"][p["passer"]] for p in P])
        self.mates = np.array([p["xy"][p["mate"]] for p in P])
        self.opps = np.array([p["xy"][~p["mate"]] for p in P])
        self.tree = cKDTree(self.src)

    def fill(self, src, quad, mates, opps, n, rng, skip=None, pool=250):
        """quad in attack coordinates; mates/opps seen. Returns n guesses each of hidden mates (n,A,2) and opponents (n,B,2)."""
        _, idx = self.tree.query(src, k=pool)
        if skip is not None:
            idx = idx[self.match[idx] != skip]
        Q = np.repeat(quad[None], len(idx), 0)
        shift = src - self.src[idx]
        out, cost = [], np.zeros(len(idx))
        for D, seen in ((self.mates, mates), (self.opps, opps)):
            X = np.clip(D[idx] + shift[:, None], [-52.5, -34], [52.5, 34])
            ins = inside(Q, X)
            out.append((X, ins))
            cost += 3 * np.abs(ins.sum(1) - len(seen) - (seen is mates))
            if len(seen):
                c = np.where(ins[..., None], X, 0).sum(1) / np.maximum(ins.sum(1), 1)[:, None]
                cost += np.hypot(*(c - seen.mean(0)).T)
        pick = idx.argsort()[:0] if not len(idx) else rng.choice(np.argsort(cost)[: max(20, n // 2)], n)
        res = []
        for (X, ins), need in zip(out, (10 - len(mates), 11 - len(opps))):
            G = np.full((n, max(need, 0), 2), np.nan)
            for a, k in enumerate(pick):
                hid = X[k][~ins[k]]
                if need > 0 and len(hid):
                    g = hid[rng.permutation(len(hid))[:need]]
                    G[a, : len(g)] = g
            res.append(G)
        return res


def full(M, src, mates, opps):
    """Best pass with everyone visible."""
    return M.rate(src[None], mates[None], opps[None])


def keeper(quad, opps):
    """A picture that does not show the far goal still implies a goalkeeper."""
    return opps if inside(quad[None], KEEPER[None, None])[0, 0] else np.r_[opps, KEEPER[None]]


def plain(M, src, mates, opps, quad):
    return M.rate(src[None], mates[None], keeper(quad, opps)[None])[3][0]


def worlds(M, src, mates, opps, quad, donors, mistakes, rng, n=60, skip=None, sgn=1):
    """Share of plausible full pictures in which each seen team-mate is the best pass; the last entry is 'someone else'."""
    if mistakes and not readable(mates, opps):
        return np.r_[np.zeros(len(mates)), 1.0]
    hm, ho = donors.fill(src, quad, mates, opps, n, rng, skip)
    a, b = len(mates), len(opps)
    seen, mine = np.r_[src[None], mates, opps] * sgn, np.r_[True, np.ones(a, bool), np.zeros(b, bool)]
    X, side = np.repeat(seen[None], n, 0), np.repeat(mine[None], n, 0)
    if mistakes:
        for k in range(n):
            X[k], w, gone = mistakes.undo(seen, rng)
            side[k] ^= w
            X[k][gone] = np.nan
    X = X * sgn
    A = np.where(side[..., None], X, np.nan)[:, 1:]  # everyone seen may be a team-mate or an opponent in some world
    O = np.where(side[..., None], np.nan, X)[:, 1:]
    win = M.rate(X[:, 0], np.concatenate([A, hm], 1), np.concatenate([O, ho], 1))[3].argmax(1)
    return np.array([(win == i).mean() for i in range(a)] + [(win >= a).mean()])
