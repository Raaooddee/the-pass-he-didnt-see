// The same pass model as src/unseen/model.py and trust.py, small enough to rerun on every drag.
// Coordinates: metres from the centre spot, the team on the ball attacks towards x = +52.5.
export function makeEngine(D) {
  const { arrive, fwd, agn } = D.model;
  const lin = (m, f) => { let z = m.b; for (let i = 0; i < f.length; i++) z += m.w[i] * (f[i] - m.mu[i]) / m.sd[i]; return 1 / (1 + Math.exp(-z)); };
  const place = (x, y) => { y = Math.abs(y); const d = Math.hypot(52.5 - x, y); return [d / 10, Math.exp(-d / 12), y / 10, Math.max(x, 0) / 10]; };
  const threat = (x, y) => { const g = place(x, y); return lin(fwd, g) - lin(agn, g); };

  function features(s, t, opp) {
    const vx = t[0] - s[0], vy = t[1] - s[1], d = Math.hypot(vx, vy) + 1e-6, ux = vx / d, uy = vy / d;
    let ang = 45, seg = 10, recv = 15, press = 10;
    for (const o of opp) {
      const wx = o[0] - s[0], wy = o[1] - s[1], along = ux * wx + uy * wy, perp = Math.abs(ux * wy - uy * wx);
      if (along > 0 && along < d) { ang = Math.min(ang, Math.atan2(perp, Math.max(along, 1e-6)) * 180 / Math.PI); seg = Math.min(seg, perp); }
      recv = Math.min(recv, Math.hypot(t[0] - o[0], t[1] - o[1]));
      press = Math.min(press, Math.hypot(wx, wy));
    }
    return [d, d * d / 30, ang, seg, recv, Math.log(recv + 0.5), press, vx, Math.max(-vx, 0), t[0], Math.abs(t[1])];
  }
  function offsideLine(sx, opp) {
    let a = -99, b = -99;
    for (const o of opp) { if (o[0] > a) { b = a; a = o[0]; } else if (o[0] > b) b = o[0]; }
    return Math.max(b, sx, 0) + 0.5;
  }
  // one row per team-mate: chance p, value if it arrives, value if it is lost, change against keeping the ball
  function rate(s, mates, opp) {
    const line = offsideLine(s[0], opp), here = threat(s[0], s[1]);
    return mates.map(t => {
      const off = t[0] > line, p = off ? 0 : lin(arrive, features(s, t, opp)), good = threat(t[0], t[1]), bad = -threat(-t[0], t[1]);
      return { p, good, bad, off, ev: p * good + (1 - p) * bad - here };
    });
  }
  const inside = (q, p) => { let pos = true, neg = true; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4], z = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); if (z < 0) pos = false; if (z > 0) neg = false; } return pos || neg; };
  const KEEPER = [48, 0];
  const plain = (s, mates, opp, quad) => rate(s, mates, !quad || inside(quad, KEEPER) ? opp : [...opp, KEEPER]);
  const readable = (m, o) => { const a = m + 1; return a <= 11 && o <= 11 && Math.min(a, o) >= 0.25 * (a + o); };
  const rnd = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const clip = (v, m) => Math.max(-m, Math.min(m, v));

  // the people the camera may be missing, copied from real moments that look alike on screen
  function donors(s, quad, mates, opp) {
    const near = D.donors.map((d, i) => [Math.hypot(d.s[0] - s[0], d.s[1] - s[1]), i]).sort((a, b) => a[0] - b[0]).slice(0, 120);
    const mean = a => a.length ? [a.reduce((t, p) => t + p[0], 0) / a.length, a.reduce((t, p) => t + p[1], 0) / a.length] : null;
    const mm = mean(mates), mo = mean(opp);
    return near.map(([, i]) => {
      const d = D.donors[i], dx = s[0] - d.s[0], dy = s[1] - d.s[1];
      const mv = a => a.map(p => [clip(p[0] + dx, 52.5), clip(p[1] + dy, 34)]);
      const M = mv(d.m), O = mv(d.o), mi = M.filter(p => inside(quad, p)), oi = O.filter(p => inside(quad, p));
      let cost = 3 * Math.abs(mi.length - mates.length) + 3 * Math.abs(oi.length - opp.length);
      for (const [seen, got] of [[mm, mean(mi)], [mo, mean(oi)]]) if (seen) { const g = got || [0, 0]; cost += Math.hypot(seen[0] - g[0], seen[1] - g[1]); }
      return { cost, m: M.filter(p => !inside(quad, p)), o: O.filter(p => !inside(quad, p)) };
    }).sort((a, b) => a.cost - b.cost).slice(0, 40);
  }
  // share of plausible full pictures in which each team-mate is the best pass; `other` = someone the camera cannot confirm
  function worlds(s, mates, opp, quad, sgn, noisy, n = 200) {
    const win = new Array(mates.length).fill(0); let other = 0;
    if (!mates.length || noisy === true && !readable(mates.length, opp.length)) return { share: win, other: 1, unreadable: true };
    const pool = donors(s, quad, mates, opp), r = rnd(11), seen = [s, ...mates, ...opp];
    const take = (a, k) => { a = a.slice(); const out = []; while (k-- > 0 && a.length) out.push(a.splice(Math.floor(r() * a.length), 1)[0]); return out; };
    for (let k = 0; k < n; k++) {
      let pos = seen, side = seen.map((_, i) => i <= mates.length), gone = seen.map(() => false);
      if (noisy) {
        const L = D.mistakes[Math.floor(r() * D.mistakes.length)], fx = r() < 0.5 ? -1 : 1;
        const w = [];
        pos = seen.map((p, i) => {
          let b = 1e9, j = 0;
          L.forEach((l, q) => { const e = Math.hypot((p[0] - s[0]) * sgn - l[0] * fx, (p[1] - s[1]) * sgn - l[1]); if (e < b) { b = e; j = q; } });
          w.push(noisy === true && L[j][4] === 1); gone[i] = noisy === true && i > 0 && r() < D.fake; // hand-checked scenes keep position errors only
          return [p[0] + L[j][2] * fx * sgn, p[1] + L[j][3] * sgn];
        });
        side = side.map((v, i) => v !== (w[i] !== w[0]));
      }
      const A = [], id = [], O = [];
      for (let i = 1; i < seen.length; i++) if (!gone[i]) { if (side[i]) { A.push(pos[i]); id.push(i - 1); } else O.push(pos[i]); }
      const h = pool[Math.floor(r() * pool.length)];
      for (const p of take(h.m, 10 - mates.length)) { A.push(p); id.push(-1); }
      O.push(...take(h.o, 11 - opp.length));
      let b = -1, e = -Infinity; rate(pos[0], A, O).forEach((v, i) => { if (v.ev > e) { e = v.ev; b = id[i]; } });
      if (b >= 0 && b < mates.length) win[b]++; else other++;
    }
    return { share: win.map(v => v / n), other: other / n };
  }
  return { rate, plain, worlds, inside, threat, features };
}
