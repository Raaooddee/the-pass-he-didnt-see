import { makeEngine } from "./engine.js";
const $ = id => document.getElementById(id), NS = "http://www.w3.org/2000/svg";
const el = (t, a = {}, ...kids) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); e.append(...kids); return e; };
const pct = v => Math.round(v * 100) + "%", per100 = v => { const t = Math.abs(v * 100).toFixed(1); return (t === "0.0" ? "" : v > 0 ? "+" : "−") + t; };
const D = await (await fetch("data.json")).json(), E = makeEngine(D);
let S, pos, sel = 0, reveal = false, moved = false, last;

const LABEL = { film: "Real footage", sure: "Clear picture", unsure: "Can't see enough", wrong: "Sure but wrong" };
const seen = {};
D.scenes.forEach((s, i) => {
  seen[s.kind] = (seen[s.kind] || 0) + 1;
  const b = document.createElement("button");
  b.textContent = `${LABEL[s.kind]} ${D.scenes.filter(x => x.kind === s.kind).length > 1 ? seen[s.kind] : ""}`.trim();
  b.onclick = () => load(i); $("scenes").append(b);
});

// ---------- the map
function pitch(g) {
  const a = { fill: "none", stroke: "var(--line)", "stroke-width": 0.35 };
  g.append(el("rect", { x: -52.5, y: -34, width: 105, height: 68, ...a }), el("line", { x1: 0, x2: 0, y1: -34, y2: 34, ...a }), el("circle", { r: 9.15, ...a }));
  for (const s of [-1, 1]) {
    g.append(el("rect", { x: s > 0 ? 36 : -52.5, y: -20.16, width: 16.5, height: 40.32, ...a }), el("rect", { x: s > 0 ? 47 : -52.5, y: -9.16, width: 5.5, height: 18.32, ...a }),
      el("rect", { x: s > 0 ? 52.5 : -54.5, y: -3.66, width: 2, height: 7.32, ...a, "stroke-width": 0.6 }));
  }
}
const mx = p => p[0], my = p => -p[1]; // the page draws y downwards

function evaluate() {
  const s = pos[0], A = [], ai = [], O = [];
  for (let i = 1; i < pos.length; i++) if (E.inside(S.quad, pos[i])) { if (S.mate[i]) { A.push(pos[i]); ai.push(i); } else O.push(pos[i]); }
  if (!A.length) return { opts: [], share: 0, best: -1, unreadable: true, O };
  const R = E.plain(s, A, O, S.quad), W = E.worlds(s, A, O, S.quad, S.sgn, S.noisy);
  const opts = R.map((r, k) => ({ ...r, i: ai[k], share: W.share[k] })).sort((a, b) => b.share - a.share || b.ev - a.ev);
  return { opts, share: opts[0].share, best: opts[0].i, other: W.other, unreadable: W.unreadable, O };
}
function truth() { // every player visible: only possible for tracked moments
  if (!S.hidden.length || moved) return null;
  const M = [], id = [], O = [];
  for (let i = 1; i < pos.length; i++) S.mate[i] ? (M.push(pos[i]), id.push(i)) : O.push(pos[i]);
  S.hidden.forEach((p, k) => S.hiddenMate[k] ? (M.push(p), id.push(-1 - k)) : O.push(p));
  const r = E.rate(pos[0], M, O); let b = 0; r.forEach((v, k) => { if (v.ev > r[b].ev) b = k; });
  return { id: id[b], at: M[b], ...r[b] };
}

function draw() {
  const m = $("map"); m.replaceChildren();
  m.append(el("defs", {}, el("marker", { id: "h", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 4, markerHeight: 4, orient: "auto" }, el("path", { d: "M0 0 10 5 0 10z", fill: "var(--dark)" })),
    el("clipPath", { id: "pc" }, el("rect", { x: -55, y: -37, width: 110, height: 74 }))));
  m.append(el("polygon", { points: S.quad.map(p => mx(p) + "," + my(p)).join(" "), fill: "#fbfaf6", opacity: 0.75, "clip-path": "url(#pc)" }));
  pitch(m);
  const r = last = evaluate(), ok = r.share >= D.tau, top = r.opts.slice(0, 3), t = reveal ? truth() : null;
  top.slice().reverse().forEach(o => {
    const b = o.i === r.best && ok;
    m.append(el("line", { x1: mx(pos[0]), y1: my(pos[0]), x2: mx(pos[o.i]), y2: my(pos[o.i]), stroke: "var(--dark)", "stroke-width": b ? 1 : 0.45, opacity: b ? 1 : 0.6, "stroke-dasharray": b ? "none" : "1.4 1.2", ...(b ? { "marker-end": "url(#h)" } : {}) }));
  });
  if (S.played != null && !moved) m.append(el("line", { x1: mx(pos[0]), y1: my(pos[0]), x2: mx(pos[S.played]), y2: my(pos[S.played]), stroke: "var(--gold)", "stroke-width": 0.6, "stroke-dasharray": "0.4 1.1", "stroke-linecap": "round" }));
  if (reveal) S.hidden.forEach((p, k) => m.append(el("circle", { cx: mx(p), cy: my(p), r: 1.5, fill: "none", stroke: S.hiddenMate[k] ? "var(--own)" : "var(--opp)", "stroke-width": 0.4, "stroke-dasharray": "0.8 0.6" })));
  if (t && t.id < 0) m.append(el("line", { x1: mx(pos[0]), y1: my(pos[0]), x2: mx(t.at), y2: my(t.at), stroke: "var(--own)", "stroke-width": 0.6, "stroke-dasharray": "2 1" }));
  const big = m.clientWidth < 420 ? 1.45 : 1;
  pos.forEach((p, i) => {
    const g = el("g", { class: "man", tabindex: 0, role: "button", "aria-label": `${i === 0 ? "Player on the ball" : S.mate[i] ? "Team-mate " + i : "Opponent"} at ${Math.round(p[0])}, ${Math.round(p[1])}. Arrow keys move.`, transform: `translate(${mx(p)} ${my(p)}) scale(${big})` });
    g.append(el("circle", { r: big > 1 ? 4.6 : 3.2, fill: "transparent" }));
    g.append(S.mate[i] ? el("circle", { r: 1.75, fill: "var(--own)", stroke: "#fff", "stroke-width": 0.35 }) : el("rect", { x: -1.55, y: -1.55, width: 3.1, height: 3.1, rx: 0.5, fill: "var(--opp)", stroke: "#fff", "stroke-width": 0.35 }));
    if (i === 0) g.append(el("circle", { r: 0.75, fill: "#fff" }));
    else if (S.mate[i]) { const x = el("text", { "text-anchor": "middle", y: 0.75, "font-size": 2.1, "font-weight": 700, fill: "#fff" }); x.textContent = i; g.append(x); }
    g.dataset.i = i; m.append(g);
  });
  m.append(m.querySelector('[data-i="0"]')); // the player on the ball stays on top
  const box = $("say"), who = i => i > 0 ? "player " + i : "someone off camera";
  box.className = ok ? "say" : "say no";
  const o = r.opts[0], alt = r.opts.slice().sort((a, b) => b.ev - a.ev)[0];
  let head, body;
  if (ok) { head = `Best pass: ${who(o.i)}`; body = `${pct(o.p)} chance it arrives. Worth ${per100(o.ev)} goals per 100 tries. It wins in ${pct(o.share)} of the full pictures that fit this view.` + (o.ev < 0 ? " Every pass here gives up some danger, so a shot or keeping the ball may be better. This model only compares passes." : ""); }
  else if (r.unreadable) { head = "I can't see enough"; body = r.opts.length ? "The teams I read from the shirts don't add up, so I won't name a pass." : "No team-mate is on camera."; }
  else { head = "I can't see enough"; body = `${who(alt.i)[0].toUpperCase() + who(alt.i).slice(1)} looks best on screen, but only wins in ${pct(alt.share)} of the full pictures that fit this view. I need ${pct(D.tau)}.` + (r.other > 0.35 ? " Too much depends on people off camera." : ""); }
  if (t) body += t.id === (ok ? o.i : alt.i) ? " With everyone visible, that is also the best pass." : ` With everyone visible, the best pass is ${who(t.id)} (${pct(t.p)} chance).`;
  box.replaceChildren(Object.assign(document.createElement("b"), { textContent: head }), body);
  $("opts").replaceChildren(...r.opts.slice(0, 5).map(o => {
    const tr = document.createElement("tr");
    [`Player ${o.i}${S.played === o.i && !moved ? " (played)" : ""}`, o.off ? "offside" : pct(o.p), per100(o.ev), pct(o.share)].forEach(v => tr.append(Object.assign(document.createElement("td"), { textContent: v }))); return tr;
  }));
  shot(r, ok);
}

// ---------- the picture: a real frame, or a drawing of what the camera would show
function shot(r, ok) {
  const box = $("shot");
  let w, h, P;
  if (S.img) { w = S.w; h = S.h; P = S.P; }
  else { w = 1280; h = 720; P = homography(S.quad, [[0, 40], [0, 720], [1280, 720], [1280, 40]]); }
  const to = p => { const c = P.map(q => q[0] * p[0] + q[1] * p[1] + q[2]); return c[2] * sign > 0 ? [c[0] / c[2], c[1] / c[2]] : null; };
  const c0 = P[2][0] * pos[0][0] + P[2][1] * pos[0][1] + P[2][2], sign = Math.sign(c0);
  const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, class: S.img ? "over" : "", role: "img", "aria-label": S.img ? "Video frame with detected players marked" : "Drawing of the camera view" });
  const path = pts => { const q = pts.map(to).filter(Boolean).filter(p => Math.abs(p[0]) < 9000 && Math.abs(p[1]) < 9000); return q.length > 1 ? "M" + q.map(p => p.map(v => v.toFixed(1)).join(" ")).join("L") : ""; };
  const seg = (a, b, n = 40) => Array.from({ length: n + 1 }, (_, i) => [a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n]);
  if (!S.img) {
    svg.append(el("rect", { width: w, height: h, fill: "#2f6b45" }));
    const L = [[[-52.5, -34], [52.5, -34]], [[52.5, -34], [52.5, 34]], [[52.5, 34], [-52.5, 34]], [[-52.5, 34], [-52.5, -34]], [[0, -34], [0, 34]]];
    for (const s of [-1, 1]) for (const [d, k] of [[16.5, 20.16], [5.5, 9.16]]) L.push([[s * 52.5, k], [s * (52.5 - d), k]], [[s * (52.5 - d), k], [s * (52.5 - d), -k]], [[s * (52.5 - d), -k], [s * 52.5, -k]]);
    for (const [a, b] of L) svg.append(el("path", { d: path(seg(a, b)), fill: "none", stroke: "#cfe3d2", "stroke-width": 3, opacity: 0.85 }));
    svg.append(el("path", { d: path(Array.from({ length: 61 }, (_, i) => [9.15 * Math.cos(i * Math.PI / 30), 9.15 * Math.sin(i * Math.PI / 30)])), fill: "none", stroke: "#cfe3d2", "stroke-width": 3, opacity: 0.85 }));
  }
  const size = p => { const a = to(p), b = to([p[0] + 1, p[1]]), c = to([p[0] - 1, p[1]]); return a && b && c ? Math.min(90, Math.max(7, Math.hypot(b[0] - c[0], b[1] - c[1]) / 2)) : 0; };
  if (ok && r.best > 0) { const a = to(pos[0]), b = to(pos[r.best]); if (a && b) svg.append(el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: "#ffe27a", "stroke-width": 7, "stroke-linecap": "round", opacity: 0.95 })); }
  pos.map((p, i) => [p, i, to(p)]).filter(x => x[2]).sort((a, b) => a[2][1] - b[2][1]).forEach(([p, i, c]) => {
    const k = size(p), col = S.mate[i] ? "var(--own)" : "var(--opp)";
    if (S.img) svg.append(el("ellipse", { cx: c[0], cy: c[1], rx: k * 1.0, ry: k * 0.45, fill: "none", stroke: "#fff", "stroke-width": 6 }), el("ellipse", { cx: c[0], cy: c[1], rx: k * 1.0, ry: k * 0.45, fill: "none", stroke: col, "stroke-width": 4 }));
    else svg.append(el("ellipse", { cx: c[0], cy: c[1], rx: k * 0.6, ry: k * 0.2, fill: "#0004" }), el("rect", { x: c[0] - k * 0.26, y: c[1] - k * 1.75, width: k * 0.52, height: k * 1.7, rx: k * 0.24, fill: S.mate[i] ? "#5b93f5" : "#f0803c", stroke: "#fff", "stroke-width": 1.5 }), el("circle", { cx: c[0], cy: c[1] - k * 1.95, r: k * 0.22, fill: "#f3e3d3" }));
    if (S.mate[i] && i) { const t = el("text", { x: c[0], y: c[1] + (S.img ? k * 0.45 + 24 : 26), "text-anchor": "middle", "font-size": 24, "font-weight": 700, fill: "#fff", stroke: "#0b1c13", "stroke-width": 5, "paint-order": "stroke" }); t.textContent = i; svg.append(t); }
    if (i === 0) { const b = S.ball && !moved ? S.ball : [c[0] + k * 0.5, c[1]]; svg.append(el("circle", { cx: b[0], cy: b[1], r: Math.max(6, k * 0.16), fill: "#fff", stroke: "#111", "stroke-width": 2 })); }
  });
  const kids = [svg];
  if (S.img) { const old = box.querySelector("img"); const im = old && old.getAttribute("src") === S.img ? old : Object.assign(new Image(), { src: S.img, width: w, height: h, alt: "Frame from a fan-filmed match, wide view" }); kids.unshift(im); }
  box.replaceChildren(...kids);
}
function homography(a, b) { // four point pairs -> 3x3 by elimination
  const M = [];
  a.forEach(([x, y], i) => { const [u, v] = b[i]; M.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]); });
  for (let c = 0; c < 8; c++) { let p = c; for (let r = c; r < 8; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r; [M[c], M[p]] = [M[p], M[c]]; for (let r = 0; r < 8; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 9; k++) M[r][k] -= f * M[c][k]; } }
  const h = M.map((r, i) => r[8] / r[i]); return [h.slice(0, 3), h.slice(3, 6), [h[6], h[7], 1]];
}

function load(i) {
  S = D.scenes[i]; pos = S.pos.map(p => p.slice()); moved = false; reveal = false;
  [...$("scenes").children].forEach((b, k) => b.setAttribute("aria-pressed", k === i));
  $("reveal").hidden = !S.hidden.length; $("reveal").setAttribute("aria-pressed", false);
  $("shotcap").textContent = S.img ? `Real frame from a fan video. An open detector found the people. Pitch points, teams and the ball were set by hand${S.added ? `, and ${S.added} hidden opponent was added` : ""}, because my automatic map failed on this angle. Video: FCUFAN, CC BY 3.0, cropped, drawn on.`
    : "Drawing, not video: a real passing moment from open tracking data, seen through a real camera view, some mirrored so the camera sits at the bottom. Dotted gold is the pass that was played.";
  draw();
}
const m = $("map");
m.addEventListener("pointerdown", e => {
  const g = e.target.closest(".man"); if (!g) return;
  const at = ev => { const q = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m.getScreenCTM().inverse()); return [q.x, -q.y]; }, c = at(e);
  sel = pos.reduce((b, p, i) => Math.hypot(p[0] - c[0], p[1] - c[1]) < Math.hypot(pos[b][0] - c[0], pos[b][1] - c[1]) ? i : b, 0); // touch areas overlap: take the nearest
  e.preventDefault(); m.setPointerCapture(e.pointerId);
  let raf = 0;
  const mv = ev => { const q = at(ev); pos[sel] = [Math.max(-52.5, Math.min(52.5, q[0])), Math.max(-34, Math.min(34, q[1]))]; moved = true; if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); };
  const up = () => { m.removeEventListener("pointermove", mv); m.removeEventListener("pointerup", up); m.removeEventListener("pointercancel", up); };
  m.addEventListener("pointermove", mv); m.addEventListener("pointerup", up); m.addEventListener("pointercancel", up);
});
m.addEventListener("keydown", e => {
  const g = e.target.closest(".man"), d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (!g || !d) return;
  e.preventDefault(); const i = +g.dataset.i; pos[i] = [pos[i][0] + d[0], pos[i][1] + d[1]]; moved = true; draw(); m.querySelector(`[data-i="${i}"]`).focus();
});
$("reset").onclick = () => load(D.scenes.indexOf(S));
$("reveal").onclick = () => { reveal = !reveal; $("reveal").setAttribute("aria-pressed", reveal); draw(); };

// ---------- the locked results
const F = D.final;
if (F) {
  const T = F.trust, r = x => `${pct(x.range95[0])} to ${pct(x.range95[1])}`;
  $("answer").textContent = `From one simulated TV picture, the "best pass" matches the full-pitch answer only ${pct(T.tv.value)} of the time. If the AI may stay silent, it speaks on ${pct(T.coverage.value)} of passes and matches ${pct(T.answered.value)} of the time.`;
  $("trustp").textContent = `I took ${T.tv.n.toLocaleString("en")} real passes from four matches where every player was tracked, hid everyone a TV camera would miss, and added the mistakes my vision step really makes. Then I asked if the best pass stayed the same.`;
  const charts = () => { bars($("chart"), [["Everyone visible", 1, null], ["Camera cuts players off", T.camera_only.value, T.camera_only.range95], ["Vision mistakes only", T.mistakes_only.value, T.mistakes_only.range95], ["Simulated TV: both", T.tv.value, T.tv.range95], ["Both, may refuse", T.answered.value, T.answered.range95]]); curve($("curve"), T.curve); };
  charts(); let wide = innerWidth; addEventListener("resize", () => { if (innerWidth !== wide) { wide = innerWidth; charts(); draw(); } });
  $("nop").textContent = `The AI answers only when one pass wins in at least ${pct(D.tau)} of the full pictures that could be true. A simpler rule, the gap between the top two passes, does worse: ${pct(T.rival.value)} right on a similar share. But if the AI had to answer every time, the simple rule would be better, as the right end of the chart shows.`;
  const P = F.pass_model, V = F.vision, G = F.pipeline;
  const rows = [["Player position error (median, unseen matches)", `${V.error_median_m.toFixed(2)} m`], ["Players found", pct(V.found)], ["Put on the right team", pct(V.team_right)], ["Ball found within 2 m", pct(V.ball_found_within_2m)],
    ["Whole path right on real pictures, one tap on the ball", `${pct(G.one_tap.right.value)} (${r(G.one_tap.right)})`], ["Whole path right, fully automatic", `${pct(G.automatic.right.value)} (${r(G.automatic.right)})`],
    ["Gap between predicted and real completion", `${(P.same_source.models["geometry logistic"].calibration_gap * 100).toFixed(1)} points; other league ${(P.other_league.models["geometry logistic"].calibration_gap * 100).toFixed(1)}`]];
  $("facts").replaceChildren(...rows.map(a => { const tr = document.createElement("tr"); a.forEach(v => tr.append(Object.assign(document.createElement("td"), { textContent: v }))); return tr; }));
}
function bars(box, rows) {
  const W = Math.min(760, box.clientWidth), H = rows.length * 46 + 34, x0 = W < 500 ? 150 : 210, s = v => x0 + v * (W - x0 - (W < 500 ? 22 : 60)), v = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": rows.map(r => `${r[0]}: ${pct(r[1])}`).join("; ") });
  [0, .25, .5, .75, 1].forEach(t => { const l = el("text", { x: s(t), y: H - 6, "text-anchor": "middle", class: "q" }); l.textContent = pct(t); v.append(el("line", { x1: s(t), x2: s(t), y1: 4, y2: H - 26, stroke: "var(--rule)" }), l); });
  rows.forEach(([n, q, c], i) => {
    const y = i * 46 + 12, a = el("text", { x: 0, y: y + 17 }), b = el("text", { x: (c ? s(c[1]) : s(q)) + 9, y: y + 17, "font-weight": 600 }), w = s(q) - x0; a.textContent = n; b.textContent = q === 1 ? "" : pct(q);
    const bar = el("path", { d: `M${x0} ${y}h${w - 4}a4 4 0 0 1 4 4v16a4 4 0 0 1-4 4h${4 - w}z`, fill: i >= 3 ? "var(--own)" : "#9db4c9" });
    bar.append(el("title", {}, `${n}: ${pct(q)}${c ? `, 95% range ${pct(c[0])} to ${pct(c[1])}` : ""}`));
    v.append(a, bar); if (c) v.append(el("line", { x1: s(c[0]), x2: s(c[1]), y1: y + 12, y2: y + 12, stroke: "var(--ink)", "stroke-width": 2 })); v.append(b);
  });
  box.replaceChildren(v, Object.assign(document.createElement("p"), { className: "soft", textContent: "Share of passes where the best team-mate stays the same. Dark lines are 95% ranges. In the last row the AI speaks on only the passes it is sure about." }));
}
function curve(box, C) {
  const W = Math.min(760, box.clientWidth), H = 300, R = W - 100, x = v => 50 + v * R, y = v => 256 - v * 240, v = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Accuracy falls as the AI answers more passes" });
  [0, .25, .5, .75, 1].forEach(t => { const a = el("text", { x: 42, y: y(t) + 4, "text-anchor": "end", class: "q" }), b = el("text", { x: x(t), y: 276, "text-anchor": "middle", class: "q" }); a.textContent = b.textContent = pct(t); v.append(el("line", { x1: 50, x2: 50 + R, y1: y(t), y2: y(t), stroke: "var(--rule)" }), a, b); });
  [["rival", "var(--opp)", "Simple gap rule", 44], ["answered", "var(--own)", "Imagined worlds", -14]].forEach(([k, c, n, d]) => {
    v.append(el("path", { d: "M" + C.map(p => x(p.coverage) + " " + y(p[k])).join("L"), fill: "none", stroke: c, "stroke-width": 2 }));
    C.forEach(p => { const h = el("circle", { cx: x(p.coverage), cy: y(p[k]), r: 9, fill: "transparent" }); h.append(el("title", {}, `${n}: answers ${pct(p.coverage)}, right ${pct(p[k])}`)); v.append(el("circle", { cx: x(p.coverage), cy: y(p[k]), r: 3, fill: c }), h); });
    const q = C[k === "rival" ? 2 : 5], t = el("text", { x: x(q.coverage) + 8, y: y(q[k]) + d }); t.textContent = n; v.append(t);
  });
  const l = el("text", { x: 50 + R / 2, y: 296, "text-anchor": "middle", class: "q" }); l.textContent = "Share of passes answered"; v.append(l);
  box.replaceChildren(v, Object.assign(document.createElement("p"), { className: "soft", textContent: "Height is the share of answers that match the full-pitch best pass." }));
}
const LI = ["The camera and the mistakes are simulated on top of tracked matches. On real pictures nobody knows where the off-camera players are, so that part can't be checked directly.",
  "\"Best\" depends on the model. A second model, just as good at predicting completions, names the same best pass only 61% of the time, even with everyone visible.",
  "Players choose passes for a reason. Passes nobody tried are missing from the data, so chances for unusual passes are guesses.",
  "It sees positions only: no speed, body shape, footedness or pressure from behind.",
  "Four locked matches from one country's leagues is a small test. Vision was tested on three matches from one competition set.",
  "The ball is about 10 pixels wide. Finding it automatically is the weakest part, so one tap is usually needed."];
$("limits").replaceChildren(...LI.map(t => Object.assign(document.createElement("li"), { textContent: t })));
$("credits").innerHTML = `Code, report and decision log: <a href="https://github.com/Raaooddee/the-pass-he-didnt-see">GitHub</a>. Video frames: <a href="https://commons.wikimedia.org/wiki/File:Ajax_v_Utrecht_Dec_2024_edited.webm">FCUFAN</a>, <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>, cropped and drawn on. Tracked moments: <a href="https://doi.org/10.6084/m9.figshare.28196177">Bassek et al., DFL data</a>, CC BY 4.0. Camera views and pass training data: <a href="https://github.com/SkillCorner/opendata">SkillCorner</a>, MIT. Vision was measured on <a href="https://arxiv.org/abs/2404.11335">SoccerNet-GSR</a>; none of its pictures are shown. Pitch mapping: <a href="https://github.com/mguti97/PnLCalib">PnLCalib</a>.`;
load(0);
