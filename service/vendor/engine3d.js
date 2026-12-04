/* Holographic 3D turbofan viewer for the twin-forget console.
 *
 * Rendered as a glowing wireframe rather than shaded solids: every stage is
 * built as normal geometry, then drawn only as its edges, with a bloom pass
 * giving the lines a luminous halo. You can see through and into the engine.
 *
 * Plain three.js, vendored, no build step. Three parts:
 *   STAGES     stage geometry definitions and detail generators
 *   Callouts   sensor anchors, elbow leader lines and holographic labels
 *   Engine3D   scene, bloom, picking, camera focus and the public API
 */

import * as THREE from './three.module.js';
import { OrbitControls } from './OrbitControls.js';
import { EffectComposer } from './pp/EffectComposer.js';
import { RenderPass } from './pp/RenderPass.js';
import { UnrealBloomPass } from './pp/UnrealBloomPass.js';
import { OutputPass } from './pp/OutputPass.js';

/* ---------------------------------------------------------------- STAGES */
/* x0/x1 are percentages along the engine axis, matching the `x` field the API
 * already returns per sensor, so sensor-to-stage assignment falls out of the
 * same numbers rather than a second hand-written mapping.
 *
 * hub0/hub1 are the inner (spool) radii. Real turbomachinery narrows the
 * annulus by raising the hub while dropping the casing, and drawing that is
 * most of what makes a compressor read as a compressor rather than a tube.
 * `rows` is the number of rotor stages; each gets a stator row behind it. */
export const STAGES = [
  { id: 'FAN',       label: 'Fan',       x0:  0, x1: 20,  r0: 1.46, r1: 1.34,
    hub0: 0.30, hub1: 0.42, kind: 'fan'  },
  { id: 'LPC',       label: 'LPC',       x0: 20, x1: 38,  r0: 1.10, r1: 0.96,
    hub0: 0.40, hub1: 0.52, rows: 5, blades: 30, kind: 'comp' },
  { id: 'HPC',       label: 'HPC',       x0: 38, x1: 54,  r0: 0.94, r1: 0.70,
    hub0: 0.46, hub1: 0.54, rows: 6, blades: 36, kind: 'comp' },
  { id: 'COMBUSTOR', label: 'Combustor', x0: 54, x1: 63,  r0: 0.78, r1: 0.78,
    hub0: 0.34, hub1: 0.36, kind: 'burn' },
  { id: 'HPT',       label: 'HPT',       x0: 63, x1: 73,  r0: 0.82, r1: 0.92,
    hub0: 0.50, hub1: 0.48, rows: 2, blades: 26, kind: 'turb' },
  { id: 'LPT',       label: 'LPT',       x0: 73, x1: 86,  r0: 0.96, r1: 1.10,
    hub0: 0.46, hub1: 0.42, rows: 3, blades: 32, kind: 'turb' },
  { id: 'NOZZLE',    label: 'Nozzle',    x0: 86, x1: 100, r0: 1.04, r1: 0.60,
    hub0: 0.40, hub1: 0.08, kind: 'noz' },
];

export const stageForX = x =>
  (STAGES.find(s => x >= s.x0 && x < s.x1) || STAGES[STAGES.length - 1]).id;

const LEN = 12;
const ax = p => (p / 100) * LEN - LEN / 2;

const CYAN = 0x2FE6E0;
const CYAN_DIM = 0x1B8C93;
const AMBER = 0xFFB04A;
const SHAFT = 0x63D2F5;

/* The cutaway. Surfaces of revolution are drawn over an arc rather than a full
 * turn, leaving a wedge open so the core is visible. LatheGeometry places a
 * point at angle phi at (r sin phi, axial, r cos phi); the quarter turn in
 * lathe() then maps that to world (axial, -r sin phi, r cos phi). The open
 * wedge therefore runs from 268 to 348 degrees, which after that mapping sits
 * up and toward the default camera. */
const CUT_START = THREE.MathUtils.degToRad(348);
const CUT_SWEEP = THREE.MathUtils.degToRad(280);
const onShell = (r, phi) => [-r * Math.sin(phi), r * Math.cos(phi)];

/* Edge lines rather than raw wireframe:true, so curved surfaces do not show
 * the triangulation diagonals. */
function edges(geo, opts = {}) {
  const m = new THREE.LineBasicMaterial({
    color: opts.color ?? CYAN,
    transparent: true,
    opacity: opts.opacity ?? 0.8,
    depthWrite: false,
  });
  return new THREE.LineSegments(new THREE.EdgesGeometry(geo, opts.angle ?? 12), m);
}

/* An invisible solid twin of each stage, used only for raycast picking so
 * clicks do not have to land exactly on a line. */
function pickSkin(geo, stageId) {
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
    visible: false, depthWrite: false }));
  m.userData.stage = stageId;
  m.userData.pickOnly = true;
  return m;
}

function lineSeg(positions, st, opts) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(
    positions instanceof Float32Array ? positions
                                      : new Float32Array(positions), 3));
  const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({
    color: opts.color ?? CYAN, transparent: true,
    opacity: opts.opacity ?? 0.7, depthWrite: false }));
  l.userData.stage = st;
  return l;
}

/* ------------------------------------------------------ surfaces of revolution
 * profile is a list of [axial, radius] pairs. LatheGeometry revolves around
 * its own Y, so the mesh is turned a quarter about Z to put the engine axis on
 * world X. Anything drawn by hand onto one of these surfaces must use
 * onShell() for the same angle convention, or it will sit a quarter turn off
 * the shell it is meant to lie on. */
function lathe(profile, seg = 52, cut = true) {
  const pts = profile.map(([x, r]) => new THREE.Vector2(Math.max(r, 1e-4), x));
  const g = new THREE.LatheGeometry(pts, seg,
                                    cut ? CUT_START : 0,
                                    cut ? CUT_SWEEP : Math.PI * 2);
  g.rotateZ(-Math.PI / 2);
  return g;
}

function shell(g, st, profile, opts = {}) {
  const geo = lathe(profile, opts.seg ?? 52, opts.cut !== false);
  const l = edges(geo, { color: opts.color ?? CYAN,
                         opacity: opts.opacity ?? 0.6,
                         angle: opts.angle ?? 6 });
  l.userData.stage = st;
  g.add(l);
  return l;
}

/* Hoops and meridians laid on a profile. EdgesGeometry alone gives the
 * silhouette; these give the surface its gridded, drawn-not-rendered look. */
function shellGrid(g, st, profile, opts = {}) {
  const hoops = opts.hoops ?? 6;
  const meridians = opts.meridians ?? 14;
  const seg = opts.seg ?? 40;
  const a0 = opts.cut === false ? 0 : CUT_START;
  const span = opts.cut === false ? Math.PI * 2 : CUT_SWEEP;
  const at = t => {                                  // sample the profile
    const u = t * (profile.length - 1);
    const i = Math.min(profile.length - 2, Math.floor(u));
    const f = u - i;
    return [profile[i][0] + (profile[i + 1][0] - profile[i][0]) * f,
            profile[i][1] + (profile[i + 1][1] - profile[i][1]) * f];
  };
  const P = [];
  const put = (x, r, phi) => { const [y, z] = onShell(r, phi); P.push(x, y, z); };

  for (let h = 0; h < hoops; h++) {
    const [x, r] = at(hoops === 1 ? 0.5 : h / (hoops - 1));
    for (let s = 0; s < seg; s++) {
      put(x, r, a0 + span * (s / seg));
      put(x, r, a0 + span * ((s + 1) / seg));
    }
  }
  for (let m = 0; m <= meridians; m++) {
    const phi = a0 + span * (m / meridians);
    for (let s = 0; s < 18; s++) {
      const [xa, ra] = at(s / 18), [xb, rb] = at((s + 1) / 18);
      put(xa, ra, phi); put(xb, rb, phi);
    }
  }
  const l = lineSeg(P, st, { color: opts.color ?? CYAN_DIM,
                             opacity: opts.opacity ?? 0.3 });
  g.add(l);
  return l;
}

function ring(g, st, x, r, seg, opts) {
  const P = [];
  for (let s = 0; s < seg; s++) {
    const a = (s / seg) * Math.PI * 2, b = ((s + 1) / seg) * Math.PI * 2;
    P.push(x, Math.cos(a) * r, Math.sin(a) * r,
           x, Math.cos(b) * r, Math.sin(b) * r);
  }
  g.add(lineSeg(P, st, opts));
}

/* ------------------------------------------------------------------ blades
 * A blade is lofted from aerofoil sections stacked along the span. Each
 * section is scaled (taper), rotated about the span axis (twist, which is what
 * makes a fan blade look wrung) and shifted downstream with radius (sweep).
 * Root twist is large and tip twist small because the blade must meet the same
 * axial flow at very different local blade speeds. */
function section(v, o) {
  const r = o.rIn + (o.rOut - o.rIn) * v;
  const c = o.chord + ((o.chordTip ?? o.chord) - o.chord) * v;
  const th = o.thick * (1 - 0.45 * v);
  const tw = o.twistRoot + (o.twistTip - o.twistRoot) * v;
  const cam = (o.camber ?? 0.16) * c;
  const dx = (o.sweep ?? 0) * v * v;
  const N = o.nFoil ?? 7;
  const out = [];
  const put = (a, b) => out.push(new THREE.Vector3(
    a * Math.cos(tw) - b * Math.sin(tw) + dx, r,
    a * Math.sin(tw) + b * Math.cos(tw)));
  const thickAt = u => th * 0.5 * Math.sin(Math.PI * Math.pow(u, 0.78));
  for (let i = 0; i <= N; i++) {                 // suction side, LE to TE
    const u = i / N;
    put((u - 0.5) * c, cam * Math.sin(Math.PI * u) + thickAt(u));
  }
  for (let i = N - 1; i >= 1; i--) {             // pressure side, TE to LE
    const u = i / N;
    put((u - 0.5) * c, cam * Math.sin(Math.PI * u) - thickAt(u));
  }
  return out;                                     // closed loop, 2N points
}

/* Wireframe of one blade: section outlines at root, mid and tip, plus four
 * spanwise rails. Drawn as explicit lines rather than EdgesGeometry over a
 * solid, which keeps a full compressor down to a few thousand segments. */
function bladeWire(o) {
  const nSec = o.nSec ?? 5;
  const N = o.nFoil ?? 7;
  const secs = [];
  for (let j = 0; j < nSec; j++) secs.push(section(j / (nSec - 1), o));

  const P = [];
  const push = (a, b) => P.push(a.x, a.y, a.z, b.x, b.y, b.z);
  secs.forEach((s, j) => {
    if (j !== 0 && j !== nSec - 1 && j % 2) return;   // skip alternate ribs
    for (let i = 0; i < s.length; i++) push(s[i], s[(i + 1) % s.length]);
  });
  const rails = [0, Math.round(N / 2), N, N + Math.round(N / 2)]
    .filter(i => i < 2 * N);
  rails.forEach(i => {
    for (let j = 0; j < nSec - 1; j++) push(secs[j][i], secs[j + 1][i]);
  });
  return new Float32Array(P);
}

/* Stamp `count` rotated copies of a blade into one buffer, so a whole row is
 * a single draw call instead of forty. */
function bladeRow(g, st, x, count, o, opts = {}) {
  const src = bladeWire(o);
  const n = src.length;
  const out = new Float32Array(n * count);
  const phase = opts.phase ?? 0;
  for (let i = 0; i < count; i++) {
    const a = phase + (i / count) * Math.PI * 2;
    const ca = Math.cos(a), sa = Math.sin(a);
    const base = i * n;
    for (let j = 0; j < n; j += 3) {
      const y = src[j + 1], z = src[j + 2];
      out[base + j] = src[j] + x;
      out[base + j + 1] = y * ca - z * sa;
      out[base + j + 2] = y * sa + z * ca;
    }
  }
  g.add(lineSeg(out, st, opts));
}

/* longitudinal stringers, so the casing reads as a structure not a tube */
function stringers(g, st, x0, x1, r0, r1, count, opts) {
  const P = [];
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2;
    P.push(x0, Math.cos(a) * r0, Math.sin(a) * r0,
           x1, Math.cos(a) * r1, Math.sin(a) * r1);
  }
  g.add(lineSeg(P, st, { color: opts.color ?? CYAN_DIM,
                         opacity: opts.opacity ?? 0.45 }));
}

/* ------------------------------------------------------------ stage builders */
function buildFan(g, st, x0, x1) {
  const len = x1 - x0;
  // spinner: a curved ogive rather than a straight cone
  const nose = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    nose.push([x0 - 0.62 + t * 0.98, 0.34 * Math.sqrt(t)]);
  }
  shell(g, st.id, nose, { opacity: 0.7, seg: 30, cut: false });

  bladeRow(g, st.id, x0 + 0.52, 22, {
    rIn: 0.30, rOut: 1.41, chord: 1.00, chordTip: 0.86, thick: 0.13,
    twistRoot: 1.05, twistTip: 0.16, sweep: 0.34, camber: 0.20,
    nSec: 7, nFoil: 8,
  }, { color: CYAN, opacity: 0.62 });

  // outlet guide vanes: shorter, straighter, and set the other way
  bladeRow(g, st.id, x0 + 1.95, 30, {
    rIn: 0.44, rOut: 1.24, chord: 0.40, chordTip: 0.36, thick: 0.07,
    twistRoot: -0.44, twistTip: -0.20, camber: 0.22, nSec: 3, nFoil: 6,
  }, { color: CYAN_DIM, opacity: 0.34, phase: Math.PI / 30 });

  // fan disc and the hub cone behind it
  ring(g, st.id, x0 + 0.52, 0.30, 44, { color: CYAN, opacity: 0.7 });
  shell(g, st.id, [[x0 + 0.52, 0.30], [x1, st.hub1]],
        { color: CYAN_DIM, opacity: 0.45, seg: 34 });
  for (let i = 0; i <= 3; i++)
    ring(g, st.id, x0 + 0.1 + (len - 0.2) * (i / 3),
         st.r0 + (st.r1 - st.r0) * (i / 3), 46,
         { color: CYAN, opacity: 0.5 });
}

function buildSpool(g, st, x0, x1) {
  const len = x1 - x0;
  const turb = st.kind === 'turb';
  const rows = st.rows;
  const casing = [];
  const hub = [];
  for (let i = 0; i <= 10; i++) {
    const t = i / 10;
    casing.push([x0 + len * t, st.r0 + (st.r1 - st.r0) * t]);
    hub.push([x0 + len * t, st.hub0 + (st.hub1 - st.hub0) * t]);
  }
  shell(g, st.id, casing, { opacity: 0.42, seg: 48 });
  shellGrid(g, st.id, casing, { hoops: rows + 1, meridians: 16,
                                opacity: 0.16 });
  shell(g, st.id, hub, { color: CYAN_DIM, opacity: 0.30, seg: 40 });

  for (let i = 0; i < rows; i++) {
    const t = (i + 0.32) / rows;                    // rotor
    const ts = (i + 0.78) / rows;                   // stator behind it
    const rc = st.r0 + (st.r1 - st.r0) * t;
    const rh = st.hub0 + (st.hub1 - st.hub0) * t;
    const rcs = st.r0 + (st.r1 - st.r0) * ts;
    const rhs = st.hub0 + (st.hub1 - st.hub0) * ts;
    const chord = (turb ? 0.34 : 0.30) * (1 - 0.35 * (i / rows));
    const nb = Math.round(st.blades * (turb ? 1 - 0.12 * i : 1 + 0.16 * i));

    bladeRow(g, st.id, x0 + len * t, nb, {
      rIn: rh, rOut: rc * 0.965, chord, chordTip: chord * 0.88,
      thick: turb ? 0.09 : 0.055,
      twistRoot: turb ? -0.95 : 0.72, twistTip: turb ? -0.38 : 0.24,
      camber: turb ? 0.34 : 0.18, sweep: turb ? 0 : 0.04,
      nSec: turb ? 5 : 3, nFoil: turb ? 8 : 6,
    }, { color: CYAN, opacity: turb ? 0.48 : 0.34 });

    bladeRow(g, st.id, x0 + len * ts, Math.round(nb * 1.08), {
      rIn: rhs, rOut: rcs * 0.965, chord: chord * 0.8,
      chordTip: chord * 0.72, thick: 0.045,
      twistRoot: turb ? 0.62 : -0.5, twistTip: turb ? 0.3 : -0.22,
      camber: 0.2, nSec: 3, nFoil: 5,
    }, { color: CYAN_DIM, opacity: 0.20, phase: Math.PI / nb });

    ring(g, st.id, x0 + len * t, rh, 34, { color: CYAN, opacity: 0.32 });
  }
}

function buildCombustor(g, st, x0, x1) {
  const len = x1 - x0;
  // diffuser in, bulged can, contraction out to the turbine nozzle
  const outer = [[x0, 0.60], [x0 + len * 0.16, 0.80], [x0 + len * 0.5, 0.88],
                 [x0 + len * 0.82, 0.80], [x1, 0.66]];
  const inner = [[x0, 0.36], [x0 + len * 0.2, 0.30], [x0 + len * 0.5, 0.28],
                 [x0 + len * 0.8, 0.32], [x1, 0.38]];
  shell(g, st.id, outer, { color: AMBER, opacity: 0.52, seg: 48 });
  shellGrid(g, st.id, outer, { hoops: 5, meridians: 16, color: AMBER,
                               opacity: 0.22 });
  shell(g, st.id, inner, { color: AMBER, opacity: 0.4, seg: 36 });

  // fuel nozzles on the dome, angled inward
  const P = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    const c = Math.cos(a), s = Math.sin(a);
    P.push(x0 + 0.04, c * 0.74, s * 0.74,
           x0 + len * 0.3, c * 0.56, s * 0.56);
    P.push(x0 + len * 0.3, c * 0.56, s * 0.56,
           x0 + len * 0.3, c * 0.50, s * 0.50);
  }
  g.add(lineSeg(P, st.id, { color: AMBER, opacity: 0.55 }));

  const core = new THREE.Mesh(
    new THREE.SphereGeometry(0.40, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xFFC978, transparent: true,
                                  opacity: 0.22, depthWrite: false }));
  core.position.x = (x0 + x1) / 2;
  core.scale.set(1.5, 1, 1);
  core.userData.stage = st.id;
  core.userData.flame = true;
  g.add(core);
}

function buildNozzle(g, st, x0, x1) {
  const len = x1 - x0;
  const wall = [];
  const plug = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    wall.push([x0 + len * t, st.r0 + (st.r1 - st.r0) * Math.pow(t, 0.85)]);
    plug.push([x0 + len * t, st.hub0 * (1 - Math.pow(t, 1.5)) + 0.03]);
  }
  shell(g, st.id, wall, { opacity: 0.44, seg: 46 });
  shellGrid(g, st.id, wall, { hoops: 4, meridians: 14, opacity: 0.24 });
  shell(g, st.id, plug, { color: CYAN_DIM, opacity: 0.45, seg: 32,
                          cut: false });
  for (let i = 0; i < 3; i++)                    // exhaust wash
    ring(g, st.id, x1 + 0.22 + i * 0.26, st.r1 * (1 + i * 0.06), 40,
         { color: CYAN_DIM, opacity: 0.3 - i * 0.09 });
}

function buildStage(st) {
  const g = new THREE.Group();
  g.name = st.id;
  const x0 = ax(st.x0), x1 = ax(st.x1), len = x1 - x0;

  // invisible solid for picking, so clicks need not land on a line
  const skin = pickSkin(
    new THREE.CylinderGeometry(st.r1, st.r0, len, 30, 1, true), st.id);
  skin.rotation.z = Math.PI / 2;
  skin.position.x = (x0 + x1) / 2;
  g.add(skin);

  if (st.kind === 'fan') buildFan(g, st, x0, x1);
  else if (st.kind === 'comp' || st.kind === 'turb') buildSpool(g, st, x0, x1);
  else if (st.kind === 'burn') buildCombustor(g, st, x0, x1);
  else if (st.kind === 'noz') buildNozzle(g, st, x0, x1);
  return g;
}

/* -------------------------------------------------------------- CALLOUTS */
class Callouts {
  constructor(host) {
    this.host = host;
    this.layer = document.createElement('div');
    Object.assign(this.layer.style, {
      position: 'absolute', inset: '0', pointerEvents: 'none', zIndex: 4 });
    this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    Object.assign(this.svg.style, {
      position: 'absolute', inset: '0', width: '100%', height: '100%',
      pointerEvents: 'none', zIndex: 3 });
    host.appendChild(this.svg);
    host.appendChild(this.layer);
    this.items = [];
  }

  /* real sensor data rendered in the reference's LABEL: VALUE format */
  static status(dev) {
    if (dev < 0.25) return 'NOMINAL';
    if (dev < 0.5)  return 'ELEVATED';
    if (dev < 0.75) return 'HIGH';
    return 'CRITICAL';
  }

  /* The channel's own recent trace, from the API's `trend` array. Flat when
   * the asset is new and only a couple of cycles have been simulated, which
   * is honest: there is nothing else to show yet. */
  static spark(trend) {
    if (!trend || trend.length < 3) return '';
    const w = 118, h = 24, pad = 2;
    const lo = Math.min(...trend), hi = Math.max(...trend);
    const span = (hi - lo) || 1;
    const pts = trend.map((v, i) => {
      const x = pad + (i / (trend.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - lo) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    const last = pts.split(' ').pop().split(',');
    return `<svg class="hl-spark" viewBox="0 0 ${w} ${h}" ` +
           `preserveAspectRatio="none">` +
           `<polyline points="${pts}"/>` +
           `<circle cx="${last[0]}" cy="${last[1]}" r="1.8"/></svg>`;
  }

  static weight(infl, max) {
    const r = Math.abs(infl) / (max || 1);
    return r > 0.66 ? 'PRIMARY' : r > 0.33 ? 'SECONDARY' : 'MINOR';
  }

  build(sensors, maxInfluence, limit) {
    this.clear();
    if (limit && sensors.length > limit) {
      sensors = sensors.slice()
        .sort((a, b) => Math.abs(b.influence) - Math.abs(a.influence))
        .slice(0, limit);
    }
    const n = sensors.length;
    sensors.forEach((s, i) => {
      const st = STAGES.find(v => v.id === s.stage) || STAGES[0];
      const t = (s.x - st.x0) / Math.max(1, st.x1 - st.x0);
      const r = st.r0 + (st.r1 - st.r0) * t;
      const ang = (i / Math.max(1, n)) * Math.PI * 1.7 - Math.PI * 0.8;
      const anchor = new THREE.Vector3(
        ax(s.x), Math.cos(ang) * (r + 0.08), Math.sin(ang) * (r + 0.08));

      const stat = Callouts.status(s.deviation);
      const el = document.createElement('div');
      el.className = 'holo-label';
      el.dataset.state = stat.toLowerCase();
      el.innerHTML =
        `<h4><i></i>${s.desc.toUpperCase()}<u>${s.label}</u></h4>` +
        `<div class="hl-body">` +
          `<p><span>READING</span><b>${s.value >= 0 ? '+' : ''}${s.value}</b></p>` +
          `<p><span>STATUS</span><b class="hl-${stat.toLowerCase()}">${stat}</b></p>` +
          `<p><span>WEIGHT</span><b>${Callouts.weight(s.influence, maxInfluence)}</b></p>` +
          Callouts.spark(s.trend) +
        `</div>`;
      this.layer.appendChild(el);

      const mk = tag =>
        document.createElementNS('http://www.w3.org/2000/svg', tag);
      const line = mk('polyline');
      line.setAttribute('fill', 'none');
      line.setAttribute('stroke', '#2FE6E0');
      line.setAttribute('stroke-width', '1');
      line.setAttribute('opacity', '0.7');
      this.svg.appendChild(line);

      const dot = mk('circle');
      const rad = 2.5 + (Math.abs(s.influence) / (maxInfluence || 1)) * 5;
      dot.setAttribute('r', rad.toFixed(1));
      dot.setAttribute('fill', 'none');
      dot.setAttribute('stroke', '#2FE6E0');
      dot.setAttribute('stroke-width', '1.6');
      this.svg.appendChild(dot);

      this.items.push({ s, anchor, el, line, dot, side: i % 2 ? 1 : -1 });
    });
    requestAnimationFrame(() => this.layer.classList.add('on'));
  }

  /* straight elbow: horizontal run out of the label, then a single angled
   * segment to the anchor. Labels are pinned outside the model silhouette. */
  update(camera, w, h) {
    const v = new THREE.Vector3();

    // project first, then place, so each lane can be filled top to bottom.
    // Placing in sensor order instead lets a tall two-line panel land above a
    // short one already positioned, and they overlap.
    const shot = this.items.map(it => {
      v.copy(it.anchor).project(camera);
      return { it,
               px: (v.x * 0.5 + 0.5) * w,
               py: (-v.y * 0.5 + 0.5) * h,
               bw: it.el.offsetWidth || 150,
               bh: it.el.offsetHeight || 74 };
    });
    shot.forEach(s => {
      s.it.dot.setAttribute('cx', s.px.toFixed(1));
      s.it.dot.setAttribute('cy', s.py.toFixed(1));
    });

    const GAP = 7;
    [-1, 1].forEach(side => {
      const lane = shot.filter(s => s.it.side === side)
                       .sort((a, b) => a.py - b.py);
      if (!lane.length) return;

      // Forward pass: each panel sits at its anchor's height unless the one
      // above already claimed that space.
      let cur = 6;
      lane.forEach(s => {
        s.ly = Math.max(cur, s.py - s.bh / 2);
        cur = s.ly + s.bh + GAP;
      });
      // Backward pass: if the stack ran off the bottom, pull it back up and
      // let that propagate. Clamping each panel independently instead is what
      // produced overlaps, since a panel forced up landed on its neighbour.
      let lim = h - 6;
      for (let i = lane.length - 1; i >= 0; i--) {
        if (lane[i].ly + lane[i].bh > lim) lane[i].ly = lim - lane[i].bh;
        lim = lane[i].ly - GAP;
      }
      // Only if the lane is genuinely taller than the panel: pack from the
      // top and accept that the last one is clipped.
      if (lane[0].ly < 6) {
        let c = 6;
        lane.forEach(s => { s.ly = c; c += s.bh + GAP; });
      }

      lane.forEach(s => {
        const lx = side < 0 ? 10 : w - s.bw - 10;
        s.it.el.style.transform =
          `translate(${lx.toFixed(1)}px,${s.ly.toFixed(1)}px)`;

        const ex = side < 0 ? lx + s.bw : lx;      // elbow leaves the label
        const ey = s.ly + s.bh - 10;                // along its lower edge
        const kx = ex + (side < 0 ? 24 : -24);      // short horizontal run
        s.it.line.setAttribute('points',
          `${ex.toFixed(1)},${ey.toFixed(1)} ${kx.toFixed(1)},${ey.toFixed(1)} ` +
          `${s.px.toFixed(1)},${s.py.toFixed(1)}`);
      });
    });
  }

  clear() {
    this.items.forEach(i => { i.el.remove(); i.line.remove(); i.dot.remove(); });
    this.items = [];
    this.layer.classList.remove('on');
  }
}

/* --------------------------------------------------------------- ENGINE */
export class Engine3D {
  constructor(host, opts = {}) {
    this.host = host;
    this.compact = !!opts.compact;
    host.style.position = 'relative';
    if (this.compact) host.classList.add('e3d-compact');

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
    this.camera.position.set(-3.0, 3.6, 16.5);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,
                                     opts.compact ? 1.35 : 2));
    this.renderer.setClearColor(0x000000, 0);
    host.appendChild(this.renderer.domElement);
    Object.assign(this.renderer.domElement.style,
      { display: 'block', width: '100%', height: '100%', cursor: 'grab',
        position: 'relative', zIndex: '1' });

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.enablePan = false;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 30;
    this.controls.maxPolarAngle = Math.PI * 0.88;

    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.stages = {};
    STAGES.forEach(st => {
      const g = buildStage(st);
      this.stages[st.id] = g;
      this.root.add(g);
    });

    this._buildHousing();

    this._composer();
    this.callouts = new Callouts(host);
    this.selected = null;
    this.sensors = [];
    this.onSelect = () => {};

    this.ray = new THREE.Raycaster();
    this.ptr = new THREE.Vector2();
    this._bind();
    this._resize();
    this._loop();
  }

  /* Everything that is not a stage: the nacelle and its cut-open cowl, the
   * bypass duct, the two concentric spools and the accessory gearbox. Held
   * apart from buildStage so that highlighting a stage never dims the frame
   * the viewer needs to keep their bearings. */
  _buildHousing() {
    const r = this.root;

    /* Cowl and duct wall are sampled from smooth functions rather than listed
     * as a handful of corner points: with only six points the edge pass draws
     * the profile polyline itself and the nacelle reads as a faceted box. */
    const sample = (x0, x1, n, f) => {
      const out = [];
      for (let i = 0; i <= n; i++) {
        const t = i / n;
        out.push([ax(x0 + (x1 - x0) * t), f(t)]);
      }
      return out;
    };

    // outer cowl: rounded inlet lip, maximum diameter just aft of it, boat tail
    const LIP = 0.13;
    const cowl = sample(-2, 74, 16, t => t < LIP
      ? 1.40 + 0.54 * Math.sin((t / LIP) * Math.PI / 2)
      : 1.94 - 0.58 * Math.pow((t - LIP) / (1 - LIP), 1.7));
    shell(r, null, cowl, { color: CYAN, opacity: 0.34, seg: 60 });
    shellGrid(r, null, cowl, { hoops: 8, meridians: 22, opacity: 0.16 });

    // inner wall of the bypass duct, converging on the cowl at the bypass
    // nozzle so the two close to a thin trailing edge rather than a step
    const duct = sample(-1.6, 74, 14, t => t < LIP
      ? 1.30 + 0.22 * Math.sin((t / LIP) * Math.PI / 2)
      : 1.52 - 0.20 * Math.pow((t - LIP) / (1 - LIP), 1.3));
    shell(r, null, duct, { color: CYAN_DIM, opacity: 0.32, seg: 48 });

    // the cut faces themselves, so the wedge reads as a slice and not a gap
    const cutFace = [];
    const outerAt = x => {                    // cowl radius at an axial station
      if (x <= cowl[0][0]) return cowl[0][1];
      for (let i = 0; i < cowl.length - 1; i++) {
        if (x <= cowl[i + 1][0]) {
          const f = (x - cowl[i][0]) / (cowl[i + 1][0] - cowl[i][0]);
          return cowl[i][1] + (cowl[i + 1][1] - cowl[i][1]) * f;
        }
      }
      return cowl[cowl.length - 1][1];
    };
    for (const phi of [CUT_START, CUT_START + CUT_SWEEP]) {
      const [uy, uz] = onShell(1, phi);       // unit vector along the cut plane
      for (let i = 0; i < cowl.length - 1; i++)
        cutFace.push(cowl[i][0], cowl[i][1] * uy, cowl[i][1] * uz,
                     cowl[i + 1][0], cowl[i + 1][1] * uy, cowl[i + 1][1] * uz);
      // hatch the annulus between duct wall and cowl, so the slice reads as
      // material that has been cut through rather than an empty outline
      for (let i = 0; i < duct.length; i++) {
        const ro = outerAt(duct[i][0]);
        cutFace.push(duct[i][0], duct[i][1] * uy, duct[i][1] * uz,
                     duct[i][0], ro * uy, ro * uz);
      }
    }
    r.add(lineSeg(cutFace, null, { color: CYAN, opacity: 0.5 }));

    // bypass duct struts, tying the core to the fan case
    stringers(r, null, ax(30), ax(30), 1.06, 1.42, 12,
              { color: CYAN_DIM, opacity: 0.3 });

    // spools: a slim low-pressure shaft the full length, a fatter
    // high-pressure drum from the HPC to the HPT running around it
    shell(r, null, [[ax(3), 0.10], [ax(96), 0.10]],
          { color: SHAFT, opacity: 0.6, seg: 20, cut: false });
    shell(r, null, [[ax(40), 0.24], [ax(52), 0.26], [ax(70), 0.24]],
          { color: SHAFT, opacity: 0.45, seg: 24 });
    for (let i = 0; i < 12; i++)
      ring(r, null, ax(6 + i * 7.6), 0.10, 14,
           { color: SHAFT, opacity: 0.35 });

    // accessory gearbox, slung under the core, with its radial drive
    const gx = ax(30), gy = -1.24;
    const box = new THREE.BoxGeometry(1.5, 0.44, 0.62);
    const bl = edges(box, { color: CYAN_DIM, opacity: 0.45 });
    bl.position.set(gx, gy, 0);
    r.add(bl);
    r.add(lineSeg([gx - 0.1, gy + 0.22, 0, gx - 0.34, -0.42, 0,
                   gx + 0.1, gy + 0.22, 0, gx - 0.34, -0.42, 0],
                  null, { color: CYAN_DIM, opacity: 0.4 }));
  }

  _composer() {
    const w = this.host.clientWidth || 900, h = this.host.clientHeight || 430;
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    // The CAD-level geometry puts an order of magnitude more line into the
    // frame than the old schematic did, and bloom accumulates per fragment.
    // Strength is therefore low and the threshold high: only the brightest
    // lines glow, so dense blade rows stay readable instead of blowing out.
    this.bloom = new UnrealBloomPass(new THREE.Vector2(w, h),
      this.compact ? 0.24 : 0.30, this.compact ? 0.48 : 0.55, 0.62);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
  }

  _bind() {
    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', () => { el.style.cursor = 'grabbing'; });
    el.addEventListener('pointerup', () => { el.style.cursor = 'grab'; });
    el.addEventListener('pointermove', e => {
      el.style.cursor = this._pick(e) ? 'pointer' : 'grab';
    });
    el.addEventListener('click', e => {
      const hit = this._pick(e);
      this.select(hit && hit !== this.selected ? hit : null);
    });
    this._ro = new ResizeObserver(() => this._resize());
    this._ro.observe(this.host);
  }

  _pick(e) {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.ptr.x = ((e.clientX - r.left) / r.width) * 2 - 1;
    this.ptr.y = -((e.clientY - r.top) / r.height) * 2 + 1;
    this.ray.setFromCamera(this.ptr, this.camera);
    const hits = this.ray.intersectObjects(this.root.children, true);
    for (const h of hits) if (h.object.userData.stage) return h.object.userData.stage;
    return null;
  }

  _resize() {
    const w = this.host.clientWidth || 900;
    const h = this.host.clientHeight || 430;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.composer?.setSize(w, h);
  }

  /* dimming here means dropping line opacity and glow, not desaturating */
  _applyHighlight() {
    STAGES.forEach(st => {
      const dim = this.selected && this.selected !== st.id;
      const on = this.selected === st.id;
      this.stages[st.id].traverse(o => {
        if (!o.material || o.userData.pickOnly) return;
        if (o.userData.baseOpacity === undefined)
          o.userData.baseOpacity = o.material.opacity;
        o.material.opacity = Math.min(1, o.userData.baseOpacity *
          (dim ? 0.14 : on ? 1.05 : 0.9));
        if (on && o.material.color) o.material.color.setHex(
          o.userData.flame ? 0xFFC98A : 0x4BF0EA);
        else if (o.userData.baseColor !== undefined)
          o.material.color.setHex(o.userData.baseColor);
        else if (o.material.color)
          o.userData.baseColor = o.material.color.getHex();
      });
    });
  }

  select(stageId) {
    this.selected = stageId;
    this._applyHighlight();
    if (!stageId) {
      this.callouts.clear();
      this.focus(null);
    } else {
      const list = this.sensors.filter(s => s.stage === stageId);
      const maxInf = Math.max(...this.sensors.map(s => Math.abs(s.influence)),
                              1e-6);
      // cap by how many panels a lane can hold at this size, not by taste:
      // the panels are ~120 px tall and split two lanes
      this.callouts.build(list, maxInf, this.compact ? 4 : 6);
      this.focus(stageId);
    }
    this.onSelect(stageId, this.sensors.filter(s => s.stage === stageId));
  }

  focus(stageId) {
    const st = STAGES.find(s => s.id === stageId);
    const target = st ? new THREE.Vector3(ax((st.x0 + st.x1) / 2), 0, 0)
                      : new THREE.Vector3(0, 0, 0);
    // compact panels are a third of the width, so pull in to keep the engine
    // filling the frame instead of floating in the middle of it
    const dist = (st ? 15.4 : 18.5) * (this.compact ? 0.82 : 1);
    let dir = this.camera.position.clone()
      .sub(this.controls.target).normalize();
    if (st) {
      // ease toward a three-quarter view so the engine foreshortens and the
      // callout gutters on either side stay clear of the silhouette
      const want = new THREE.Vector3(0.34, 0.36, 0.87).normalize();
      dir = dir.lerp(want, 0.55).normalize();
    }
    this._tween = {
      t: 0, dur: 380,
      fromT: this.controls.target.clone(), toT: target,
      fromP: this.camera.position.clone(),
      toP: target.clone().add(dir.multiplyScalar(dist)),
      last: performance.now(),
    };
  }

  load(data) {
    this.sensors = (data.sensors || []).map(s => ({
      ...s, stage: stageForX(s.x) }));
    this.selected = null;
    this.callouts.clear();
    this._applyHighlight();
    const flame = this.stages.COMBUSTOR.children.find(c => c.userData.flame);
    if (flame) flame.material.opacity = 0.14 + (1 - (data.health ?? 1)) * 0.4;
    this.focus(null);
  }

  _loop() {
    const tick = () => {
      this._raf = requestAnimationFrame(tick);
      const now = performance.now();
      if (this._tween) {
        const tw = this._tween;
        tw.t += now - tw.last; tw.last = now;
        const k = Math.min(1, tw.t / tw.dur);
        const e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
        this.controls.target.lerpVectors(tw.fromT, tw.toT, e);
        this.camera.position.lerpVectors(tw.fromP, tw.toP, e);
        if (k >= 1) this._tween = null;
      }
      if (!this.selected) this.root.rotation.y += 0.0015;
      this.controls.update();
      this.composer.render();
      this.callouts.update(this.camera, this.host.clientWidth,
                           this.host.clientHeight);
    };
    tick();
  }

  dispose() {
    cancelAnimationFrame(this._raf);
    this._ro.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
