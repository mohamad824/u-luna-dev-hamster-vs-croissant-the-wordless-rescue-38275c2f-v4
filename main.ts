import { mkdirSync, writeFileSync } from "fs";
import { deflateSync } from "zlib";

const W = 1024, H = 1024;
const buf = new Float32Array(W * H * 4);

type C = [number, number, number];

const idx = (x: number, y: number) => (y * W + x) << 2;
const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

function blend(x: number, y: number, r: number, g: number, b: number, a: number) {
  x |= 0; y |= 0;
  if (x < 0 || y < 0 || x >= W || y >= H) return;
  const A = clamp(a / 255, 0, 1);
  if (A <= 0) return;
  const i = idx(x, y);
  buf[i] = buf[i] * (1 - A) + r * A;
  buf[i + 1] = buf[i + 1] * (1 - A) + g * A;
  buf[i + 2] = buf[i + 2] * (1 - A) + b * A;
  buf[i + 3] = 255;
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function ellipse(cx: number, cy: number, rx: number, ry: number, angle: number, c: C, a: number = 255) {
  const R = Math.hypot(rx, ry) + 2;
  const x0 = Math.max(0, Math.floor(cx - R)), x1 = Math.min(W - 1, Math.ceil(cx + R));
  const y0 = Math.max(0, Math.floor(cy - R)), y1 = Math.min(H - 1, Math.ceil(cy + R));
  const ca = Math.cos(angle), sa = Math.sin(angle);
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx, dy = y - cy;
      const lx = dx * ca + dy * sa;
      const ly = -dx * sa + dy * ca;
      const q = (lx * lx) / (rx * rx) + (ly * ly) / (ry * ry);
      let cov: number;
      if (q < 0.92) cov = 1;
      else if (q > 1.08) cov = 0;
      else { const t = (q - 0.92) / 0.16; cov = 1 - t * t * (3 - 2 * t); }
      if (cov > 0) blend(x, y, c[0], c[1], c[2], a * cov);
    }
  }
}

function disc(cx: number, cy: number, r: number, c: C, a: number = 255) {
  ellipse(cx, cy, r, r, 0, c, a);
}

function rect(x: number, y: number, w: number, h: number, c: C, a: number = 255) {
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(W, Math.ceil(x + w)), y1 = Math.min(H, Math.ceil(y + h));
  for (let py = y0; py < y1; py++) {
    for (let px = x0; px < x1; px++) {
      const left = px - x, right = x + w - px, top = py - y, bottom = y + h - py;
      const ox = Math.max(0, -left, -right);
      const oy = Math.max(0, -top, -bottom);
      const d = Math.hypot(ox, oy);
      const cov = 1 - smoothstep(0, 1.5, d);
      if (cov > 0) blend(px, py, c[0], c[1], c[2], a * cov);
    }
  }
}

function rectGrad(x: number, y: number, w: number, h: number, c1: C, c2: C) {
  const x0 = Math.max(0, Math.floor(x)), y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(W, Math.ceil(x + w)), y1 = Math.min(H, Math.ceil(y + h));
  for (let py = y0; py < y1; py++) {
    for (let px = x0; px < x1; px++) {
      const left = px - x, right = x + w - px, top = py - y, bottom = y + h - py;
      const ox = Math.max(0, -left, -right);
      const oy = Math.max(0, -top, -bottom);
      const d = Math.hypot(ox, oy);
      const cov = 1 - smoothstep(0, 1.5, d);
      if (cov <= 0) continue;
      const t = clamp((py - y) / h, 0, 1);
      blend(px, py, lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t), 255 * cov);
    }
  }
}

function line(x0: number, y0: number, x1: number, y1: number, w: number, c: C, a: number = 255) {
  const dx = x1 - x0, dy = y1 - y0;
  const L = Math.hypot(dx, dy);
  if (L < 0.001) { disc(x0, y0, w / 2, c, a); return; }
  const x0b = Math.max(0, Math.floor(Math.min(x0, x1) - w - 1));
  const x1b = Math.min(W - 1, Math.ceil(Math.max(x0, x1) + w + 1));
  const y0b = Math.max(0, Math.floor(Math.min(y0, y1) - w - 1));
  const y1b = Math.min(H - 1, Math.ceil(Math.max(y0, y1) + w + 1));
  for (let py = y0b; py <= y1b; py++) {
    for (let px = x0b; px <= x1b; px++) {
      let t = ((px - x0) * dx + (py - y0) * dy) / (L * L);
      t = clamp(t, 0, 1);
      const cxp = x0 + dx * t, cyp = y0 + dy * t;
      const d = Math.hypot(px - cxp, py - cyp) - w / 2;
      const cov = 1 - smoothstep(0, 1.2, d);
      if (cov > 0) blend(px, py, c[0], c[1], c[2], a * cov);
    }
  }
}

function polyLine(pts: Array<[number, number]>, w: number, c: C, a: number = 255) {
  for (let i = 0; i < pts.length - 1; i++) line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], w, c, a);
}

function glow(cx: number, cy: number, rx: number, ry: number, c: C, strength: number) {
  const R = Math.max(rx, ry) + 2;
  const x0 = Math.max(0, Math.floor(cx - R)), x1 = Math.min(W - 1, Math.ceil(cx + R));
  const y0 = Math.max(0, Math.floor(cy - R)), y1 = Math.min(H - 1, Math.ceil(cy + R));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = (x - cx) / rx, dy = (y - cy) / ry;
      const q = dx * dx + dy * dy;
      if (q >= 1) continue;
      blend(x, y, c[0], c[1], c[2], strength * (1 - q));
    }
  }
}

function texture(cx: number, cy: number, rx: number, ry: number, angle: number, n: number, seed: number, c1: C, c2: C, lenMax: number) {
  const rnd = mulberry32(seed);
  const ca = Math.cos(angle), sa = Math.sin(angle);
  for (let i = 0; i < n; i++) {
    const a = rnd() * Math.PI * 2;
    const rr = Math.sqrt(rnd()) * 0.9;
    const lx = Math.cos(a) * rr * rx, ly = Math.sin(a) * rr * ry;
    const wx = cx + lx * ca - ly * sa;
    const wy = cy + lx * sa + ly * ca;
    const ang = angle + (rnd() - 0.5) * 1.5;
    const len = 3 + rnd() * lenMax;
    const c = rnd() < 0.5 ? c1 : c2;
    line(wx - Math.cos(ang) * len / 2, wy - Math.sin(ang) * len / 2, wx + Math.cos(ang) * len / 2, wy + Math.sin(ang) * len / 2, 1.5, c, 120);
  }
}

function pawPrint(cx: number, cy: number, rot: number, a: number = 185) {
  const c = Math.cos(rot), s = Math.sin(rot);
  const T = (x: number, y: number): [number, number] => [cx + x * c - y * s, cy + x * s + y * c];
  let p = T(0, 0);
  ellipse(p[0], p[1], 14, 9, rot, [204, 188, 162], a);
  const toes: Array<[number, number]> = [[-12, -9], [0, -12], [12, -9], [-8, 5], [8, 5]];
  for (const t of toes) {
    p = T(t[0], t[1]);
    disc(p[0], p[1], 5.2, [204, 188, 162], a);
  }
}

for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    let r: number, g: number, b: number;
    if (y < 640) { const t = y / 640; r = lerp(253, 238, t); g = lerp(246, 219, t); b = lerp(231, 191, t); }
    else if (y < 880) { const t = (y - 640) / 240; r = lerp(208, 188, t); g = lerp(166, 142, t); b = lerp(122, 98, t); }
    else { const t = (y - 880) / 144; r = lerp(152, 114, t); g = lerp(112, 84, t); b = lerp(82, 60, t); }
    const i = idx(x, y);
    buf[i] = r; buf[i + 1] = g; buf[i + 2] = b; buf[i + 3] = 255;
  }
}

for (let y = 0; y < 640; y++) {
  for (let x = 0; x < W; x++) {
    const d = Math.hypot(x - 250, y - 300);
    const k = Math.max(0, 1 - d / 430);
    const add = 30 * k * k;
    const i = idx(x, y);
    buf[i] = Math.min(255, buf[i] + add);
    buf[i + 1] = Math.min(255, buf[i + 1] + add * 0.86);
    buf[i + 2] = Math.min(255, buf[i + 2] + add * 0.45);
  }
}

rect(80, 60, 330, 480, [122, 94, 72]);
rectGrad(100, 80, 290, 440, [186, 214, 235], [236, 240, 226]);
glow(215, 205, 130, 130, [255, 244, 200], 90);
disc(215, 205, 54, [255, 246, 205]);
disc(215, 205, 43, [255, 250, 226]);
rect(232, 80, 28, 440, [122, 94, 72]);
rect(100, 282, 290, 26, [122, 94, 72]);
rect(86, 66, 12, 468, [150, 120, 94]);
rect(66, 540, 358, 28, [170, 138, 108]);
rect(66, 540, 358, 8, [200, 170, 140]);
line(100, 80, 390, 80, 8, [90, 70, 55], 130);
line(100, 520, 390, 520, 8, [90, 70, 55], 130);
line(100, 80, 100, 520, 8, [90, 70, 55], 130);
line(390, 80, 390, 520, 8, [90, 70, 55], 130);

line(390, 240, 1024, 380, 120, [255, 240, 200], 14);
line(390, 300, 1024, 470, 90, [255, 238, 198], 12);
line(390, 360, 1024, 560, 70, [255, 240, 210], 10);
line(390, 180, 1024, 300, 60, [255, 242, 210], 12);

const rnd = mulberry32(777);
for (let i = 0; i < 110; i++) {
  const y = 642 + Math.pow(rnd(), 0.7) * 232;
  const x0 = -30 + rnd() * 80;
  const amp = 4 + rnd() * 14;
  const freq = 0.004 + rnd() * 0.012;
  const pts: Array<[number, number]> = [];
  for (let x = x0; x < 1050; x += 40) pts.push([x, y + Math.sin(x * freq + i) * amp]);
  polyLine(pts, 1.5 + rnd() * 2, rnd() < 0.5 ? [150, 112, 82] : [228, 194, 158], 40);
}
for (let i = 0; i < 70; i++) {
  const y = 882 + Math.pow(rnd(), 0.7) * 136;
  const x0 = -30 + rnd() * 80;
  const amp = 3 + rnd() * 10;
  const freq = 0.005 + rnd() * 0.012;
  const pts: Array<[number, number]> = [];
  for (let x = x0; x < 1050; x += 40) pts.push([x, y + Math.sin(x * freq + i) * amp]);
  polyLine(pts, 1.5 + rnd() * 2, [112, 84, 62], 45);
}
rect(0, 638, 1024, 10, [228, 198, 162], 200);
rect(0, 870, 1024, 14, [120, 90, 65], 130);

glow(660, 800, 430, 150, [246, 240, 224], 150);
glow(420, 820, 260, 120, [248, 242, 228], 110);
const frnd = mulberry32(4242);
for (let i = 0; i < 3500; i++) {
  const x = frnd() * 1024;
  const y = 660 + frnd() * 230;
  const a = 30 + frnd() * 110;
  const r = 0.6 + frnd() * 1.8;
  const c = frnd() < 0.5 ? [255, 252, 244] : [225, 218, 202];
  disc(x, y, r, c, a);
}

glow(145, 880, 100, 24, [35, 25, 20], 80);
ellipse(150, 770, 74, 120, 0, [196, 222, 238]);
rect(86, 690, 128, 190, [196, 222, 238]);
ellipse(150, 692, 74, 20, 0, [160, 192, 214]);
rect(102, 720, 96, 160, [198, 48, 72]);
ellipse(150, 800, 62, 95, 0, [198, 48, 72]);
ellipse(140, 742, 48, 26, 0, [226, 96, 112]);
rect(78, 612, 144, 34, [150, 152, 170]);
rect(86, 600, 128, 22, [182, 184, 200]);
rect(90, 606, 120, 6, [210, 212, 224]);
rect(112, 736, 92, 80, [246, 236, 214]);
disc(158, 774, 24, [204, 62, 84]);
disc(158, 774, 16, [232, 110, 128]);
rect(104, 660, 14, 190, [255, 255, 255], 70);
rect(196, 700, 10, 150, [255, 255, 255], 45);

glow(950, 880, 90, 24, [35, 25, 20], 80);
rect(880, 700, 108, 180, [238, 238, 244]);
ellipse(934, 872, 62, 30, 0, [238, 238, 244]);
rect(880, 690, 108, 26, [248, 248, 252]);
ellipse(934, 692, 54, 14, 0, [250, 250, 254]);
ellipse(934, 694, 44, 10, 0, [86, 52, 36]);
rect(880, 762, 108, 18, [196, 80, 90]);
for (let a = -1.15; a <= 1.15; a += 0.06) {
  disc(992 + Math.cos(a) * 26, 770 + Math.sin(a) * 56, 12, [190, 190, 198]);
  disc(992 + Math.cos(a) * 26, 770 + Math.sin(a) * 56, 9, [240, 240, 246]);
}
line(910, 660, 900, 610, 10, [220, 220, 225], 50);
line(934, 650, 940, 590, 12, [225, 225, 230], 55);
line(958, 660, 970, 605, 9, [220, 220, 225], 45);

const printSpots: Array<[number, number, number]> = [
  [960, 866, -0.2], [905, 870, 0.15], [850, 866, -0.1], [795, 872, 0.25],
  [740, 868, -0.15], [685, 874, 0.1], [630, 870, -0.2], [575, 876, 0.2],
  [520, 872, -0.1], [465, 878, 0.15],
];
for (const p of printSpots) pawPrint(p[0], p[1], p[2], 175);

const crumbs: Array<[number, number, number]> = [
  [560, 800, 5], [585, 822, 4], [610, 838, 6], [640, 848, 3], [670, 856, 5],
  [700, 850, 4], [730, 860, 6], [760, 862, 3], [800, 860, 5], [840, 858, 4],
  [880, 862, 6], [920, 860, 4], [960, 862, 5],
  [520, 842, 4], [500, 852, 3], [480, 862, 5], [460, 872, 4],
  [600, 872, 3], [650, 874, 4], [700, 876, 3], [750, 874, 5],
  [430, 862, 3], [410, 872, 4],
  [900, 840, 3], [940, 850, 4], [980, 858, 3],
  [540, 780, 3], [560, 795, 4],
];
const crumbCols: C[] = [[204, 152, 84], [222, 176, 104], [184, 132, 72], [236, 196, 128]];
for (const c of crumbs) disc(c[0], c[1], c[2], crumbCols[(c[0] + c[1] * 3) % crumbCols.length], 240);

const rot = -0.18;
const tcx = 770, tcy = 740;
const ccos = Math.cos(rot), ssin = Math.sin(rot);
const TR = (x: number, y: number): [number, number] => [tcx + x * ccos - y * ssin, tcy + x * ssin + y * ccos];

const HL = 225;
const bandN = 260;
for (let i = 0; i <= bandN; i++) {
  const t = i / bandN;
  const x = -HL + 2 * HL * t;
  const y = -0.0016 * x * x;
  const hw = 14 + 110 * Math.pow(Math.sin(Math.PI * t), 0.55);
  const p = TR(x, y);
  disc(p[0], p[1], hw, [214, 152, 62]);
}
const segN = 26;
for (let j = 0; j < segN; j++) {
  const t = (j + 0.5) / segN;
  const x = -HL + 2 * HL * t;
  const y = -0.0016 * x * x;
  const hw = 14 + 110 * Math.pow(Math.sin(Math.PI * t), 0.55);
  const dydx = -0.0032 * x;
  const tang = Math.atan2(dydx, 1);
  const off = -hw * 0.55;
  const p = TR(x, off);
  const c: C = j % 2 === 0 ? [240, 192, 108] : [214, 158, 74];
  if (j % 7 === 3) {
    const p2 = TR(x + hw * 0.18, off * 0.7);
    disc(p2[0], p2[1], hw * 0.34, [248, 210, 146]);
  }
  ellipse(p[0], p[1], hw * 0.62, hw * 0.42, rot + tang, c, 245);
}
for (let j = 0; j <= segN; j++) {
  const t = j / segN;
  const x = -HL + 2 * HL * t;
  const y = -0.0016 * x * x;
  const hw = 14 + 110 * Math.pow(Math.sin(Math.PI * t), 0.55);
  const dydx = -0.0032 * x;
  const tang = Math.atan2(dydx, 1);
  const nx = -Math.sin(tang), ny = Math.cos(tang);
  const a = TR(x - nx * hw * 0.98, y - ny * hw * 0.98);
  const b = TR(x + nx * hw * 0.98, y + ny * hw * 0.98);
  line(a[0], a[1], b[0], b[1], 3, [148, 98, 44], 200);
}
const frnd2 = mulberry32(9090);
for (let i = 0; i < 42; i++) {
  const t = frnd2();
  const x = -HL + 2 * HL * t;
  const y = -0.0016 * x * x;
  const hw = 14 + 110 * Math.pow(Math.sin(Math.PI * t), 0.55);
  const dydx = -0.0032 * x;
  const tang = Math.atan2(dydx, 1);
  const off = -hw * (0.62 + frnd2() * 0.2);
  const p = TR(x, off);
  const rx = hw * (0.12 + frnd2() * 0.16);
  const ry = hw * (0.08 + frnd2() * 0.12);
  ellipse(p[0], p[1], rx, ry, rot + tang, [255, 226, 168], 220);
}
for (let i = 0; i < 14; i++) {
  const t = frnd2();
  const x = -HL + 2 * HL * t;
  const y = -0.0016 * x * x;
  const hw = 14 + 110 * Math.pow(Math.sin(Math.PI * t), 0.55);
  const dydx = -0.0032 * x;
  const tang = Math.atan2(dydx, 1);
  const nx = -Math.sin(tang), ny = Math.cos(tang);
  const a = TR(x - nx * hw * 0.55, y - ny * hw * 0.55);
  const b = TR(x + nx * hw * 0.55, y + ny * hw * 0.55);
  line(a[0], a[1], b[0], b[1], 2, [170, 116, 54], 160);
}
glow(770, 872, 240, 26, [40, 30, 20], 90);

line(403, 645, 500, 682, 22, [120, 86, 56]);
line(403, 645, 500, 682, 14, [170, 128, 86]);
line(403, 645, 500, 682, 4, [214, 172, 132], 200);
line(500, 682, 585, 742, 22, [120, 86, 56]);
line(500, 682, 585, 742, 14, [170, 128, 86]);
line(500, 682, 585, 742, 4, [214, 172, 132], 200);
disc(403, 645, 12, [120, 86, 56]);
disc(403, 645, 8, [190, 148, 108]);
disc(588, 744, 14, [120, 86, 56]);
disc(588, 744, 9, [190, 148, 108]);

glow(340, 882, 170, 30, [35, 25, 20], 90);

line(250, 790, 225, 815, 30, [92, 62, 44]);
line(250, 790, 225, 815, 22, [204, 150, 100]);
disc(222, 822, 24, [92, 62, 44]);
disc(222, 822, 18, [214, 160, 112]);
disc(205, 838, 18, [92, 62, 44]);
disc(205, 838, 13, [214, 160, 112]);

line(285, 795, 270, 840, 30, [92, 62, 44]);
line(285, 795, 270, 840, 22, [204, 150, 100]);
disc(266, 868, 24, [92, 62, 44]);
disc(266, 868, 18, [238, 198, 158]);
line(345, 805, 365, 845, 30, [92, 62, 44]);
line(345, 805, 365, 845, 22, [204, 150, 100]);
disc(382, 872, 24, [92, 62, 44]);
disc(382, 872, 18, [238, 198, 158]);

line(430, 690, 470, 840, 32, [92, 62, 44]);
line(430, 690, 470, 840, 24, [204, 150, 100]);
disc(474, 850, 24, [92, 62, 44]);
disc(474, 850, 18, [240, 200, 160]);

ellipse(335, 715, 112, 79, -Math.PI / 4, [92, 62, 44]);
ellipse(335, 715, 105, 72, -Math.PI / 4, [204, 150, 100]);
texture(335, 715, 100, 68, -Math.PI / 4, 220, 5150, [188, 136, 92], [226, 178, 132], 16);
ellipse(355, 745, 72, 42, -Math.PI / 4, [240, 214, 182], 255);
texture(355, 745, 66, 36, -Math.PI / 4, 90, 5151, [226, 196, 166], [246, 222, 194], 12);

disc(415, 540, 42, [92, 62, 44]);
disc(415, 540, 34, [206, 150, 100]);
disc(415, 540, 21, [232, 160, 150]);
disc(525, 548, 42, [92, 62, 44]);
disc(525, 548, 34, [206, 150, 100]);
disc(525, 548, 21, [232, 160, 150]);

ellipse(465, 610, 85, 83, 0, [92, 62, 44]);
ellipse(465, 610, 78, 76, 0, [214, 160, 110]);
texture(465, 610, 74, 72, 0, 150, 6150, [192, 140, 96], [228, 182, 136], 14);
ellipse(492, 646, 44, 40, 0, [244, 216, 182], 255);
ellipse(432, 652, 38, 34, 0, [236, 206, 172], 255);
ellipse(514, 642, 42, 34, 0, [248, 226, 200], 255);
ellipse(465, 610, 70, 66, 0, [222, 172, 126], 160);
texture(465, 610, 66, 62, 0, 80, 6151, [206, 158, 112], [236, 192, 152], 12);

line(498, 596, 502, 592, 8, [92, 62, 44], 230);
line(530, 610, 534, 604, 8, [92, 62, 44], 230);
disc(500, 600, 15, [48, 34, 28]);
disc(534, 612, 16, [48, 34, 28]);
disc(503, 596, 5, [255, 255, 255]);
disc(537, 608, 5, [255, 255, 255]);
disc(549, 638, 13, [120, 62, 58]);
disc(551, 635, 4, [180, 110, 100]);
line(549, 650, 549, 658, 4, [92, 62, 44]);
line(549, 658, 536, 666, 4, [92, 62, 44]);
line(549, 658, 562, 666, 4, [92, 62, 44]);

line(558, 628, 686, 612, 2.5, [246, 240, 230], 240);
line(558, 640, 700, 642, 2.5, [246, 240, 230], 240);
line(558, 652, 688, 672, 2.5, [246, 240, 230], 240);
line(558, 628, 686, 612, 6, [150, 115, 90], 70);
line(558, 640, 700, 642, 6, [150, 115, 90], 70);
line(558, 652, 688, 672, 6, [150, 115, 90], 70);
line(438, 632, 362, 620, 2.5, [246, 240, 230], 220);
line(438, 644, 356, 648, 2.5, [246, 240, 230], 220);
line(438, 632, 362, 620, 6, [150, 115, 90], 60);
line(438, 644, 356, 648, 6, [150, 115, 90], 60);

line(313, 735, 403, 645, 24, [120, 86, 56]);
line(313, 735, 403, 645, 16, [176, 132, 92]);
line(318, 731, 398, 651, 4, [214, 174, 136], 200);
disc(403, 645, 14, [120, 86, 56]);
disc(403, 645, 9, [214, 174, 136]);

line(455, 690, 520, 730, 30, [92, 62, 44]);
line(455, 690, 520, 730, 22, [204, 150, 100]);
line(520, 730, 585, 748, 30, [92, 62, 44]);
line(520, 730, 585, 748, 22, [204, 150, 100]);
ellipse(590, 752, 26, 19, 0, [92, 62, 44]);
ellipse(590, 752, 21, 14, 0, [240, 200, 160]);
line(580, 746, 600, 746, 2, [180, 140, 110], 200);
line(580, 756, 600, 756, 2, [180, 140, 110], 200);

line(330, 760, 330, 700, 0, [0, 0, 0], 0);
texture(335, 715, 100, 68, -Math.PI / 4, 60, 7777, [226, 180, 134], [244, 204, 164], 10);
texture(465, 610, 74, 72, 0, 50, 8888, [236, 192, 152], [250, 220, 188], 10);

for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const i = idx(x, y);
    buf[i + 3] = 255;
  }
}

function crc32(data: Uint8Array): number {
  let crc = 0xFFFFFFFF;
  const table: number[] = [];
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    table[n] = c;
  }
  for (let i = 0; i < data.length; i++) crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >>> 8);
  return (crc ^ 0xFFFFFFFF) >>> 0;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  const t = new Uint8Array(4 + data.length);
  for (let i = 0; i < 4; i++) t[i] = type.charCodeAt(i);
  t.set(data, 4);
  dv.setUint32(8 + data.length, crc32(t));
  return out;
}

const ihdr = new Uint8Array(13);
const dv = new DataView(ihdr.buffer);
dv.setUint32(0, W); dv.setUint32(4, H);
ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;

const raw = new Uint8Array(H * (1 + W * 4));
for (let y = 0; y < H; y++) {
  raw[y * (1 + W * 4)] = 0;
  for (let x = 0; x < W; x++) {
    const si = idx(x, y);
    const di = y * (1 + W * 4) + 1 + x * 4;
    raw[di] = Math.round(buf[si]);
    raw[di + 1] = Math.round(buf[si + 1]);
    raw[di + 2] = Math.round(buf[si + 2]);
    raw[di + 3] = 255;
  }
}
const compressed = deflateSync(raw, { level: 9 });

const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const ihdrChunk = chunk("IHDR", ihdr);
const idatChunk = chunk("IDAT", compressed);
const iendChunk = chunk("IEND", new Uint8Array(0));

const total = signature.length + ihdrChunk.length + idatChunk.length + iendChunk.length;
const png = new Uint8Array(total);
let off = 0;
png.set(signature, off); off += signature.length;
png.set(ihdrChunk, off); off += ihdrChunk.length;
png.set(idatChunk, off); off += idatChunk.length;
png.set(iendChunk, off); off += iendChunk.length;

mkdirSync("/output", { recursive: true });
writeFileSync("/output/entry.png", png);
console.log("done", png.length);
