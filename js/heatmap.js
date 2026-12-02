// Scientific colour maps and the legend. Colour stops approximate matplotlib's
// 'viridis' (sequential) and 'BrBG' (diverging: brown = erosion, teal = deposition).

const VIRIDIS = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
  [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]];
const BRBG = [[84, 48, 5], [140, 81, 10], [191, 129, 45], [223, 194, 125], [246, 232, 195],
  [245, 245, 245], [199, 234, 229], [128, 205, 193], [53, 151, 143], [1, 102, 94], [0, 60, 48]];
const RDBU = [[5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240],
  [247, 247, 247], [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31]];
const YLORRD = [[255, 255, 204], [255, 237, 160], [254, 217, 118], [254, 178, 76], [253, 141, 60],
  [252, 78, 42], [227, 26, 28], [189, 0, 38], [128, 0, 38]];
const RDYLGN = [[165, 0, 38], [215, 48, 39], [244, 109, 67], [253, 174, 97], [254, 224, 139],
  [255, 255, 191], [217, 239, 139], [166, 217, 106], [102, 189, 99], [26, 152, 80], [0, 104, 55]];
const MAGMA = [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
  [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]];

const WATER = [[51, 168, 173], [32, 130, 160], [18, 97, 140], [9, 66, 110], [5, 33, 69]];

export const MAPS = { water: WATER, viridis: VIRIDIS, brbg: BRBG, rdbu: RDBU, ylorrd: YLORRD, rdylgn: RDYLGN, magma: MAGMA };

/** Linear interpolation in a colour table; t in [0,1]. Writes r,g,b in [0,1] into out[o..o+2]. */
export function colorAt(map, t, out, o) {
  const s = MAPS[map];
  const x = Math.min(1, Math.max(0, t)) * (s.length - 1);
  const i = Math.min(s.length - 2, Math.floor(x));
  const f = x - i;
  out[o] = (s[i][0] + f * (s[i + 1][0] - s[i][0])) / 255;
  out[o + 1] = (s[i][1] + f * (s[i + 1][1] - s[i][1])) / 255;
  out[o + 2] = (s[i][2] + f * (s[i + 1][2] - s[i][2])) / 255;
}

export function drawLegend(canvas, map, vmin, vmax, title, note, labels) {
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  const tmp = [0, 0, 0];
  for (let x = 0; x < w; x++) {
    colorAt(map, x / (w - 1), tmp, 0);
    ctx.fillStyle = `rgb(${tmp[0] * 255 | 0},${tmp[1] * 255 | 0},${tmp[2] * 255 | 0})`;
    ctx.fillRect(x, 0, 1, h);
  }
  const fmt = (v) => {
    const a = Math.abs(v);
    const s = a >= 100 || a === 0 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toPrecision(2);
    return s.replace(/^-0$/, '0');
  };
  labels.min.textContent = fmt(vmin);
  labels.max.textContent = fmt(vmax);
  labels.title.textContent = title;
  labels.note.textContent = note || '';
}

/** Robust symmetric limit: 99th percentile of |values| (ignores NaN). */
export function symLimit(values, mask, fallback = 0.05) {
  const a = [];
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isFinite(v) && (!mask || mask[i])) a.push(Math.abs(v));
  }
  if (!a.length) return fallback;
  a.sort((p, q) => p - q);
  return Math.max(a[Math.floor(0.99 * (a.length - 1))], 1e-3);
}
