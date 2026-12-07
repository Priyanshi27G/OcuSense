import type { AdviceCard, QualityReport, ScreeningResult } from "../types/api";

interface HgbTree {
  f: number[];
  t: number[];
  l: number[];
  r: number[];
  leaf: number[];
  v: number[];
  m: number[];
}

interface CnnLayerMeta {
  in_ch: number;
  out_ch: number;
  pool2: boolean;
  w_offset: number;
  w_len: number;
  b_offset: number;
  b_len: number;
}

export interface MobileModelBundle {
  version: string;
  ensemble: { w_tab: number; w_cnn: number; cnn_input_size: number };
  conformal: { target_confidence: number; q90_half_width: number; locked_test_empirical_coverage?: number };
  metrics_summary: Record<string, unknown>;
  hgb: {
    feature_columns: string[];
    feature_baselines: Record<string, number>;
    imputer_medians: number[];
    baseline: number;
    trees: HgbTree[];
  };
  cnn: {
    input_size: number;
    total_floats: number;
    layers: CnnLayerMeta[];
    head: { in_features: number; w_offset: number; w_len: number; b_offset: number; b_len: number };
  };
  who_thresholds: Record<string, unknown>;
  diet_advice: Record<string, AdviceCard>;
}

let cachedBundle: MobileModelBundle | null = null;
let cachedWeights: Float32Array | null = null;

export async function loadMobileModelBundle(): Promise<{ bundle: MobileModelBundle; weights: Float32Array }> {
  if (cachedBundle && cachedWeights) {
    return { bundle: cachedBundle, weights: cachedWeights };
  }
  const [metaResp, binResp] = await Promise.all([
    fetch("/models/ocusense_mobile_bundle.json"),
    fetch("/models/cnn_weights.bin"),
  ]);
  if (!metaResp.ok || !binResp.ok) {
    throw new Error("Offline mobile model assets could not be loaded.");
  }
  cachedBundle = (await metaResp.json()) as MobileModelBundle;
  const buf = await binResp.arrayBuffer();
  cachedWeights = new Float32Array(buf);
  return { bundle: cachedBundle, weights: cachedWeights };
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode eye image."));
    img.src = src;
  });
}

function rgbPixelToLab(r8: number, g8: number, b8: number): [number, number, number] {
  let r = r8 / 255;
  let g = g8 / 255;
  let b = b8 / 255;
  r = r > 0.04045 ? Math.pow((r + 0.055) / 1.055, 2.4) : r / 12.92;
  g = g > 0.04045 ? Math.pow((g + 0.055) / 1.055, 2.4) : g / 12.92;
  b = b > 0.04045 ? Math.pow((b + 0.055) / 1.055, 2.4) : b / 12.92;

  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
  const z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;

  const eps = 216 / 24389;
  const kInv = 1 / (3 * (6 / 29) * (6 / 29));
  const off = 4 / 29;

  const fx = x > eps ? Math.cbrt(x) : x * kInv + off;
  const fy = y > eps ? Math.cbrt(y) : y * kInv + off;
  const fz = z > eps ? Math.cbrt(z) : z * kInv + off;

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function shadesOfGray(rgb: Uint8ClampedArray, w: number, h: number, p = 6): Uint8ClampedArray {
  const n = w * h;
  let sr = 0;
  let sg = 0;
  let sb = 0;
  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    sr += Math.pow(Math.max(rgb[idx], 1e-6), p);
    sg += Math.pow(Math.max(rgb[idx + 1], 1e-6), p);
    sb += Math.pow(Math.max(rgb[idx + 2], 1e-6), p);
  }
  const ir = Math.max(1e-6, Math.pow(sr / n, 1 / p));
  const ig = Math.max(1e-6, Math.pow(sg / n, 1 / p));
  const ib = Math.max(1e-6, Math.pow(sb / n, 1 / p));
  const avg = (ir + ig + ib) / 3;
  const kr = avg / ir;
  const kg = avg / ig;
  const kb = avg / ib;

  const out = new Uint8ClampedArray(n * 3);
  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    out[idx] = Math.min(255, Math.max(0, Math.round(rgb[idx] * kr)));
    out[idx + 1] = Math.min(255, Math.max(0, Math.round(rgb[idx + 1] * kg)));
    out[idx + 2] = Math.min(255, Math.max(0, Math.round(rgb[idx + 2] * kb)));
  }
  return out;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function segmentConjunctivaLocal(
  rgb: Uint8ClampedArray,
  alpha: Uint8ClampedArray,
  w: number,
  h: number,
  manualBbox?: [number, number, number, number]
): { mask: Uint8Array; bbox: [number, number, number, number]; coverage: number; confidence: number; method: string } {
  const n = w * h;
  const mask = new Uint8Array(n);

  if (manualBbox) {
    const [x1, y1, x2, y2] = manualBbox;
    const cx = 0.5 * (x1 + x2);
    const cy = 0.5 * (y1 + y2);
    const rx = Math.max(1, 0.5 * (x2 - x1));
    const ry = Math.max(1, 0.5 * (y2 - y1));
    let cnt = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = (x - cx) / rx;
        const dy = (y - cy) / ry;
        if (dx * dx + dy * dy <= 1) {
          mask[y * w + x] = 1;
          cnt++;
        }
      }
    }
    return { mask, bbox: manualBbox, coverage: cnt / n, confidence: 0.95, method: "manual" };
  }

  let alphaCount = 0;
  for (let i = 0; i < n; i++) {
    if (alpha[i] > 127) alphaCount++;
  }
  const alphaFrac = alphaCount / n;
  if (alphaFrac >= 0.03 && alphaFrac <= 0.92) {
    let xMin = w;
    let yMin = h;
    let xMax = 0;
    let yMax = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (alpha[i] > 127) {
          mask[i] = 1;
          if (x < xMin) xMin = x;
          if (y < yMin) yMin = y;
          if (x > xMax) xMax = x;
          if (y > yMax) yMax = y;
        }
      }
    }
    return {
      mask,
      bbox: [xMin, yMin, xMax + 1, yMax + 1],
      coverage: alphaFrac,
      confidence: 0.96,
      method: "alpha_foreground",
    };
  }

  // Anatomical spatial-prior CIELAB redness segmenter (fast on-device)
  const scores = new Float32Array(n);
  const aVals = new Float32Array(n);
  const priorScores: number[] = [];

  for (let y = 0; y < h; y++) {
    const yn = y / Math.max(1, h);
    for (let x = 0; x < w; x++) {
      const xn = x / Math.max(1, w);
      const i = y * w + x;
      const [, a] = rgbPixelToLab(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
      aVals[i] = a;
      const inPrior = yn >= 0.42 && yn <= 0.82 && xn >= 0.18 && xn <= 0.82;
      const gPrior = Math.exp(-(Math.pow((yn - 0.64) / 0.13, 2) + Math.pow((xn - 0.5) / 0.24, 2)));
      const sc = Math.max(a + 5, 0) * gPrior;
      scores[i] = sc;
      if (inPrior) priorScores.push(sc);
    }
  }
  priorScores.sort((a, b) => a - b);
  const thr = percentile(priorScores, 75);

  let cnt = 0;
  let xMin = w;
  let yMin = h;
  let xMax = 0;
  let yMax = 0;
  for (let y = 0; y < h; y++) {
    const yn = y / Math.max(1, h);
    for (let x = 0; x < w; x++) {
      const xn = x / Math.max(1, w);
      const i = y * w + x;
      if (yn >= 0.42 && yn <= 0.82 && xn >= 0.18 && xn <= 0.82 && scores[i] >= thr && aVals[i] > 2) {
        mask[i] = 1;
        cnt++;
        if (x < xMin) xMin = x;
        if (y < yMin) yMin = y;
        if (x > xMax) xMax = x;
        if (y > yMax) yMax = y;
      }
    }
  }

  const cov = cnt / n;
  if (cov >= 0.02 && cov <= 0.35) {
    return { mask, bbox: [xMin, yMin, xMax + 1, yMax + 1], coverage: cov, confidence: 0.84, method: "ondevice_roi" };
  }

  // Fallback anatomical ellipse
  const fb: [number, number, number, number] = [
    Math.round(0.24 * w),
    Math.round(0.54 * h),
    Math.round(0.76 * w),
    Math.round(0.76 * h),
  ];
  return segmentConjunctivaLocal(rgb, alpha, w, h, fb);
}

function assessQualityLocal(rgb: Uint8ClampedArray, mask: Uint8Array, w: number, h: number): QualityReport {
  const n = w * h;
  const reasons: string[] = [];
  const warnings: string[] = [];
  const minDim = Math.min(w, h);
  const maxDim = Math.max(w, h);
  const resolutionOk = minDim >= 40 && maxDim >= 150;
  if (!resolutionOk) reasons.push("Image resolution is too small — move closer to the eye");
  else if (minDim < 480) warnings.push("Cropped conjunctiva or compact resolution input");

  const lum = new Float64Array(n);
  let fgLumSum = 0;
  let fgCnt = 0;
  let glareCnt = 0;
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3];
    const g = rgb[i * 3 + 1];
    const b = rgb[i * 3 + 2];
    const yVal = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = yVal;
    if (mask[i]) {
      fgLumSum += yVal;
      fgCnt++;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      if (mx > 245 && mx - mn < 22) glareCnt++;
    }
  }

  const roiCoverage = fgCnt / n;
  const brightness = fgCnt > 0 ? fgLumSum / fgCnt : 0;
  const glareRatio = fgCnt > 0 ? glareCnt / fgCnt : 0;

  if (brightness < 40) reasons.push("Image is too dark — use natural daylight");
  else if (brightness > 232) reasons.push("Image is overexposed — turn off flash");
  if (glareRatio > 0.14) reasons.push("Excessive glare detected — turn off flash");
  if (roiCoverage < 0.015) reasons.push("Conjunctiva ROI not clearly visible — gently pull lower eyelid down");

  // 2D discrete Laplacian variance
  let lapSum = 0;
  let lapSq = 0;
  let lapCnt = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const v = -4 * lum[i] + lum[i - w] + lum[i + w] + lum[i - 1] + lum[i + 1];
      lapSum += v;
      lapSq += v * v;
      lapCnt++;
    }
  }
  const lapMean = lapCnt > 0 ? lapSum / lapCnt : 0;
  const blurScore = lapCnt > 0 ? Math.max(0, lapSq / lapCnt - lapMean * lapMean) : 0;
  if (blurScore < 18) reasons.push("Image is blurry — hold phone steady 10–15 cm from eyelid");

  return {
    passed: reasons.length === 0,
    blur_score: Number(blurScore.toFixed(2)),
    brightness_score: Number(brightness.toFixed(2)),
    glare_ratio: Number(glareRatio.toFixed(4)),
    roi_coverage: Number(roiCoverage.toFixed(4)),
    resolution_ok: resolutionOk,
    reasons,
    warnings,
  };
}

function extractFeaturesLocal(
  normRgb: Uint8ClampedArray,
  mask: Uint8Array,
  w: number,
  h: number,
  ageYears: number,
  sex: string
): Record<string, number> {
  const n = w * h;
  const rArr: number[] = [];
  const gArr: number[] = [];
  const bArr: number[] = [];
  const lArr: number[] = [];
  const aArr: number[] = [];
  const labBArr: number[] = [];
  const crArr: number[] = [];
  const cbArr: number[] = [];
  const sArr: number[] = [];
  const vArr: number[] = [];
  const eryArr: number[] = [];

  let hhrCnt = 0;
  let hhrHsvCnt = 0;
  const scleraBandA: number[] = [];
  const y0 = Math.floor(0.25 * h);
  const y1 = Math.floor(0.45 * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const r = normRgb[i * 3];
      const g = normRgb[i * 3 + 1];
      const b = normRgb[i * 3 + 2];
      const inBand = y >= y0 && y < y1;
      if (!mask[i] && !inBand) continue;

      const [L, A, B] = rgbPixelToLab(r, g, b);
      if (inBand) scleraBandA.push(A);
      if (!mask[i]) continue;

      rArr.push(r);
      gArr.push(g);
      bArr.push(b);
      lArr.push(L);
      aArr.push(A);
      labBArr.push(B);
      crArr.push(128 + 0.5 * r - 0.418688 * g - 0.081312 * b);
      cbArr.push(128 - 0.168736 * r - 0.331264 * g + 0.5 * b);
      eryArr.push(Math.log10((r + 1) / (g + 1)));

      const rf = r / 255;
      const gf = g / 255;
      const bf = b / 255;
      const cmax = Math.max(rf, gf, bf);
      const cmin = Math.min(rf, gf, bf);
      const delta = cmax - cmin;
      let hue = 0;
      if (delta > 1e-6) {
        if (cmax === rf) hue = 60 * (((gf - bf) / delta) % 6);
        else if (cmax === gf) hue = 60 * ((bf - rf) / delta + 2);
        else hue = 60 * ((rf - gf) / delta + 4);
        if (hue < 0) hue += 360;
      }
      const sat = cmax > 1e-6 ? delta / cmax : 0;
      sArr.push(sat);
      vArr.push(cmax);

      if (r > g * 1.15 && A > 8) hhrCnt++;
      if ((hue <= 22 || hue >= 338) && sat > 0.18) hhrHsvCnt++;
    }
  }

  const mean = (arr: number[]) => (arr.length ? arr.reduce((s, v) => s + v, 0) / arr.length : 0);
  const std = (arr: number[], m: number) =>
    arr.length ? Math.sqrt(arr.reduce((s, v) => s + (v - m) * (v - m), 0) / arr.length) : 0;

  const rMean = mean(rArr);
  const gMean = mean(gArr);
  const bMean = mean(bArr);
  const rgbSum = rMean + gMean + bMean + 1e-6;
  const lMean = mean(lArr);
  const aMean = mean(aArr);
  const bLabMean = mean(labBArr);
  const eryMean = mean(eryArr);
  const crMean = mean(crArr);
  const cbMean = mean(cbArr);
  const sMean = mean(sArr);
  const vMean = mean(vArr);

  const aSorted = [...aArr].sort((x, y) => x - y);
  scleraBandA.sort((x, y) => x - y);
  const scleraRef = percentile(scleraBandA, 50);

  // Entropy of quantized a* channel (24 bins over [-40, 80])
  const bins = new Int32Array(24);
  for (const av of aArr) {
    const cl = Math.max(-40, Math.min(79.999, av));
    const bIdx = Math.floor(((cl + 40) / 120) * 24);
    bins[bIdx]++;
  }
  let entropyA = 0;
  const totalA = Math.max(1, aArr.length);
  for (let i = 0; i < 24; i++) {
    if (bins[i] > 0) {
      const p = bins[i] / totalA;
      entropyA -= p * Math.log2(p);
    }
  }

  // Green channel gradient & Laplacian energy inside mask
  const grads: number[] = [];
  let lapAbsSum = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      const gL = normRgb[(i - 1) * 3 + 1];
      const gR = normRgb[(i + 1) * 3 + 1];
      const gU = normRgb[(i - w) * 3 + 1];
      const gD = normRgb[(i + w) * 3 + 1];
      const gC = normRgb[i * 3 + 1];
      const gx = 0.5 * (gR - gL);
      const gy = 0.5 * (gD - gU);
      grads.push(Math.hypot(gx, gy));
      lapAbsSum += Math.abs(-4 * gC + gU + gD + gL + gR);
    }
  }
  const gradMean = mean(grads);
  grads.sort((x, y) => x - y);
  const gradP90 = percentile(grads, 90);
  const lapEnergyG = grads.length ? lapAbsSum / grads.length : 0;

  return {
    rgb_r_mean: rMean,
    rgb_g_mean: gMean,
    rgb_b_mean: bMean,
    rgb_r_std: std(rArr, rMean),
    rgb_g_std: std(gArr, gMean),
    rgb_b_std: std(bArr, bMean),
    rg_ratio: rMean / (gMean + 1),
    rb_ratio: rMean / (bMean + 1),
    r_chromaticity: rMean / rgbSum,
    g_chromaticity: gMean / rgbSum,
    erythema_index: eryMean,
    erythema_std: std(eryArr, eryMean),
    lab_l_mean: lMean,
    lab_l_std: std(lArr, lMean),
    lab_a_mean: aMean,
    lab_a_median: percentile(aSorted, 50),
    lab_a_std: std(aArr, aMean),
    lab_a_p10: percentile(aSorted, 10),
    lab_a_p25: percentile(aSorted, 25),
    lab_a_p75: percentile(aSorted, 75),
    lab_a_p90: percentile(aSorted, 90),
    lab_b_mean: bLabMean,
    lab_b_std: std(labBArr, bLabMean),
    a_over_l: aMean / Math.max(1, lMean),
    ycrcb_cr_mean: crMean,
    ycrcb_cr_std: std(crArr, crMean),
    ycrcb_cb_mean: cbMean,
    hsv_s_mean: sMean,
    hsv_s_std: std(sArr, sMean),
    hsv_v_mean: vMean,
    hhr_hsv: hhrHsvCnt / Math.max(1, rArr.length),
    high_hue_ratio: hhrCnt / Math.max(1, rArr.length),
    sclera_contrast_a: aMean - scleraRef,
    color_entropy_a: entropyA,
    vessel_gradient_mean: gradMean,
    vessel_gradient_p90: gradP90,
    laplacian_energy_g: lapEnergyG,
    meta_age_years: ageYears,
    meta_is_male: sex.trim().toUpperCase() === "M" ? 1 : 0,
  };
}

function predictHgbTrees(bundle: MobileModelBundle, features: Record<string, number>): number {
  const { feature_columns, imputer_medians, baseline, trees } = bundle.hgb;
  const x = feature_columns.map((col, idx) => {
    const val = features[col];
    return Number.isFinite(val) ? val : imputer_medians[idx];
  });

  let pred = baseline;
  for (const tree of trees) {
    let node = 0;
    while (!tree.leaf[node]) {
      const fIdx = tree.f[node];
      const val = x[fIdx];
      if (!Number.isFinite(val)) {
        node = tree.m[node] ? tree.l[node] : tree.r[node];
      } else if (val <= tree.t[node]) {
        node = tree.l[node];
      } else {
        node = tree.r[node];
      }
    }
    pred += tree.v[node];
  }
  return pred;
}

function runFusedCnnWithCam(
  bundle: MobileModelBundle,
  weights: Float32Array,
  rawRgb: Uint8ClampedArray,
  mask: Uint8Array,
  w: number,
  h: number
): { hbCnn: number; camGrid: Float32Array; camH: number; camW: number } {
  const S = bundle.cnn.input_size;
  const comp = new Uint8ClampedArray(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    if (mask[i]) {
      comp[i * 3] = rawRgb[i * 3];
      comp[i * 3 + 1] = rawRgb[i * 3 + 1];
      comp[i * 3 + 2] = rawRgb[i * 3 + 2];
    } else {
      comp[i * 3] = 128;
      comp[i * 3 + 1] = 128;
      comp[i * 3 + 2] = 128;
    }
  }
  const normComp = shadesOfGray(comp, w, h, 6);

  // Bilinear resize to (3, S, S) CHW float32 in [0, 1]
  let cur = new Float32Array(3 * S * S);
  for (let y = 0; y < S; y++) {
    const sy = Math.min(h - 1, Math.floor((y * h) / S));
    for (let x = 0; x < S; x++) {
      const sx = Math.min(w - 1, Math.floor((x * w) / S));
      const si = (sy * w + sx) * 3;
      const di = y * S + x;
      cur[di] = normComp[si] / 255;
      cur[S * S + di] = normComp[si + 1] / 255;
      cur[2 * S * S + di] = normComp[si + 2] / 255;
    }
  }

  let curH = S;
  let curW = S;

  for (const lyr of bundle.cnn.layers) {
    const { in_ch, out_ch, pool2, w_offset, b_offset } = lyr;
    const hw = curH * curW;
    const convOut = new Float32Array(out_ch * hw);

    for (let oc = 0; oc < out_ch; oc++) {
      const bias = weights[b_offset + oc];
      const outBase = oc * hw;
      for (let i = 0; i < hw; i++) convOut[outBase + i] = bias;

      for (let ic = 0; ic < in_ch; ic++) {
        const inBase = ic * hw;
        const wBase = w_offset + (oc * in_ch + ic) * 9;
        const w0 = weights[wBase], w1 = weights[wBase + 1], w2 = weights[wBase + 2];
        const w3 = weights[wBase + 3], w4 = weights[wBase + 4], w5 = weights[wBase + 5];
        const w6 = weights[wBase + 6], w7 = weights[wBase + 7], w8 = weights[wBase + 8];

        for (let y = 0; y < curH; y++) {
          const rowOut = outBase + y * curW;
          const rowMid = inBase + y * curW;
          const rowUp = rowMid - curW;
          const rowDn = rowMid + curW;
          const hasUp = y > 0;
          const hasDn = y < curH - 1;

          for (let x = 0; x < curW; x++) {
            const hasL = x > 0;
            const hasR = x < curW - 1;
            let acc = cur[rowMid + x] * w4;
            if (hasL) acc += cur[rowMid + x - 1] * w3;
            if (hasR) acc += cur[rowMid + x + 1] * w5;
            if (hasUp) {
              acc += cur[rowUp + x] * w1;
              if (hasL) acc += cur[rowUp + x - 1] * w0;
              if (hasR) acc += cur[rowUp + x + 1] * w2;
            }
            if (hasDn) {
              acc += cur[rowDn + x] * w7;
              if (hasL) acc += cur[rowDn + x - 1] * w6;
              if (hasR) acc += cur[rowDn + x + 1] * w8;
            }
            convOut[rowOut + x] += acc;
          }
        }
      }
      // ReLU
      for (let i = 0; i < hw; i++) {
        if (convOut[outBase + i] < 0) convOut[outBase + i] = 0;
      }
    }

    if (pool2) {
      const nextH = Math.floor(curH / 2);
      const nextW = Math.floor(curW / 2);
      const pooled = new Float32Array(out_ch * nextH * nextW);
      for (let oc = 0; oc < out_ch; oc++) {
        const srcBase = oc * hw;
        const dstBase = oc * nextH * nextW;
        for (let y = 0; y < nextH; y++) {
          const sy = y * 2;
          for (let x = 0; x < nextW; x++) {
            const sx = x * 2;
            const v00 = convOut[srcBase + sy * curW + sx];
            const v01 = convOut[srcBase + sy * curW + sx + 1];
            const v10 = convOut[srcBase + (sy + 1) * curW + sx];
            const v11 = convOut[srcBase + (sy + 1) * curW + sx + 1];
            pooled[dstBase + y * nextW + x] = Math.max(v00, v01, v10, v11);
          }
        }
      }
      cur = pooled;
      curH = nextH;
      curW = nextW;
    } else {
      cur = convOut;
    }
  }

  // Global Average Pool + Linear Head + Exact CAM
  const { in_features, w_offset, b_offset } = bundle.cnn.head;
  const hw = curH * curW;
  let hbCnn = weights[b_offset];
  const camGrid = new Float32Array(hw);

  for (let c = 0; c < in_features; c++) {
    const wc = weights[w_offset + c];
    const absW = Math.abs(wc);
    const base = c * hw;
    let sum = 0;
    for (let i = 0; i < hw; i++) {
      const v = cur[base + i];
      sum += v;
      camGrid[i] += absW * v;
    }
    hbCnn += (sum / hw) * wc;
  }

  return { hbCnn, camGrid, camH: curH, camW: curW };
}

function classifyWho2024(
  hb: number,
  ageYears: number,
  sex: string,
  isPregnant: boolean,
  trimester: number | null | undefined,
  low: number,
  high: number
): { level: "normal" | "mild" | "moderate" | "severe"; threshold_used: number; borderline: boolean; group_label: string } {
  let thr = 12.0;
  let mildLo = 11.0;
  let modLo = 8.0;
  let label = "Non-pregnant Women & Adolescents (12+ y)";

  if (ageYears < 2.0) {
    thr = 10.5;
    mildLo = 9.5;
    modLo = 7.0;
    label = "Children (6–23 months)";
  } else if (ageYears < 5.0) {
    thr = 11.0;
    mildLo = 10.0;
    modLo = 7.0;
    label = "Children (24–59 months)";
  } else if (ageYears < 12.0) {
    thr = 11.5;
    mildLo = 11.0;
    modLo = 8.0;
    label = "Children (5–11 years)";
  } else if (isPregnant && sex.toUpperCase() === "F") {
    if (trimester === 2) {
      thr = 10.5;
      mildLo = 9.5;
      modLo = 7.0;
      label = "Pregnant Women (2nd Trimester)";
    } else {
      thr = 11.0;
      mildLo = 10.0;
      modLo = 7.0;
      label = trimester === 3 ? "Pregnant Women (3rd Trimester)" : "Pregnant Women (1st Trimester)";
    }
  } else if (ageYears >= 15.0 && sex.toUpperCase() === "M") {
    thr = 13.0;
    mildLo = 11.0;
    modLo = 8.0;
    label = "Men (15+ years)";
  }

  const level: "normal" | "mild" | "moderate" | "severe" =
    hb >= thr ? "normal" : hb >= mildLo ? "mild" : hb >= modLo ? "moderate" : "severe";
  const borderline = (low <= thr && high >= thr) || Math.abs(hb - thr) <= 0.4;
  return { level, threshold_used: thr, borderline, group_label: label };
}

function renderVisuals(
  rgb: Uint8ClampedArray,
  mask: Uint8Array,
  bbox: [number, number, number, number],
  camGrid: Float32Array,
  camH: number,
  camW: number,
  w: number,
  h: number
): { originalUrl: string; roiUrl: string; heatmapUrl: string } {
  // Original PNG
  const cOrig = document.createElement("canvas");
  cOrig.width = w;
  cOrig.height = h;
  const ctxOrig = cOrig.getContext("2d")!;
  const origImg = ctxOrig.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    origImg.data[i * 4] = rgb[i * 3];
    origImg.data[i * 4 + 1] = rgb[i * 3 + 1];
    origImg.data[i * 4 + 2] = rgb[i * 3 + 2];
    origImg.data[i * 4 + 3] = 255;
  }
  ctxOrig.putImageData(origImg, 0, 0);
  const originalUrl = cOrig.toDataURL("image/png");

  // Cropped ROI PNG
  const [x1, y1, x2, y2] = bbox;
  const rw = Math.max(8, x2 - x1);
  const rh = Math.max(8, y2 - y1);
  const cRoi = document.createElement("canvas");
  cRoi.width = rw;
  cRoi.height = rh;
  const ctxRoi = cRoi.getContext("2d")!;
  ctxRoi.drawImage(cOrig, x1, y1, rw, rh, 0, 0, rw, rh);
  const roiUrl = cRoi.toDataURL("image/png");

  // CAM Heatmap overlay PNG
  let cMin = Infinity;
  let cMax = -Infinity;
  for (let i = 0; i < camGrid.length; i++) {
    if (camGrid[i] < cMin) cMin = camGrid[i];
    if (camGrid[i] > cMax) cMax = camGrid[i];
  }
  const cSpan = Math.max(1e-6, cMax - cMin);

  const cHeat = document.createElement("canvas");
  cHeat.width = w;
  cHeat.height = h;
  const ctxHeat = cHeat.getContext("2d")!;
  const heatImg = ctxHeat.createImageData(w, h);

  for (let y = 0; y < h; y++) {
    const cy = Math.min(camH - 1, Math.floor((y * camH) / h));
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const r = rgb[i * 3];
      const g = rgb[i * 3 + 1];
      const b = rgb[i * 3 + 2];
      if (mask[i]) {
        const cx = Math.min(camW - 1, Math.floor((x * camW) / w));
        const val = (camGrid[cy * camW + cx] - cMin) / cSpan;
        // Jet-like saliency ramp (blue -> cyan -> yellow -> red)
        const hr = Math.round(Math.min(255, Math.max(0, 255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * val - 3))))));
        const hg = Math.round(Math.min(255, Math.max(0, 255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * val - 2))))));
        const hb = Math.round(Math.min(255, Math.max(0, 255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * val - 1))))));
        heatImg.data[i * 4] = Math.round(0.45 * r + 0.55 * hr);
        heatImg.data[i * 4 + 1] = Math.round(0.45 * g + 0.55 * hg);
        heatImg.data[i * 4 + 2] = Math.round(0.45 * b + 0.55 * hb);
      } else {
        heatImg.data[i * 4] = Math.round(r * 0.65);
        heatImg.data[i * 4 + 1] = Math.round(g * 0.65);
        heatImg.data[i * 4 + 2] = Math.round(b * 0.65);
      }
      heatImg.data[i * 4 + 3] = 255;
    }
  }
  ctxHeat.putImageData(heatImg, 0, 0);
  ctxHeat.strokeStyle = "#22c55e";
  ctxHeat.lineWidth = 2;
  ctxHeat.strokeRect(x1, y1, rw, rh);
  const heatmapUrl = cHeat.toDataURL("image/png");

  return { originalUrl, roiUrl, heatmapUrl };
}

export async function runOnDeviceInference(params: {
  imageSrc: string;
  ageYears: number;
  sex: string;
  isPregnant: boolean;
  trimester?: number | null;
  manualBbox?: [number, number, number, number];
  patientId: string;
  patientCode?: string;
  patientName?: string | null;
  village?: string;
  facilityName?: string;
  capturedAt?: string;
}): Promise<ScreeningResult> {
  const t0 = performance.now();
  const { bundle, weights } = await loadMobileModelBundle();
  const img = await loadImageElement(params.imageSrc);

  let w = img.naturalWidth;
  let h = img.naturalHeight;
  const maxSide = Math.max(w, h);
  if (maxSide > 640) {
    const sc = 640 / maxSide;
    w = Math.max(1, Math.round(w * sc));
    h = Math.max(1, Math.round(h * sc));
  }

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;

  const rgb = new Uint8ClampedArray(w * h * 3);
  const alpha = new Uint8ClampedArray(w * h);
  for (let i = 0; i < w * h; i++) {
    rgb[i * 3] = rgba[i * 4];
    rgb[i * 3 + 1] = rgba[i * 4 + 1];
    rgb[i * 3 + 2] = rgba[i * 4 + 2];
    alpha[i] = rgba[i * 4 + 3];
  }

  const seg = segmentConjunctivaLocal(rgb, alpha, w, h, params.manualBbox);
  const quality = assessQualityLocal(rgb, seg.mask, w, h);
  const screeningId = `scr-dev-${Date.now().toString(36)}`;

  if (!quality.passed) {
    const err = new Error(quality.reasons.join("; ")) as Error & { status?: number; payload?: Record<string, unknown> };
    err.status = 422;
    err.payload = { status: "rejected_quality", reasons: quality.reasons, quality };
    throw err;
  }

  const normRgb = shadesOfGray(rgb, w, h, 6);
  const features = extractFeaturesLocal(normRgb, seg.mask, w, h, params.ageYears, params.sex);

  const hbTab = predictHgbTrees(bundle, features);
  const { hbCnn, camGrid, camH, camW } = runFusedCnnWithCam(bundle, weights, rgb, seg.mask, w, h);

  let hbRaw = bundle.ensemble.w_tab * hbTab + bundle.ensemble.w_cnn * hbCnn;
  if (params.sex.trim().toUpperCase() === "M" && params.ageYears >= 15) hbRaw += 0.35;
  if (params.isPregnant) hbRaw -= 0.25;

  const hbEst = Number(Math.min(16.8, Math.max(4.5, hbRaw)).toFixed(1));
  const halfWidth = bundle.conformal.q90_half_width + (seg.confidence < 0.78 ? 0.2 : 0);
  const hbLow = Number(Math.max(3.5, hbEst - halfWidth).toFixed(1));
  const hbHigh = Number(Math.min(18.5, hbEst + halfWidth).toFixed(1));

  const sev = classifyWho2024(hbEst, params.ageYears, params.sex, params.isPregnant, params.trimester, hbLow, hbHigh);
  const anemiaProb = Number((1 / (1 + Math.exp((hbEst - sev.threshold_used) / 0.65))).toFixed(3));

  const visuals = renderVisuals(rgb, seg.mask, seg.bbox, camGrid, camH, camW, w, h);
  const baselines = bundle.hgb.feature_baselines || {};
  const specs: Array<[string, string, number, number]> = [
    ["lab_a_mean", "Conjunctival redness (CIELAB a*)", 18.0, 0.14],
    ["erythema_index", "Erythema index log10(R/G)", 0.1, 5.2],
    ["high_hue_ratio", "High-hue vascular pixel ratio", 0.45, 1.1],
    ["sclera_contrast_a", "Conjunctiva-to-contrast a* delta", 12.0, 0.05],
    ["rgb_g_mean", "Green channel luminance (inverse pallor)", 115.0, -0.025],
  ];
  const topFeatures = specs
    .map(([name, label, defRef, slope]) => {
      const val = features[name] ?? 0;
      const ref = baselines[name] ?? defRef;
      return { name, label, value: Number(val.toFixed(3)), effect: Number((slope * (val - ref)).toFixed(2)) };
    })
    .sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect))
    .slice(0, 4);

  return {
    screening_id: screeningId,
    patient_id: params.patientId,
    patient_code: params.patientCode,
    patient_name: params.patientName,
    age_years: params.ageYears,
    sex: params.sex,
    village: params.village,
    facility_name: params.facilityName || "On-Device Mobile Clinic",
    status: "completed",
    hb_estimate: hbEst,
    hb_interval: { low: hbLow, high: hbHigh, confidence: 0.9 },
    anemia_probability: anemiaProb,
    severity: sev,
    quality,
    roi_source: seg.method,
    explanation: { top_features: topFeatures },
    images: {
      original_url: visuals.originalUrl,
      roi_url: visuals.roiUrl,
      heatmap_url: visuals.heatmapUrl,
    },
    report_pdf_url: `local-pdf:${screeningId}`,
    model_version: `${bundle.version} (On-Device)`,
    latency_ms: Math.round(performance.now() - t0),
    captured_at: params.capturedAt || new Date().toISOString(),
    advice: bundle.diet_advice[sev.level],
    disclaimer: "Screening estimate only. Not a clinical diagnosis or replacement for a laboratory CBC blood test.",
  };
}
