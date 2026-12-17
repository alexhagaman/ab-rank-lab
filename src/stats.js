export function betaGrid(alpha, beta, steps = 160) {
  const xs = [];
  const logs = [];
  for (let i = 1; i < steps; i++) {
    const p = i / steps;
    xs.push(p);
    logs.push((alpha - 1) * Math.log(p) + (beta - 1) * Math.log(1 - p));
  }
  const maxLog = Math.max(...logs);
  const raw = logs.map((l) => Math.exp(l - maxLog));
  const sum = raw.reduce((a, b) => a + b, 0) || 1;
  return xs.map((x, i) => ({ x, y: (raw[i] / sum) * steps }));
}

export function probBBeatsA(a1, b1, a2, b2) {
  const gA = betaGrid(a1, b1, 160);
  const gB = betaGrid(a2, b2, 160);
  const dx = 1 / 160;
  let cdfA = 0;
  let prob = 0;
  for (let i = 0; i < gB.length; i++) {
    cdfA += gA[i].y * dx;
    prob += gB[i].y * dx * cdfA;
  }
  return Math.min(Math.max(prob, 0), 1);
}

export function cupedAdjust(y, xPre) {
  const n = y.length;
  if (n < 2 || n !== xPre.length) return { adjusted: y, reductionPct: 0 };
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  const meanX = xPre.reduce((a, b) => a + b, 0) / n;

  let cov = 0, varX = 0, varY = 0;
  for (let i = 0; i < n; i++) {
    cov += (y[i] - meanY) * (xPre[i] - meanX);
    varX += (xPre[i] - meanX) ** 2;
    varY += (y[i] - meanY) ** 2;
  }
  if (!varX || !varY) return { adjusted: y, reductionPct: 0 };

  const theta = cov / varX;
  const adjusted = y.map((yi, i) => yi - theta * (xPre[i] - meanX));
  const meanAdj = adjusted.reduce((a, b) => a + b, 0) / n;
  const varAdj = adjusted.reduce((s, a) => s + (a - meanAdj) ** 2, 0);
  const reductionPct = Math.max(0, (1 - varAdj / varY) * 100);
  return { adjusted, reductionPct };
}

export function requiredSampleSize(baselineRate, mde, cupedReduction = 0) {
  const zAlpha = 1.96; // alpha = 0.05 (two-sided)
  const zBeta = 0.8416; // 80% power
  const p1 = Math.min(Math.max(baselineRate, 0.001), 0.999);
  const p2 = Math.min(Math.max(p1 + mde, 0.001), 0.999);
  const diff = Math.max(Math.abs(p2 - p1), 0.0005);
  const variance = p1 * (1 - p1) + p2 * (1 - p2);
  const baseN = Math.ceil(((zAlpha + zBeta) ** 2 * variance) / (diff ** 2));
  const factor = 1 - Math.min(Math.max(cupedReduction, 0), 0.9);
  return { baseN, cupedN: Math.max(1, Math.ceil(baseN * factor)) };
}

export function obfBoundaries(peeks = 10, zFinal = 1.96) {
  const pts = [];
  for (let i = 1; i <= peeks; i++) {
    const t = i / peeks;
    pts.push({ t, z: zFinal / Math.sqrt(t) });
  }
  return pts;
}

export function naiveFpr(peeks = 10) {
  // Empirical-style approximation of alpha inflation for repeated unadjusted checks at alpha=0.05
  return Math.min(0.45, 0.05 + 0.08 * Math.log(Math.max(1, peeks)));
}
