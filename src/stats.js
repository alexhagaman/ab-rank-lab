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
