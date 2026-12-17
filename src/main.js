import {
  betaGrid,
  probBBeatsA,
  cupedAdjust,
  requiredSampleSize,
  obfBoundaries,
  naiveFpr,
} from "./stats.js";
import { mmrRerank, ndcgAtK, intraListDiversity } from "./rerank.js";

const SAMPLE_ITEMS = [
  { id: "item-1", title: "RAG Eval Pipeline Guide", rel: 0.96, vec: [0.9, 0.1, 0.0, 0.1] },
  { id: "item-2", title: "Hybrid BM25 + RRF Notes", rel: 0.92, vec: [0.88, 0.15, 0.05, 0.1] },
  { id: "item-3", title: "Chunking Overlap Study", rel: 0.89, vec: [0.85, 0.2, 0.0, 0.15] },
  { id: "item-4", title: "CUPED Variance Reduction", rel: 0.81, vec: [0.1, 0.9, 0.1, 0.0] },
  { id: "item-5", title: "MLflow Registry Patterns", rel: 0.77, vec: [0.1, 0.1, 0.9, 0.1] },
  { id: "item-6", title: "ONNX Browser Inference", rel: 0.72, vec: [0.0, 0.1, 0.2, 0.92] },
];

const SAMPLE_Y = [10, 14, 11, 19, 13, 21, 12, 18];
const SAMPLE_X = [9, 13, 10, 18, 12, 20, 11, 17];

const els = {
  cConv: document.getElementById("c-conv"),
  cN: document.getElementById("c-n"),
  tConv: document.getElementById("t-conv"),
  tN: document.getElementById("t-n"),
  csvInput: document.getElementById("csv-input"),
  lambda: document.getElementById("lambda"),
  lambdaVal: document.getElementById("lambda-val"),
  baseRate: document.getElementById("base-rate"),
  mdePp: document.getElementById("mde-pp"),
  dailyUsers: document.getElementById("daily-users"),
  peeks: document.getElementById("peeks"),
  peeksVal: document.getElementById("peeks-val"),
  scorecard: document.getElementById("scorecard"),
  posteriorView: document.getElementById("posterior-view"),
  rankView: document.getElementById("rank-view"),
  powerView: document.getElementById("power-view"),
  peekingView: document.getElementById("peeking-view"),
};

let cupedData = { y: SAMPLE_Y, xPre: SAMPLE_X };

function renderPosteriorSvg(gA, gB) {
  const w = 380, h = 185, pad = 24;
  const maxY = Math.max(...gA.map((p) => p.y), ...gB.map((p) => p.y), 1);
  const allX = [...gA, ...gB].filter((p) => p.y > maxY * 0.01).map((p) => p.x);
  const minX = Math.max(0, Math.min(...allX) - 0.01);
  const maxX = Math.min(1, Math.max(...allX) + 0.01);

  const toPath = (pts) => pts
    .filter((p) => p.x >= minX && p.x <= maxX)
    .map((p, i) => {
      const x = pad + ((p.x - minX) / (maxX - minX || 1)) * (w - 2 * pad);
      const y = h - pad - (p.y / maxY) * (h - 2 * pad);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");

  return `
    <svg viewBox="0 0 ${w} ${h}" aria-label="Beta posterior density">
      <path d="${toPath(gA)}" fill="none" stroke="#00BCD4" stroke-width="2.4" />
      <path d="${toPath(gB)}" fill="none" stroke="#FF6633" stroke-width="2.4" />
      <text x="${pad}" y="${h - 6}" fill="#C4C7C5" font-size="10">${(minX * 100).toFixed(1)}%</text>
      <text x="${w - pad - 28}" y="${h - 6}" fill="#C4C7C5" font-size="10">${(maxX * 100).toFixed(1)}%</text>
    </svg>
    <div class="legend">
      <span style="color:#00BCD4">━ Control Posterior</span>
      <span style="color:#FF6633">━ Treatment Posterior</span>
    </div>
  `;
}

function renderPeekingSvg(peeks) {
  const pts = obfBoundaries(peeks);
  const w = 380, h = 185, pad = 26;
  const maxZ = Math.min(7, Math.max(...pts.map((p) => p.z), 3.0));
  const toX = (t) => pad + t * (w - 2 * pad);
  const toY = (z) => h - pad - (Math.min(z, maxZ) / maxZ) * (h - 2 * pad);

  const obfPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.t).toFixed(1)},${toY(p.z).toFixed(1)}`).join(" ");
  const yNaive = toY(1.96).toFixed(1);
  const fpr = (naiveFpr(peeks) * 100).toFixed(1);

  return `
    <svg viewBox="0 0 ${w} ${h}" aria-label="O'Brien-Fleming sequential boundary">
      <line x1="${pad}" y1="${yNaive}" x2="${w - pad}" y2="${yNaive}" stroke="#FF6633" stroke-width="1.8" stroke-dasharray="5 4" />
      <path d="${obfPath}" fill="none" stroke="#7FFFD4" stroke-width="2.4" />
      <text x="${pad}" y="15" fill="#C4C7C5" font-size="10">|z| boundary</text>
      <text x="${w - pad - 76}" y="${h - 8}" fill="#C4C7C5" font-size="10">Info fraction (t)</text>
    </svg>
    <div class="legend">
      <span style="color:#7FFFD4">━ OBF Boundary (α=5%)</span>
      <span style="color:#FF6633">┈ Naive |z|=1.96 (~${fpr}% FPR)</span>
    </div>
  `;
}

function render() {
  const cConv = Math.max(0, Number(els.cConv.value));
  const cN = Math.max(1, Number(els.cN.value));
  const tConv = Math.max(0, Number(els.tConv.value));
  const tN = Math.max(1, Number(els.tN.value));

  const a1 = 1 + cConv, b1 = 1 + Math.max(0, cN - cConv);
  const a2 = 1 + tConv, b2 = 1 + Math.max(0, tN - tConv);
  const pBeat = probBBeatsA(a1, b1, a2, b2);
  const lift = ((tConv / tN) - (cConv / cN)) / ((cConv / cN) || 1) * 100;
  const { reductionPct } = cupedAdjust(cupedData.y, cupedData.xPre);

  const lam = Number(els.lambda.value);
  els.lambdaVal.textContent = lam.toFixed(1);
  const ranked = mmrRerank(SAMPLE_ITEMS, lam, 5);
  const ndcg = ndcgAtK(ranked, SAMPLE_ITEMS, 5);
  const div = intraListDiversity(ranked);

  const baseRate = Number(els.baseRate.value) / 100;
  const mde = Number(els.mdePp.value) / 100;
  const daily = Math.max(1, Number(els.dailyUsers.value));
  const { baseN, cupedN } = requiredSampleSize(baseRate, mde, reductionPct / 100);
  const baseDays = Math.ceil((baseN * 2) / daily);
  const cupedDays = Math.ceil((cupedN * 2) / daily);
  const savedDays = Math.max(0, baseDays - cupedDays);

  const peeks = Number(els.peeks.value);
  els.peeksVal.textContent = String(peeks);

  els.scorecard.innerHTML = `
    <span>P(Treat &gt; Ctrl): <strong>${(pBeat * 100).toFixed(1)}%</strong></span>
    <span>Rel Lift: <strong>${lift >= 0 ? "+" : ""}${lift.toFixed(1)}%</strong></span>
    <span>CUPED Var Reduction: <strong>${reductionPct.toFixed(1)}%</strong></span>
    <span>Days Saved: <strong>${savedDays}d</strong></span>
    <span>NDCG@5: <strong>${ndcg.toFixed(3)}</strong></span>
    <span>Diversity: <strong>${div.toFixed(3)}</strong></span>
  `;

  els.posteriorView.innerHTML = renderPosteriorSvg(betaGrid(a1, b1), betaGrid(a2, b2));
  els.rankView.innerHTML = ranked.map((item, idx) => `
    <div class="rank-item">
      <span><strong>#${idx + 1}</strong> ${item.title}</span>
      <span class="mono">rel ${item.rel.toFixed(2)}</span>
    </div>
  `).join("");

  els.powerView.innerHTML = `
    <div class="power-card"><span>Standard N / arm</span><strong>${baseN.toLocaleString()}</strong></div>
    <div class="power-card"><span>Standard Runtime</span><strong>${baseDays} days</strong></div>
    <div class="power-card accent"><span>CUPED N / arm</span><strong>${cupedN.toLocaleString()}</strong></div>
    <div class="power-card accent"><span>CUPED Runtime</span><strong>${cupedDays} days (-${savedDays}d)</strong></div>
  `;

  els.peekingView.innerHTML = renderPeekingSvg(peeks);
}

[
  els.cConv, els.cN, els.tConv, els.tN, els.lambda,
  els.baseRate, els.mdePp, els.dailyUsers, els.peeks,
].forEach((el) => el.addEventListener("input", render));

els.csvInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const lines = (await file.text()).trim().split(/\r?\n/).slice(1);
  const y = [], xPre = [];
  for (const line of lines) {
    const [yi, xi] = line.split(",").map(Number);
    if (Number.isFinite(yi) && Number.isFinite(xi)) { y.push(yi); xPre.push(xi); }
  }
  if (y.length >= 2) { cupedData = { y, xPre }; render(); }
});

render();
