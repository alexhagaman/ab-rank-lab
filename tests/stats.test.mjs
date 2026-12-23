import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

async function loadModule(relPath) {
  const code = await readFile(new URL(relPath, import.meta.url), "utf8");
  return import(`data:text/javascript;base64,${Buffer.from(code, "utf8").toString("base64")}`);
}

const {
  betaGrid,
  probBBeatsA,
  cupedAdjust,
  requiredSampleSize,
  obfBoundaries,
  naiveFpr,
} = await loadModule("../src/stats.js");

test("betaGrid integrates to ~1 and peaks near posterior mode", () => {
  const grid = betaGrid(31, 71, 200);
  assert.equal(grid.length, 199);
  const dx = 1 / 200;
  const area = grid.reduce((s, pt) => s + pt.y * dx, 0);
  assert.ok(Math.abs(area - 1) < 1e-6);
  const peak = grid.reduce((best, pt) => (pt.y > best.y ? pt : best), grid[0]);
  assert.ok(Math.abs(peak.x - 0.3) < 0.02);
});

test("probBBeatsA matches symmetric and strongly separated posteriors", () => {
  const even = probBBeatsA(50, 50, 50, 50);
  assert.ok(Math.abs(even - 0.5) < 0.05);
  assert.ok(probBBeatsA(20, 80, 50, 50) > 0.99);
  assert.ok(probBBeatsA(50, 50, 20, 80) < 0.01);
});

test("cupedAdjust reduces variance for correlated covariate and preserves mean", () => {
  const xPre = [9, 13, 10, 18, 12, 20, 11, 17, 15, 19];
  const y = xPre.map((x, i) => x + 1 + (i % 2 === 0 ? 0.5 : -0.5));
  const { adjusted, reductionPct } = cupedAdjust(y, xPre);
  assert.equal(adjusted.length, y.length);
  assert.ok(reductionPct > 90);
  const meanY = y.reduce((a, b) => a + b, 0) / y.length;
  const meanAdj = adjusted.reduce((a, b) => a + b, 0) / adjusted.length;
  assert.ok(Math.abs(meanAdj - meanY) < 1e-9);
});

test("cupedAdjust handles short, mismatched, and constant inputs safely", () => {
  assert.deepEqual(cupedAdjust([1], [2]), { adjusted: [1], reductionPct: 0 });
  assert.deepEqual(cupedAdjust([1, 2], [3]), { adjusted: [1, 2], reductionPct: 0 });
  assert.deepEqual(cupedAdjust([5, 5, 5], [1, 2, 3]), { adjusted: [5, 5, 5], reductionPct: 0 });
  assert.deepEqual(cupedAdjust([1, 2, 3], [4, 4, 4]), { adjusted: [1, 2, 3], reductionPct: 0 });
});

test("requiredSampleSize shrinks with CUPED and grows for smaller MDE", () => {
  const s1 = requiredSampleSize(0.1, 0.02, 0.4);
  assert.ok(s1.cupedN < s1.baseN);
  assert.equal(s1.cupedN, Math.ceil(s1.baseN * 0.6));

  const smallerMde = requiredSampleSize(0.1, 0.01, 0);
  assert.ok(smallerMde.baseN > s1.baseN);

  const clamped = requiredSampleSize(0.1, 0.02, 0.99);
  assert.equal(clamped.cupedN, Math.ceil(clamped.baseN * 0.1));
});

test("obfBoundaries decreases monotonically to zFinal", () => {
  const pts = obfBoundaries(8, 1.96);
  assert.equal(pts.length, 8);
  for (let i = 1; i < pts.length; i++) {
    assert.ok(pts[i].t > pts[i - 1].t);
    assert.ok(pts[i].z < pts[i - 1].z);
  }
  assert.equal(pts.at(-1).t, 1);
  assert.ok(Math.abs(pts.at(-1).z - 1.96) < 1e-12);
});

test("naiveFpr inflates with peeks and clamps at 0.45", () => {
  assert.equal(naiveFpr(1), 0.05);
  assert.ok(naiveFpr(10) > naiveFpr(2));
  assert.equal(naiveFpr(10000), 0.45);
});
