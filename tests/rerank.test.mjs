import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

async function loadModule(relPath) {
  const code = await readFile(new URL(relPath, import.meta.url), "utf8");
  return import(`data:text/javascript;base64,${Buffer.from(code, "utf8").toString("base64")}`);
}

const { cosineSim, mmrRerank, ndcgAtK, intraListDiversity } = await loadModule("../src/rerank.js");

const ITEMS = [
  { id: "a", rel: 0.95, vec: [1, 0, 0] },
  { id: "b", rel: 0.92, vec: [0.99, 0.01, 0] },
  { id: "c", rel: 0.85, vec: [0, 1, 0] },
  { id: "d", rel: 0.75, vec: [0, 0, 1] },
];

test("cosineSim handles identical, orthogonal, opposite, and zero vectors", () => {
  assert.ok(Math.abs(cosineSim([1, 2, 3], [1, 2, 3]) - 1) < 1e-12);
  assert.equal(cosineSim([1, 0], [0, 1]), 0);
  assert.ok(Math.abs(cosineSim([1, 0], [-1, 0]) + 1) < 1e-12);
  assert.equal(cosineSim([0, 0], [1, 2]), 0);
});

test("mmrRerank respects relevance at lambda=1 and promotes diversity at lower lambda", () => {
  const pureRel = mmrRerank(ITEMS, 1.0, 3);
  assert.deepEqual(
    pureRel.map((i) => i.id),
    ["a", "b", "c"],
  );

  const diverse = mmrRerank(ITEMS, 0.5, 3);
  assert.equal(diverse[0].id, "a");
  assert.equal(diverse[1].id, "c");
  assert.equal(new Set(diverse.map((i) => i.id)).size, 3);
});

test("mmrRerank does not mutate input array and caps at available items", () => {
  const snapshot = ITEMS.map((i) => i.id);
  const res = mmrRerank(ITEMS, 0.7, 10);
  assert.equal(res.length, ITEMS.length);
  assert.deepEqual(ITEMS.map((i) => i.id), snapshot);
});

test("ndcgAtK equals 1 for ideal ordering and drops for suboptimal ordering", () => {
  assert.ok(Math.abs(ndcgAtK(ITEMS, ITEMS, 3) - 1) < 1e-12);
  const reversed = [...ITEMS].reverse();
  assert.ok(ndcgAtK(reversed, ITEMS, 3) < 1);
  assert.equal(ndcgAtK([], ITEMS, 3), 0);
});

test("intraListDiversity measures pairwise cosine distance", () => {
  assert.equal(intraListDiversity([]), 0);
  assert.equal(intraListDiversity([ITEMS[0]]), 0);
  assert.ok(Math.abs(intraListDiversity([ITEMS[0], ITEMS[2]]) - 1) < 1e-12);

  const pureRel = mmrRerank(ITEMS, 1.0, 2);
  const diverse = mmrRerank(ITEMS, 0.5, 2);
  assert.ok(intraListDiversity(diverse) > intraListDiversity(pureRel));
});
