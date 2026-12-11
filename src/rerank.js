export function cosineSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

export function mmrRerank(items, lambda = 0.7, k = 5) {
  const pool = [...items];
  const selected = [];
  while (pool.length && selected.length < k) {
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < pool.length; i++) {
      const maxSim = selected.length
        ? Math.max(...selected.map((s) => cosineSim(pool[i].vec, s.vec)))
        : 0;
      const score = lambda * pool[i].rel - (1 - lambda) * maxSim;
      if (score > bestScore) { bestScore = score; bestIdx = i; }
    }
    selected.push(pool.splice(bestIdx, 1)[0]);
  }
  return selected;
}

export function ndcgAtK(ranked, allItems, k = 5) {
  const dcg = (list) => list.slice(0, k).reduce((s, item, i) => s + item.rel / Math.log2(i + 2), 0);
  const ideal = [...allItems].sort((a, b) => b.rel - a.rel);
  const idcg = dcg(ideal) || 1;
  return dcg(ranked) / idcg;
}

export function intraListDiversity(ranked) {
  if (ranked.length < 2) return 0;
  let sumDist = 0, pairs = 0;
  for (let i = 0; i < ranked.length; i++) {
    for (let j = i + 1; j < ranked.length; j++) {
      sumDist += 1 - cosineSim(ranked[i].vec, ranked[j].vec);
      pairs += 1;
    }
  }
  return sumDist / pairs;
}
