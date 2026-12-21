// Search the visible graph in either direction. Keep original links so the
// caller can show each relationship's direction, type and provenance.
const RushGraphPath = (() => {
  function shortest(edges, startId, endId) {
    if (startId === endId) return [];
    const adjacent = new Map();
    for (const edge of edges) {
      for (const id of [edge.sourceId, edge.targetId]) {
        if (!adjacent.has(id)) adjacent.set(id, []);
        adjacent.get(id).push(edge);
      }
    }

    // Breadth-first search breaks equal-length ties by input edge order.
    const queue = [startId];
    const previous = new Map([[startId, null]]);
    for (let i = 0; i < queue.length && !previous.has(endId); i++) {
      const from = queue[i];
      for (const edge of adjacent.get(from) || []) {
        const to = edge.sourceId === from ? edge.targetId : edge.sourceId;
        if (previous.has(to)) continue;
        previous.set(to, { from, edge });
        queue.push(to);
      }
    }

    if (!previous.has(endId)) return null;
    const path = [];
    for (let step = previous.get(endId); step; step = previous.get(step.from)) {
      path.push(step.edge);
    }
    return path.reverse();
  }

  return { shortest };
})();

if (typeof module !== 'undefined') module.exports = RushGraphPath;
