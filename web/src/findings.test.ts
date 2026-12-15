import assert from "node:assert/strict";
import { test } from "node:test";
import { findingRuns, type Window } from "./findings.ts";

function window(start: number, probabilities: Record<string, number>): Window {
  const base = { seizure: 0, lpd: 0, gpd: 0, lrda: 0, grda: 0, other: 0 };
  return { window_start_s: start, ...base, ...probabilities };
}

test("neighbouring windows with the same confident class merge into one run", () => {
  const runs = findingRuns([
    window(20, { seizure: 0.7, other: 0.3 }),
    window(0, { other: 0.9, seizure: 0.1 }),
    window(10, { seizure: 0.6, other: 0.4 }),
    window(30, { seizure: 0.85, other: 0.15 }),
  ]);
  assert.deepEqual(runs, [{ key: "seizure", start_s: 30, end_s: 60, peak: 0.85, peak_at_s: 55 }]);
});

test("a change of class, a gap or a weak top class starts a new run or none", () => {
  const runs = findingRuns([
    window(0, { lpd: 0.6, other: 0.4 }),
    window(10, { gpd: 0.55, other: 0.45 }),
    window(20, { gpd: 0.4, lpd: 0.3, other: 0.3 }),
    window(30, { gpd: 0.9, other: 0.1 }),
  ]);
  assert.deepEqual(
    runs.map((r) => [r.key, r.start_s, r.end_s]),
    [
      ["lpd", 20, 30],
      ["gpd", 30, 40],
      ["gpd", 50, 60],
    ],
  );
});
