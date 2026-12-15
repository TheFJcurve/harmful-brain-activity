export type Window = { window_start_s: number } & Record<string, number>;

export type Finding = {
  key: string;
  start_s: number;
  end_s: number;
  peak: number;
  peak_at_s: number;
};

export const CLASS_KEYS = ["seizure", "lpd", "gpd", "lrda", "grda", "other"];
export const WINDOW_CENTRE_S = 25;
export const MIN_FINDING_PROBABILITY = 0.5;
const LABELLED_SPAN_S = 10;

export function topClass(window: Window) {
  return CLASS_KEYS.reduce((best, key) => (window[key] > window[best] ? key : best));
}

export function findingRuns(windows: Window[]): Finding[] {
  const runs: Finding[] = [];
  const inOrder = [...windows].sort((a, b) => a.window_start_s - b.window_start_s);
  for (const window of inOrder) {
    const key = topClass(window);
    if (key === "other" || window[key] < MIN_FINDING_PROBABILITY) continue;
    const centre = window.window_start_s + WINDOW_CENTRE_S;
    const start = centre - LABELLED_SPAN_S / 2;
    const end = centre + LABELLED_SPAN_S / 2;
    const previous = runs.at(-1);
    if (previous && previous.key === key && start <= previous.end_s) {
      previous.end_s = end;
      if (window[key] > previous.peak) {
        previous.peak = window[key];
        previous.peak_at_s = centre;
      }
    } else {
      runs.push({ key, start_s: start, end_s: end, peak: window[key], peak_at_s: centre });
    }
  }
  return runs;
}
