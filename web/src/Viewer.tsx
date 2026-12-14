import { useEffect, useMemo, useState } from "react";
import uPlot from "uplot";
import { api, isProcessing, Predictions, Recording, Signal, Window } from "./api";
import { Chart } from "./Chart";

const SPANS = [10, 20, 30, 60, 120];
const GAINS = [25, 50, 100, 150, 250, 500, 1000];
const INK = "#1c2a39";
const GRID = "#d3e0db";
const MUTED = "#5a6a77";
const LANE_PX = 24;
const FIRST_ELECTRODE_OF_EACH_CHAIN = new Set([4, 8, 11, 15]);
const WINDOW_CENTRE_S = 25;

export const CLASSES: Record<string, { label: string; name: string; color: string }> = {
  seizure: { label: "Seizure", name: "Seizure", color: "#c8261e" },
  lpd: {
    label: "LPD",
    name: "Lateralized periodic discharges",
    color: "#e07b00",
  },
  gpd: {
    label: "GPD",
    name: "Generalized periodic discharges",
    color: "#8e44ad",
  },
  lrda: {
    label: "LRDA",
    name: "Lateralized rhythmic delta activity",
    color: "#1f6fb4",
  },
  grda: {
    label: "GRDA",
    name: "Generalized rhythmic delta activity",
    color: "#10958f",
  },
  other: { label: "Other", name: "None of the above", color: "#a3adb4" },
};

export function Viewer({ id }: { id: string }) {
  const [recording, setRecording] = useState<Recording>();
  const [predictions, setPredictions] = useState<Predictions>();
  const [signal, setSignal] = useState<Signal>();
  const [start, setStart] = useState(0);
  const [span, setSpan] = useState(20);
  const [scale, setScale] = useState<number | "auto">("auto");
  const [error, setError] = useState("");
  const duration = recording?.duration_s ?? 0;
  const go = (s: number) => setStart(Math.max(0, Math.min(Math.round(s), Math.floor(duration - span))));
  const processing = !recording || isProcessing(recording);

  useEffect(() => {
    const load = () =>
      api
        .get<Recording>(`/v1/recordings/${id}`)
        .then((r) => {
          setRecording(r);
          if (r.status === "completed")
            return api.get<Predictions>(`/v1/recordings/${id}/predictions`).then(setPredictions);
        })
        .catch((e) => setError(e.message));
    load();
    if (!processing) return;
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, [id, processing]);

  useEffect(() => {
    if (!recording) return;
    const points = Math.min(5000, Math.round(innerWidth * 2));
    api
      .get<Signal>(`/v1/recordings/${id}/signal?start_s=${start}&end_s=${start + span}&points=${points}`)
      .then(setSignal)
      .catch((e) => setError(e.message));
  }, [id, !!recording, start, span]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.closest("input, select, textarea")) return;
      if (e.key === "ArrowRight") go(start + span);
      if (e.key === "ArrowLeft") go(start - span);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [start, span, duration]);

  const gain = useMemo(() => (scale !== "auto" ? scale : signal ? autoGain(signal) : 150), [scale, signal]);
  const traces = useMemo(() => signal && traceChart(signal, gain, span), [signal, gain]);
  const ribbon = useMemo(
    () => predictions?.windows.length && ribbonChart(predictions.windows, start, span, go),
    [predictions, start, span, duration],
  );
  const current = predictions?.windows.length ? nearestWindow(predictions.windows, start + span / 2) : undefined;

  const remove = () => {
    if (!confirm("Delete this recording and its predictions? This can't be undone.")) return;
    api
      .send("DELETE", `/v1/recordings/${id}`)
      .then(() => (location.hash = "#/"))
      .catch((e) => setError(e.message));
  };

  if (error) return <p className="notice error">{error}</p>;
  if (!recording) return <p className="muted">Loading recording…</p>;
  return (
    <article>
      <header className="review-head">
        <div>
          <h1>Recording from {formatDate(recording.created_at)}</h1>
          <dl className="facts">
            <div>
              <dt>Length</dt>
              <dd className="mono">{formatTime(duration)}</dd>
            </div>
            <div>
              <dt>Status</dt>
              <dd>
                <Status status={recording.status} />
              </dd>
            </div>
            {predictions && (
              <div>
                <dt>Model</dt>
                <dd>version {predictions.model_version}</dd>
              </div>
            )}
          </dl>
        </div>
        <button className="quiet danger" onClick={remove}>
          Delete recording
        </button>
      </header>

      {recording.error && <p className="notice error">{recording.error}</p>}
      {processing && <p className="notice">Scoring this recording. The page updates when it's done.</p>}

      {ribbon && predictions && (
        <section className="opinion" aria-label="Model opinion over time">
          <Summary windows={predictions.windows} />
          <Chart {...ribbon} />
          <ul className="legend">
            {Object.entries(CLASSES).map(([key, c]) => (
              <li key={key} title={c.name}>
                <i style={{ background: c.color }} />
                {c.label}
                {current && <span className="mono">{Math.round(current[key] * 100)}%</span>}
              </li>
            ))}
          </ul>
          <p className="muted small">
            Each step is one 50 s window. Percentages are for the window centred on the page below. Click the ribbon to
            jump there.
          </p>
        </section>
      )}

      <div className="transport">
        <button onClick={() => go(start - span)} disabled={start <= 0} aria-label="Previous page">
          ◀
        </button>
        <span className="mono timecode" aria-live="polite">
          {formatTime(start)} – {formatTime(Math.min(start + span, duration))}
        </span>
        <button onClick={() => go(start + span)} disabled={start + span >= duration} aria-label="Next page">
          ▶
        </button>
        <div className="segmented" role="group" aria-label="Page length">
          {SPANS.map((s) => (
            <button key={s} aria-pressed={s === span} onClick={() => setSpan(s)}>
              {s} s
            </button>
          ))}
        </div>
        <label>
          Scale
          <select value={scale} onChange={(e) => setScale(e.target.value === "auto" ? "auto" : +e.target.value)}>
            <option value="auto">Auto ({gain} µV per trace)</option>
            {GAINS.map((g) => (
              <option key={g} value={g}>
                {g} µV per trace
              </option>
            ))}
          </select>
        </label>
        <span className="muted small">Arrow keys page through</span>
      </div>
      <div className="paper">{traces && <Chart {...traces} />}</div>
    </article>
  );
}

export function Status({ status }: { status: Recording["status"] }) {
  const label = {
    queued: "Waiting",
    running: "Scoring",
    completed: "Ready",
    failed: "Failed",
  }[status];
  return <span className={`status ${status}`}>{label}</span>;
}

export function formatDate(s: string | null) {
  return s
    ? new Date(s).toLocaleString(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      })
    : "—";
}

export function formatTime(s: number) {
  const t = Math.round(s);
  const hms = [Math.floor(t / 3600), Math.floor(t / 60) % 60, t % 60];
  return (hms[0] ? hms : hms.slice(1)).map((n, i) => (i ? String(n).padStart(2, "0") : n)).join(":");
}

function Summary({ windows }: { windows: Window[] }) {
  const keys = Object.keys(CLASSES);
  const top = windows.map((w) => keys.reduce((a, b) => (w[b] > w[a] ? b : a)));
  const [lead, n] = keys.map((k) => [k, top.filter((t) => t === k).length] as const).sort((a, b) => b[1] - a[1])[0];
  return (
    <p className="summary">
      Most likely <strong style={{ color: CLASSES[lead].color }}>{CLASSES[lead].name.toLowerCase()}</strong>, the top
      class in {n} of {windows.length} windows.
    </p>
  );
}

function nearestWindow(windows: Window[], t: number) {
  return windows.reduce((a, b) =>
    Math.abs(b.window_start_s + WINDOW_CENTRE_S - t) < Math.abs(a.window_start_s + WINDOW_CENTRE_S - t) ? b : a,
  );
}

function traceChart(signal: Signal, gain: number, span: number) {
  let lane = 0;
  const offsets = signal.channels.map((_, c) => {
    if (FIRST_ELECTRODE_OF_EACH_CHAIN.has(c)) lane += 0.6;
    return -(lane++ * gain);
  });
  const x = signal.data[0].map((_, i) => signal.start_s + i * signal.step_s);
  const ys = signal.data.map((row, c) => {
    const centre = median(row) - offsets[c];
    return row.map((v) => (v === null ? null : v - centre));
  });
  const step = span <= 30 ? 1 : 5;
  const options: Omit<uPlot.Options, "width"> = {
    height: LANE_PX * (lane + 0.6) + 30,
    legend: { show: false },
    cursor: { y: false, points: { show: false } },
    scales: {
      x: { time: false },
      y: { range: [-(lane - 0.3) * gain, 0.7 * gain] },
    },
    axes: [
      {
        stroke: MUTED,
        grid: { stroke: GRID, width: 1 },
        ticks: { show: false },
        incrs: [step],
        values: (_, ticks) => ticks.map((t) => (t % (step * 5) === 0 ? formatTime(t) : "")),
      },
      {
        stroke: MUTED,
        grid: { show: false },
        ticks: { show: false },
        splits: () => offsets,
        values: () => signal.channels,
        size: 40,
        gap: 6,
      },
    ],
    series: [
      {},
      ...signal.channels.map((label) => ({
        label,
        stroke: INK,
        width: 1,
        points: { show: false },
      })),
    ],
    hooks: { draw: [(u: uPlot) => calibrationBar(u, gain)] },
  };
  return { options, data: [x, ...ys] as uPlot.AlignedData };
}

function calibrationBar(u: uPlot, gain: number) {
  const { ctx, bbox } = u;
  const pr = devicePixelRatio;
  const x = bbox.left + bbox.width - 14 * pr;
  const [top, bottom] = [u.valToPos(0.6 * gain, "y", true), u.valToPos(-0.4 * gain, "y", true)];
  ctx.save();
  ctx.fillStyle = "rgba(238, 243, 241, 0.9)";
  ctx.fillRect(x - 70 * pr, top - 4 * pr, 76 * pr, bottom - top + 8 * pr);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 2 * pr;
  ctx.beginPath();
  ctx.moveTo(x, bottom);
  ctx.lineTo(x, top);
  ctx.stroke();
  ctx.fillStyle = INK;
  ctx.font = `${12 * pr}px "Atkinson Hyperlegible Next Variable", sans-serif`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(`${gain} µV`, x - 6 * pr, (top + bottom) / 2);
  ctx.restore();
}

function autoGain(signal: Signal) {
  const spreads = signal.data.map((row) => {
    const v = sortedValues(row);
    return v.length ? v[Math.floor(v.length * 0.95)] - v[Math.floor(v.length * 0.05)] : 0;
  });
  const typical = spreads.sort((a, b) => a - b)[spreads.length >> 1];
  return GAINS.find((g) => g >= typical * 0.8) ?? GAINS[GAINS.length - 1];
}

function sortedValues(row: (number | null)[]) {
  return row.filter((v): v is number => v !== null).sort((a, b) => a - b);
}

function median(row: (number | null)[]) {
  const values = sortedValues(row);
  return values.length ? values[values.length >> 1] : 0;
}

function ribbonChart(windows: Window[], start: number, span: number, go: (s: number) => void) {
  const keys = Object.keys(CLASSES);
  const sums: number[][] = [];
  keys.forEach((k, i) => sums.push(windows.map((w, j) => w[k] + (i ? sums[i - 1][j] : 0))));
  const tallestFirst = keys.map((_, i) => keys.length - 1 - i);
  const options: Omit<uPlot.Options, "width"> = {
    height: 120,
    legend: { show: false },
    cursor: { y: false, points: { show: false } },
    scales: { x: { time: false }, y: { range: [0, 1] } },
    axes: [
      {
        stroke: MUTED,
        grid: { show: false },
        ticks: { show: false },
        size: 28,
        values: (_, t) => t.map(formatTime),
      },
      { show: false },
    ],
    series: [
      {},
      ...tallestFirst.map((i) => ({
        stroke: CLASSES[keys[i]].color,
        fill: CLASSES[keys[i]].color,
        points: { show: false },
        paths: uPlot.paths.stepped!({ align: 1 }),
      })),
    ],
    hooks: {
      draw: [
        (u: uPlot) => {
          const [x0, x1] = [u.valToPos(start, "x", true), u.valToPos(start + span, "x", true)];
          const w = Math.max(x1 - x0, 3 * devicePixelRatio);
          u.ctx.save();
          u.ctx.fillStyle = "rgba(255, 255, 255, 0.4)";
          u.ctx.fillRect(x0, u.bbox.top, w, u.bbox.height);
          u.ctx.strokeStyle = INK;
          u.ctx.lineWidth = 2 * devicePixelRatio;
          u.ctx.strokeRect(x0, u.bbox.top, w, u.bbox.height);
          u.ctx.restore();
        },
      ],
      ready: [
        (u: uPlot) =>
          u.over.addEventListener(
            "click",
            () => u.cursor.left != null && go(u.posToVal(u.cursor.left, "x") - span / 2),
          ),
      ],
    },
  };
  const x = windows.map((w) => w.window_start_s + WINDOW_CENTRE_S);
  return {
    options,
    data: [x, ...tallestFirst.map((i) => sums[i])] as uPlot.AlignedData,
  };
}
