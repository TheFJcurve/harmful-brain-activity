import { useEffect, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import { api, isProcessing, Predictions, Recording, Signal } from "./api";
import { Chart } from "./Chart";
import { token, useNarrow, useTheme } from "./display";
import { CLASS_KEYS, Finding, findingRuns, topClass, Window, WINDOW_CENTRE_S } from "./findings";

const SPANS = [10, 20, 120];
const GAINS = [25, 50, 100, 150, 250, 500, 1000];
const SWIPE_PX = 60;
const CHAIN_GAP_LANES = 0.6;
const TAG_STRIP_PX = 30;
const CALIBRATION_MARGIN_PX = 76;
const COMPACT_CALIBRATION_MARGIN_PX = 58;
const SANS = '"Atkinson Hyperlegible Next Variable", sans-serif';
const MONO = '"Atkinson Hyperlegible Mono Variable", monospace';
const SHORT_CHAIN_NAMES: Record<string, string> = {
  "Left temporal": "LT",
  "Left parasagittal": "LP",
  Midline: "Mid",
  "Right parasagittal": "RP",
  "Right temporal": "RT",
};

export const CLASSES: Record<string, { label: string; name: string }> = {
  seizure: { label: "Seizure", name: "Seizure" },
  lpd: { label: "LPD", name: "Lateralized periodic discharges" },
  gpd: { label: "GPD", name: "Generalized periodic discharges" },
  lrda: { label: "LRDA", name: "Lateralized rhythmic delta activity" },
  grda: { label: "GRDA", name: "Generalized rhythmic delta activity" },
  other: { label: "Other", name: "None of the above" },
};

export function Viewer({ id, onChanged }: { id: string; onChanged: () => void }) {
  const narrow = useNarrow();
  const theme = useTheme();
  const [recording, setRecording] = useState<Recording>();
  const [predictions, setPredictions] = useState<Predictions>();
  const [signal, setSignal] = useState<Signal>();
  const [start, setStart] = useState(0);
  const [span, setSpan] = useState(narrow ? 10 : 20);
  const [scale, setScale] = useState<number | "auto">("auto");
  const [chain, setChain] = useState(0);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [error, setError] = useState("");
  const swipeFrom = useRef<number | null>(null);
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
            return api.allPages<Predictions>(`/v1/recordings/${id}/predictions`).then(setPredictions);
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
      .get<Signal>(
        `/v1/recordings/${id}/signal?start_s=${start}&end_s=${start + span}&points=${points}&montage=bipolar`,
      )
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

  const windows = predictions?.items ?? [];
  const findings = useMemo(() => findingRuns(windows), [predictions]);
  const shown = useMemo(() => (signal && narrow ? oneChain(signal, chain) : signal), [signal, narrow, chain]);
  const gain = useMemo(() => (scale !== "auto" ? scale : signal ? autoGain(signal) : 150), [scale, signal]);
  const traces = useMemo(
    () => shown && traceChart(shown, gain, span, findings, narrow),
    [shown, gain, findings, narrow, theme],
  );
  const ribbon = useMemo(
    () => windows.length > 0 && ribbonChart(windows, start, span, go, narrow),
    [predictions, start, span, duration, narrow, theme],
  );
  const current = windows.length ? nearestWindow(windows, start + span / 2) : undefined;

  const remove = () => {
    if (!confirm("Delete this recording and its predictions? This can't be undone.")) return;
    api
      .send("DELETE", `/v1/recordings/${id}`)
      .then(() => {
        onChanged();
        location.hash = "#/";
      })
      .catch((e) => setError(e.message));
  };
  const renamed = (r: Recording) => {
    setRecording(r);
    onChanged();
  };
  const swipe = narrow
    ? {
        onPointerDown: (e: React.PointerEvent) => (swipeFrom.current = e.clientX),
        onPointerUp: (e: React.PointerEvent) => {
          const from = swipeFrom.current;
          swipeFrom.current = null;
          if (from === null || Math.abs(e.clientX - from) < SWIPE_PX) return;
          go(start + (e.clientX < from ? span : -span));
        },
      }
    : {};

  if (error) return <p className="notice error">{error}</p>;
  if (!recording) return <p className="muted">Loading recording…</p>;
  const end = Math.min(start + span, duration);
  const pageControls = <PageControls span={span} setSpan={setSpan} scale={scale} setScale={setScale} gain={gain} />;
  const traceArea = (
    <div className="paper" {...swipe}>
      {traces ? <Chart {...traces} /> : <p className="muted paper-wait">Loading traces…</p>}
    </div>
  );
  const notices = (
    <>
      {recording.error && <p className="notice error">{recording.error}</p>}
      {processing && <p className="notice">Scoring this recording. The page updates when it's done.</p>}
    </>
  );

  if (narrow)
    return (
      <article className="review-main">
        <header className="phone-head">
          <a href="#/recordings" className="picker" aria-label="Choose another recording">
            <strong>
              {title(recording)} <Chevron direction="down" />
            </strong>
            <span>
              <TopFinding recording={recording} /> <span className="mono muted">{formatTime(duration)}</span>
            </span>
          </a>
        </header>
        {notices}
        {ribbon && (
          <section className="timeline" aria-label="Model opinion over time">
            <Chart {...ribbon} />
            {current && <WindowLine window={current} limit={3} label={`At ${formatTime(start + span / 2)}`} />}
          </section>
        )}
        <div className="segmented chains" role="group" aria-label="Electrode chain">
          {(signal?.chains ?? []).map((c, i) => (
            <button key={c.name} aria-pressed={i === chain} onClick={() => setChain(i)} title={c.name}>
              {SHORT_CHAIN_NAMES[c.name] ?? c.name}
            </button>
          ))}
        </div>
        {signal && (
          <p className="chain-caption">
            <strong>{signal.chains[chain].name}</strong>{" "}
            <span className="muted small">
              {signal.chains[chain].channels.length} of {signal.channels.length} channels. Swipe to page.
            </span>
          </p>
        )}
        {traceArea}
        {settingsOpen && (
          <div className="thumb-sheet" role="dialog" aria-label="Page and gain">
            {pageControls}
          </div>
        )}
        <div className="thumb-row">
          <button className="icon" onClick={() => go(start - span)} disabled={start <= 0} aria-label="Previous page">
            <Chevron direction="left" />
          </button>
          <button className="range" onClick={() => setSettingsOpen(!settingsOpen)} aria-expanded={settingsOpen}>
            <span className="mono" aria-live="polite">
              {formatTime(start)} to {formatTime(end)}
            </span>
            <span className="small muted">
              {span} s page, {gain} µV per channel
            </span>
          </button>
          <button className="icon" onClick={() => go(start + span)} disabled={end >= duration} aria-label="Next page">
            <Chevron direction="right" />
          </button>
        </div>
      </article>
    );

  return (
    <article className="review-main">
      <header className="review-head">
        <div>
          <Title recording={recording} onRenamed={renamed} />
          <dl className="facts">
            <div>
              <dt>Uploaded</dt>
              <dd>{formatDate(recording.created_at)}</dd>
            </div>
            <div>
              <dt>Length</dt>
              <dd className="mono">{formatTime(duration)}</dd>
            </div>
            {recording.status !== "completed" ? (
              <div>
                <dt>Status</dt>
                <dd>
                  <Status status={recording.status} />
                </dd>
              </div>
            ) : (
              <>
                <div>
                  <dt>Windows</dt>
                  <dd className="mono">{windows.length}</dd>
                </div>
                {predictions && (
                  <div>
                    <dt>Model</dt>
                    <dd>version {predictions.model_version}</dd>
                  </div>
                )}
              </>
            )}
          </dl>
        </div>
        <Strongest recording={recording} windows={windows} />
        <button className="quiet danger" onClick={remove}>
          Delete
        </button>
      </header>
      {notices}
      {ribbon && (
        <section className="timeline" aria-label="Model opinion over time">
          <Chart {...ribbon} />
          <div className="timeline-foot">
            {current && (
              <WindowLine
                window={current}
                label={`Window centred on ${formatTime(current.window_start_s + WINDOW_CENTRE_S)}`}
              />
            )}
            <span className="muted small">Click the timeline to jump there.</span>
          </div>
        </section>
      )}
      <div className="toolbar">
        <button className="icon" onClick={() => go(start - span)} disabled={start <= 0} aria-label="Previous page">
          <Chevron direction="left" />
        </button>
        <span className="mono timecode" aria-live="polite">
          {formatTime(start)} to {formatTime(end)} <span className="muted">of {formatTime(duration)}</span>
        </span>
        <button className="icon" onClick={() => go(start + span)} disabled={end >= duration} aria-label="Next page">
          <Chevron direction="right" />
        </button>
        {pageControls}
        <span>
          <span className="muted">Montage</span> <strong>Double banana</strong>
        </span>
        <span className="muted small push">Arrow keys page through time</span>
      </div>
      {traceArea}
    </article>
  );
}

function PageControls(props: {
  span: number;
  setSpan: (s: number) => void;
  scale: number | "auto";
  setScale: (s: number | "auto") => void;
  gain: number;
}) {
  return (
    <>
      <div className="control">
        <span className="muted" id="page-length">
          Page
        </span>
        <div className="segmented" role="group" aria-labelledby="page-length">
          {SPANS.map((s) => (
            <button key={s} aria-pressed={s === props.span} onClick={() => props.setSpan(s)}>
              {s} s
            </button>
          ))}
        </div>
      </div>
      <label className="control">
        <span className="muted">Gain</span>
        <select
          value={props.scale}
          onChange={(e) => props.setScale(e.target.value === "auto" ? "auto" : +e.target.value)}
        >
          <option value="auto">Auto, {props.gain} µV per channel</option>
          {GAINS.map((g) => (
            <option key={g} value={g}>
              {g} µV per channel
            </option>
          ))}
        </select>
      </label>
    </>
  );
}

function Title({ recording, onRenamed }: { recording: Recording; onRenamed: (r: Recording) => void }) {
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState("");
  const save = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    api
      .send<Recording>("PATCH", `/v1/recordings/${recording.id}`, {
        label: new FormData(e.currentTarget).get("label"),
      })
      .then((r) => {
        setEditing(false);
        setError("");
        onRenamed(r);
      })
      .catch((e) => setError(e.message));
  };
  if (!editing)
    return (
      <div className="title-row">
        <h1>{title(recording)}</h1>
        <button className="quiet small" onClick={() => setEditing(true)}>
          Rename
        </button>
      </div>
    );
  return (
    <form className="rename" onSubmit={save}>
      <label className="visually-hidden" htmlFor="recording-label">
        Label
      </label>
      <input
        id="recording-label"
        name="label"
        defaultValue={recording.label ?? ""}
        maxLength={100}
        placeholder="Night study, bed 4"
        autoFocus
      />
      <button className="primary">Save</button>
      <button type="button" className="quiet" onClick={() => setEditing(false)}>
        Cancel
      </button>
      <p className={error ? "error small" : "muted small"}>
        {error || "Leave it empty to show the upload date. Don't use patient names or record numbers."}
      </p>
    </form>
  );
}

function Strongest({ recording, windows }: { recording: Recording; windows: Window[] }) {
  const key = recording.top_class;
  if (!key || recording.top_confidence === null || windows.length === 0) return <div />;
  const peak = windows.reduce((a, b) => (b[key] > a[key] ? b : a));
  const leading = windows.filter((w) => topClass(w) === key).length;
  return (
    <div className="strongest">
      <p className="strongest-value">
        <i style={{ background: classColor(key) }} />
        {CLASSES[key].label} <span className="mono">{percent(recording.top_confidence)}</span>
      </p>
      <p className="muted small">
        Strongest at {formatTime(peak.window_start_s + WINDOW_CENTRE_S)}. Top class in {leading} of {windows.length}{" "}
        windows.
      </p>
    </div>
  );
}

function WindowLine({ window, label, limit }: { window: Window; label: string; limit?: number }) {
  const keys = limit ? [...CLASS_KEYS].sort((a, b) => window[b] - window[a]).slice(0, limit) : CLASS_KEYS;
  return (
    <p className="window-line">
      <strong>{label}</strong>
      {keys.map((key) => (
        <span key={key} title={CLASSES[key].name}>
          <i style={{ background: classColor(key) }} />
          {CLASSES[key].label} <span className="mono muted">{percent(window[key])}</span>
        </span>
      ))}
    </p>
  );
}

export function TopFinding({ recording }: { recording: Recording }) {
  if (recording.status !== "completed" || !recording.top_class || recording.top_confidence === null)
    return <Status status={recording.status} />;
  return (
    <span className="finding" title={CLASSES[recording.top_class].name}>
      <i style={{ background: classColor(recording.top_class) }} />
      {CLASSES[recording.top_class].label}
      <span className="mono muted">{percent(recording.top_confidence)}</span>
    </span>
  );
}

export function Status({ status }: { status: Recording["status"] }) {
  const label = { queued: "Waiting", running: "Scoring", completed: "Ready", failed: "Failed" }[status];
  return <span className={`status ${status}`}>{label}</span>;
}

export function Chevron({ direction }: { direction: "left" | "right" | "down" }) {
  const path = { left: "M10 3 5 8l5 5", right: "M6 3l5 5-5 5", down: "M3 6l5 5 5-5" }[direction];
  return (
    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <path d={path} fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}

export function title(recording: Recording) {
  return recording.label ?? `Recording from ${formatDate(recording.created_at)}`;
}

export function classColor(key: string) {
  return `var(--class-${key})`;
}

function percent(p: number) {
  return `${Math.round(p * 100)}%`;
}

export function formatDate(s: string | null) {
  return s ? new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—";
}

export function formatTime(s: number) {
  const t = Math.round(s);
  const hms = [Math.floor(t / 3600), Math.floor(t / 60) % 60, t % 60];
  return (hms[0] ? hms : hms.slice(1)).map((n, i) => (i ? String(n).padStart(2, "0") : n)).join(":");
}

function nearestWindow(windows: Window[], t: number) {
  return windows.reduce((a, b) =>
    Math.abs(b.window_start_s + WINDOW_CENTRE_S - t) < Math.abs(a.window_start_s + WINDOW_CENTRE_S - t) ? b : a,
  );
}

function oneChain(signal: Signal, index: number): Signal {
  const chain = signal.chains[index];
  return {
    ...signal,
    channels: chain.channels,
    chains: [chain],
    data: chain.channels.map((name) => signal.data[signal.channels.indexOf(name)]),
  };
}

function traceChart(signal: Signal, gain: number, span: number, findings: Finding[], compact: boolean) {
  const offsets: number[] = [];
  const chainLanes: { name: string; first: number; last: number }[] = [];
  let lane = 0;
  signal.chains.forEach((chain, i) => {
    if (i) lane += CHAIN_GAP_LANES;
    const first = lane;
    chain.channels.forEach((name) => (offsets[signal.channels.indexOf(name)] = -(lane++ * gain)));
    chainLanes.push({ name: chain.name, first, last: lane - 1 });
  });
  const x = signal.data[0].map((_, i) => signal.start_s + i * signal.step_s);
  const ys = signal.data.map((row, c) => {
    const centre = median(row) - offsets[c];
    return row.map((v) => (v === null ? null : v - centre));
  });
  const colours = { ink: token("trace"), muted: token("muted"), grid1: token("grid-1"), grid5: token("grid-5") };
  const minorStep = span <= 30 ? 1 : 5;
  const lanePx = compact ? 88 : 26;
  const options: Omit<uPlot.Options, "width"> = {
    height: lanePx * (lane + 0.2) + TAG_STRIP_PX + 28,
    padding: [TAG_STRIP_PX, compact ? COMPACT_CALIBRATION_MARGIN_PX : CALIBRATION_MARGIN_PX, 0, compact ? 0 : 26],
    legend: { show: false },
    cursor: { y: false, points: { show: false }, drag: { x: false, y: false } },
    scales: {
      x: { time: false, range: [signal.start_s, signal.start_s + span] },
      y: { range: [-(lane - 0.4) * gain, 0.6 * gain] },
    },
    axes: [
      {
        scale: "x",
        side: 2,
        grid: { stroke: colours.grid1, width: 1 },
        ticks: { show: false },
        incrs: [minorStep],
        values: (_, ticks) => ticks.map(() => ""),
        size: 0,
      },
      {
        scale: "x",
        side: 2,
        stroke: colours.muted,
        font: `11px ${MONO}`,
        grid: { stroke: colours.grid5, width: 1 },
        ticks: { show: false },
        incrs: [minorStep * 5],
        values: (_, ticks) => ticks.map(formatTime),
        size: 26,
      },
      {
        scale: "y",
        side: 3,
        stroke: colours.muted,
        font: `11px ${MONO}`,
        grid: { show: false },
        ticks: { show: false },
        splits: () => offsets,
        values: () => signal.channels,
        size: compact ? 48 : 60,
        gap: 6,
      },
    ],
    series: [
      {},
      ...signal.channels.map((label) => ({ label, stroke: colours.ink, width: 1, points: { show: false } })),
    ],
    hooks: {
      drawClear: [(u: uPlot) => findingBands(u, findings)],
      draw: [
        (u: uPlot) => findingTags(u, findings, compact),
        (u: uPlot) => calibrationMark(u, gain, colours.ink),
        (u: uPlot) => compact || chainLabels(u, chainLanes, gain, colours.muted),
      ],
    },
  };
  return { options, data: [x, ...ys] as uPlot.AlignedData };
}

function visibleFindings(u: uPlot, findings: Finding[]) {
  const [min, max] = [u.scales.x.min!, u.scales.x.max!];
  return findings.filter((f) => f.end_s > min && f.start_s < max);
}

function findingBands(u: uPlot, findings: Finding[]) {
  const { ctx, bbox } = u;
  ctx.save();
  for (const f of visibleFindings(u, findings)) {
    const colour = token(`class-${f.key}`);
    const x0 = Math.max(u.valToPos(f.start_s, "x", true), bbox.left);
    const x1 = Math.min(u.valToPos(f.end_s, "x", true), bbox.left + bbox.width);
    ctx.globalAlpha = Number(token("band-alpha"));
    ctx.fillStyle = colour;
    ctx.fillRect(x0, bbox.top, x1 - x0, bbox.height);
    if (f.start_s >= u.scales.x.min!) {
      ctx.globalAlpha = 1;
      ctx.fillRect(x0, bbox.top, 2 * devicePixelRatio, bbox.height);
    }
  }
  ctx.restore();
}

function findingTags(u: uPlot, findings: Finding[], compact: boolean) {
  const { ctx, bbox } = u;
  const pr = devicePixelRatio;
  ctx.save();
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const f of visibleFindings(u, findings)) {
    const colour = token(`class-${f.key}`);
    const x = Math.max(u.valToPos(f.start_s, "x", true), bbox.left);
    const y = bbox.top - 15 * pr;
    const tag = `${CLASSES[f.key].label} ${percent(f.peak)}`;
    ctx.font = `700 ${12 * pr}px ${SANS}`;
    const tagWidth = ctx.measureText(tag).width + 12 * pr;
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.roundRect(x, y - 10 * pr, tagWidth, 20 * pr, 3 * pr);
    ctx.fill();
    ctx.fillStyle = token("on-class");
    ctx.fillText(tag, x + 6 * pr, y);
    const note = compact
      ? `from ${formatTime(f.start_s)}`
      : `Model finding from ${formatTime(f.start_s)}, strongest at ${formatTime(f.peak_at_s)}`;
    ctx.font = `700 ${12 * pr}px ${SANS}`;
    ctx.fillStyle = colour;
    ctx.fillText(note, x + tagWidth + 8 * pr, y);
  }
  ctx.restore();
}

function chainLabels(u: uPlot, chains: { name: string; first: number; last: number }[], gain: number, colour: string) {
  const { ctx } = u;
  const pr = devicePixelRatio;
  ctx.save();
  ctx.fillStyle = colour;
  ctx.strokeStyle = colour;
  ctx.font = `${11 * pr}px ${SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const chain of chains) {
    const top = u.valToPos(-(chain.first - 0.45) * gain, "y", true);
    const bottom = u.valToPos(-(chain.last + 0.45) * gain, "y", true);
    ctx.fillRect(20 * pr, top, 1 * pr, bottom - top);
    ctx.save();
    ctx.translate(11 * pr, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(chain.name, 0, 0);
    ctx.restore();
  }
  ctx.restore();
}

function calibrationMark(u: uPlot, gain: number, colour: string) {
  const { ctx, bbox } = u;
  const pr = devicePixelRatio;
  const x = bbox.left + bbox.width + 14 * pr;
  const top = bbox.top + 8 * pr;
  const height = u.valToPos(0, "y", true) - u.valToPos(gain, "y", true);
  const oneSecond = u.valToPos(u.scales.x.min! + 1, "x", true) - u.valToPos(u.scales.x.min!, "x", true);
  ctx.save();
  ctx.strokeStyle = colour;
  ctx.lineWidth = 1.5 * pr;
  ctx.beginPath();
  ctx.moveTo(x, top);
  ctx.lineTo(x, top + height);
  ctx.lineTo(x + oneSecond, top + height);
  ctx.stroke();
  ctx.fillStyle = colour;
  ctx.font = `${11 * pr}px ${MONO}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(`${gain} µV`, x, top + height + 6 * pr);
  ctx.fillText("1 s", x, top + height + 20 * pr);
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

function ribbonChart(windows: Window[], start: number, span: number, go: (s: number) => void, compact: boolean) {
  const sums: number[][] = [];
  CLASS_KEYS.forEach((k, i) => sums.push(windows.map((w, j) => w[k] + (i ? sums[i - 1][j] : 0))));
  const tallestFirst = CLASS_KEYS.map((_, i) => CLASS_KEYS.length - 1 - i);
  const pr = devicePixelRatio;
  const options: Omit<uPlot.Options, "width"> = {
    height: compact ? 72 : 92,
    padding: [4, 14, 0, 14],
    legend: { show: false },
    cursor: { y: false, points: { show: false }, drag: { x: false, y: false } },
    scales: { x: { time: false }, y: { range: [0, 1] } },
    axes: [
      {
        stroke: token("muted"),
        font: `11px ${MONO}`,
        grid: { show: false },
        ticks: { show: false },
        size: 24,
        values: (_, t) => t.map(formatTime),
      },
      { show: false },
    ],
    series: [
      {},
      ...tallestFirst.map((i) => {
        const colour = token(`class-${CLASS_KEYS[i]}`);
        return { stroke: colour, fill: colour, points: { show: false }, paths: uPlot.paths.stepped!({ align: 1 }) };
      }),
    ],
    hooks: {
      draw: [
        (u: uPlot) => {
          const [x0, x1] = [u.valToPos(start, "x", true), u.valToPos(start + span, "x", true)];
          const width = Math.max(x1 - x0, 4 * pr);
          u.ctx.save();
          u.ctx.globalAlpha = 0.45;
          u.ctx.fillStyle = token("surface");
          u.ctx.fillRect(x0, u.bbox.top, width, u.bbox.height);
          u.ctx.globalAlpha = 1;
          u.ctx.strokeStyle = token("ink");
          u.ctx.lineWidth = 2 * pr;
          u.ctx.strokeRect(x0, u.bbox.top, width, u.bbox.height);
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
  return { options, data: [x, ...tallestFirst.map((i) => sums[i])] as uPlot.AlignedData };
}
