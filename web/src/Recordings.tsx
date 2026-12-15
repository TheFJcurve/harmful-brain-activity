import { useRef, useState } from "react";
import { api, Recording } from "./api";
import { formatTime, title, TopFinding } from "./Viewer";

export function Recordings(props: { recordings: Recording[]; current?: string; onUpload: () => void }) {
  return (
    <aside className="rail" aria-label="Recordings">
      <div className="rail-head">
        <h2>Recordings</h2>
        <span className="mono muted">{props.recordings.length}</span>
      </div>
      <Upload onUpload={props.onUpload} />
      {props.recordings.length ? (
        <ul className="recording-list">
          {props.recordings.map((r) => (
            <li key={r.id}>
              <a href={`#/recordings/${r.id}`} aria-current={r.id === props.current ? "page" : undefined}>
                <strong>{title(r)}</strong>
                <span className="muted small">
                  {shortDate(r.created_at)} <span className="mono">{formatTime(r.duration_s)}</span>
                </span>
                <TopFinding recording={r} />
                {r.error && <span className="small row-error">{r.error}</span>}
              </a>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted rail-empty">No recordings yet. Upload one to see its traces and the model's opinion.</p>
      )}
      <p className="muted small rail-foot">Recordings are encrypted at rest and deleted after 30 days.</p>
    </aside>
  );
}

function Upload({ onUpload }: { onUpload: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [label, setLabel] = useState("");
  const [status, setStatus] = useState<{ text: string; error?: boolean }>();
  const [over, setOver] = useState(false);

  const upload = (file?: File) => {
    if (!file) return;
    setStatus({ text: "Uploading…" });
    api
      .upload<{ id: string }>("/v1/recordings", file, label)
      .then((r) => {
        setStatus({ text: "Uploaded. Scoring takes about a minute." });
        setLabel("");
        onUpload();
        location.hash = `#/recordings/${r.id}`;
      })
      .catch((e) => setStatus({ text: e.message, error: true }))
      .finally(() => (input.current!.value = ""));
  };

  return (
    <div
      className={`upload${over ? " over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        upload(e.dataTransfer.files[0]);
      }}
    >
      <label className="field">
        <span>Label, optional</span>
        <input
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          maxLength={100}
          placeholder="Night study, bed 4"
        />
      </label>
      <button className="primary wide" onClick={() => input.current!.click()}>
        Upload a recording
      </button>
      <input
        ref={input}
        type="file"
        accept=".parquet,.edf"
        className="visually-hidden"
        tabIndex={-1}
        aria-hidden="true"
        onChange={(e) => upload(e.target.files?.[0])}
      />
      {status && (
        <p className={status.error ? "error small" : "small"} role="status">
          {status.text}
        </p>
      )}
    </div>
  );
}

function shortDate(s: string) {
  return new Date(s).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}
