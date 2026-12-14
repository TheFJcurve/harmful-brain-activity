import { useEffect, useRef, useState } from "react";
import { Account } from "./Account";
import { api, isProcessing, Recording, Unauthorized } from "./api";
import { CLASSES, formatDate, formatTime, Status, Viewer } from "./Viewer";

export function App() {
  const [recordings, setRecordings] = useState<Recording[] | "login" | null>(null);
  const [hash, setHash] = useState(location.hash);
  const [error, setError] = useState("");

  const load = () =>
    api
      .get<Recording[]>("/v1/recordings")
      .then((r) => {
        setRecordings(r);
        setError("");
      })
      .catch((e) => e instanceof Unauthorized || setError(e.message));

  useEffect(() => {
    load();
    const onHash = () => {
      setHash(location.hash);
      load();
      scrollTo(0, 0);
    };
    addEventListener("hashchange", onHash);
    const stopListening = api.onSignedOut(() => setRecordings("login"));
    return () => {
      removeEventListener("hashchange", onHash);
      stopListening();
    };
  }, []);

  const onList = !/^#\/(recordings\/|account)/.test(hash);
  const processing = onList && Array.isArray(recordings) && recordings.some(isProcessing);
  useEffect(() => {
    if (!processing) return;
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, [processing]);

  const logout = () => api.send("DELETE", "/v1/session").then(() => setRecordings("login"));

  if (recordings === "login") return <Login onLogin={load} />;
  const id = hash.match(/^#\/recordings\/([\w-]+)$/)?.[1];
  const account = hash.match(/^#\/account(?:\/(\w+))?$/);
  const here = account ? "account" : "recordings";
  return (
    <>
      <header className="bar">
        <a href="#/" className="wordmark" aria-label="EEG review home">
          <Mark />
          <span>EEG review</span>
        </a>
        <nav aria-label="Main">
          <a href="#/" aria-current={here === "recordings" ? "page" : undefined}>
            Recordings
          </a>
          <a href="#/account" aria-current={here === "account" ? "page" : undefined}>
            Account
          </a>
        </nav>
        {recordings && (
          <button className="quiet" onClick={logout}>
            Log out
          </button>
        )}
      </header>
      <main>
        {error && <p className="notice error">{error}</p>}
        {account ? (
          <Account tab={account[1] ?? "profile"} onDeleted={() => setRecordings("login")} />
        ) : id ? (
          <Viewer id={id} />
        ) : (
          recordings && <List recordings={recordings} onUpload={load} />
        )}
      </main>
    </>
  );
}

function Mark() {
  return (
    <svg viewBox="0 0 32 16" width="32" height="16" aria-hidden="true">
      <path d="M0 9h6l2-6 3 12 3-10 2 5 2-2h14" fill="none" stroke="currentColor" strokeWidth="1.8" />
    </svg>
  );
}

function spikeWaveTrace(width: number, mid: number, seed: number) {
  let d = `M0 ${mid}`;
  for (let x = 0; x <= width; x += 2) {
    const burst = x > width * 0.42 && x < width * 0.78;
    const t = x / 40;
    const y = burst
      ? 16 * Math.sin(t * 3 * Math.PI) ** 9 * 1.6 + 9 * Math.sin(t * 3 * Math.PI + 2)
      : 4 * Math.sin(t * 2.1 + seed) + 3 * Math.sin(t * 5.3 + seed * 2) + 2 * Math.sin(t * 11 + seed);
    d += ` L${x} ${(mid - y).toFixed(1)}`;
  }
  return d;
}

function Login({ onLogin }: { onLogin: () => void }) {
  const [error, setError] = useState("");
  const submit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    api
      .send("POST", "/v1/session", {
        email: form.get("email"),
        password: form.get("password"),
      })
      .then(onLogin)
      .catch((e) =>
        setError(e instanceof Unauthorized ? "That email and password don't match an account." : e.message),
      );
  };
  return (
    <div className="entry">
      <div className="entry-art" aria-hidden="true">
        <svg viewBox="0 0 640 360" preserveAspectRatio="none">
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <path key={i} d={spikeWaveTrace(640, 50 + i * 52, i * 1.7)} />
          ))}
        </svg>
      </div>
      <form className="entry-form" onSubmit={submit}>
        <p className="wordmark">
          <Mark />
          EEG review
        </p>
        <h1>Read EEG with a second opinion on seizures and periodic patterns.</h1>
        <label>
          Email
          <input name="email" type="email" autoComplete="username" required autoFocus />
        </label>
        <label>
          Password
          <input name="password" type="password" autoComplete="current-password" required />
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button className="primary">Log in</button>
        <p className="muted small">Accounts are created by your administrator.</p>
      </form>
    </div>
  );
}

function List({ recordings, onUpload }: { recordings: Recording[]; onUpload: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [status, setStatus] = useState<{ text: string; error?: boolean }>();
  const [over, setOver] = useState(false);

  const upload = (file?: File) => {
    if (!file) return;
    setStatus({ text: `Uploading ${file.name}…` });
    api
      .upload("/v1/recordings", file)
      .then(() => {
        setStatus({
          text: `${file.name} uploaded. Scoring takes about a minute.`,
        });
        onUpload();
      })
      .catch((e) => setStatus({ text: e.message, error: true }))
      .finally(() => (input.current!.value = ""));
  };

  return (
    <section>
      <h1>Recordings</h1>
      <label
        className={`drop${over ? " over" : ""}`}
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
        <input
          ref={input}
          type="file"
          accept=".parquet,.edf"
          className="visually-hidden"
          onChange={(e) => upload(e.target.files?.[0])}
        />
        <strong>Upload a recording</strong>
        <span>Drop a file here or choose one. Parquet in the Kaggle layout or EDF, up to 100 MB and 4 hours.</span>
      </label>
      {status && (
        <p className={status.error ? "notice error" : "notice"} role="status">
          {status.text}
        </p>
      )}
      {recordings.length ? (
        <table>
          <thead>
            <tr>
              <th>Uploaded</th>
              <th>Length</th>
              <th>Status</th>
              <th>Strongest finding</th>
            </tr>
          </thead>
          <tbody>
            {recordings.map((r) => (
              <tr key={r.id} className="link" onClick={() => (location.hash = `#/recordings/${r.id}`)}>
                <td>
                  <a href={`#/recordings/${r.id}`}>{formatDate(r.created_at)}</a>
                </td>
                <td className="mono">{formatTime(r.duration_s)}</td>
                <td>
                  <Status status={r.status} />
                </td>
                <td>
                  <TopFinding recording={r} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="muted">No recordings yet. Upload one to see its traces and the model's opinion.</p>
      )}
      <p className="muted small">Recordings are encrypted at rest and deleted automatically after 30 days.</p>
    </section>
  );
}

function TopFinding({ recording }: { recording: Recording }) {
  if (recording.status !== "completed" || !recording.top_class || recording.top_confidence === null) {
    return <span className="muted">—</span>;
  }
  const finding = CLASSES[recording.top_class];
  const percent = Math.round(recording.top_confidence * 100);
  return (
    <span className="finding" title={finding.name}>
      <i style={{ background: finding.color }} />
      {finding.label}
      <span className="mono">{percent}%</span>
    </span>
  );
}
