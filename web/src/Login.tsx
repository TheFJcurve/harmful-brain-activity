import { useState } from "react";
import { api, Unauthorized } from "./api";

const RIBBON = [
  ["other", 0.12],
  ["seizure", 0.5],
  ["lpd", 0.08],
  ["lrda", 0.3],
] as const;

export function Mark() {
  return (
    <svg viewBox="0 0 32 16" width="28" height="14" aria-hidden="true" className="mark">
      <path d="M0 9h6l2-6 3 12 3-10 2 5 2-2h14" fill="none" stroke="currentColor" strokeWidth="1.8" />
    </svg>
  );
}

function spikeWaveTrace(width: number, mid: number, seed: number) {
  let d = `M0 ${mid}`;
  for (let x = 0; x <= width; x += 2) {
    const burst = x > width * 0.5;
    const t = x / 40;
    const y = burst
      ? 14 * Math.sin(t * 3 * Math.PI) ** 9 * 1.6 + 8 * Math.sin(t * 3 * Math.PI + 2)
      : 4 * Math.sin(t * 2.1 + seed) + 3 * Math.sin(t * 5.3 + seed * 2) + 2 * Math.sin(t * 11 + seed);
    d += ` L${x} ${(mid - y).toFixed(1)}`;
  }
  return d;
}

export function Login({ onLogin }: { onLogin: () => void }) {
  const [error, setError] = useState("");
  const submit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    api
      .send("POST", "/v1/session", { email: form.get("email"), password: form.get("password") })
      .then(onLogin)
      .catch((e) =>
        setError(
          e instanceof Unauthorized
            ? "That email and password don't match an account. Check both and try again."
            : e.message,
        ),
      );
  };
  return (
    <div className="entry">
      <section className="entry-story">
        <p className="wordmark">
          <Mark />
          EEG review
        </p>
        <h1>The EEG is the evidence. The model is a second reader that shows you where to look.</h1>
        <p className="muted">
          Upload a scalp recording, get the probability of seizure, LPD, GPD, LRDA, GRDA or other for every 50 s window,
          then confirm each finding on the traces.
        </p>
        <div className="entry-ribbon" aria-hidden="true">
          {RIBBON.map(([key, share], i) => (
            <span key={i} style={{ flexGrow: share, background: `var(--class-${key})` }} />
          ))}
        </div>
        <div className="entry-traces" aria-hidden="true">
          <svg viewBox="0 0 640 400" preserveAspectRatio="none">
            {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
              <path key={i} d={spikeWaveTrace(640, 28 + i * 48, i * 1.7)} />
            ))}
          </svg>
        </div>
      </section>
      <form className="entry-form" onSubmit={submit}>
        <h2>Sign in</h2>
        <p className="muted">Use the email and password your administrator set up for you.</p>
        <label className="field">
          <span>Email</span>
          <input name="email" type="email" autoComplete="username" required autoFocus />
        </label>
        <label className="field">
          <span>Password</span>
          <input name="password" type="password" autoComplete="current-password" required />
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button className="primary wide">Sign in</button>
        <p className="muted small">
          There is no sign-up. To get an account or reset a password, ask your administrator.
        </p>
        <p className="muted small">Recordings are encrypted at rest and deleted after 30 days.</p>
      </form>
    </div>
  );
}
