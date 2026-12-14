import { useEffect, useState } from "react";
import { api, ApiKey, Profile as ProfileData, Webhook } from "./api";
import { formatDate } from "./Viewer";

const TABS = { profile: "Profile", keys: "API keys", webhooks: "Webhooks" };
const EVENTS = ["recording.completed", "recording.failed"];
const KEY_LABELS = { active: "Active", revoked: "Revoked", expired: "Expired" };

export function Account({ tab, onDeleted }: { tab: string; onDeleted: () => void }) {
  return (
    <section>
      <h1>Account</h1>
      <nav className="tabs" aria-label="Account sections">
        {Object.entries(TABS).map(([key, label]) => (
          <a key={key} href={`#/account/${key}`} aria-current={tab === key ? "page" : undefined}>
            {label}
          </a>
        ))}
      </nav>
      {tab === "keys" ? <Keys /> : tab === "webhooks" ? <Webhooks /> : <Profile onDeleted={onDeleted} />}
    </section>
  );
}

function useLoad<T>(path: string): [T | undefined, () => void, string, (e: Error) => void] {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  const load = () =>
    api
      .get<T>(path)
      .then(setData)
      .catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, [path]);
  return [data, load, error, (e) => setError(e.message)];
}

function Secret({ label, value }: { label: string; value: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="secret" role="status">
      <p>
        <strong>{label}</strong> You won't see it again, so copy it somewhere safe now.
      </p>
      <div className="secret-row">
        <code>{value}</code>
        <button onClick={() => navigator.clipboard.writeText(value).then(() => setCopied(true))}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
    </div>
  );
}

function Profile({ onDeleted }: { onDeleted: () => void }) {
  const [profile, load, error, fail] = useLoad<ProfileData>("/v1/me");
  const [message, setMessage] = useState("");

  const changePassword = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    if (f.get("new_password") !== f.get("confirm")) return setMessage("The new passwords don't match.");
    api
      .send("PUT", "/v1/me/password", {
        current_password: f.get("current_password"),
        new_password: f.get("new_password"),
      })
      .then(() => {
        form.reset();
        setMessage("Password changed. Other sessions were logged out.");
        load();
      })
      .catch((e) => setMessage(e.message));
  };

  const deleteAccount = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!confirm("Delete your account, every recording, key and webhook? This can't be undone.")) return;
    api
      .send("POST", "/v1/me/delete", {
        password: new FormData(e.currentTarget).get("password"),
      })
      .then(onDeleted)
      .catch(fail);
  };

  if (error) return <p className="error">{error}</p>;
  if (!profile) return <p>Loading…</p>;
  return (
    <>
      <dl className="profile">
        <dt>Email</dt>
        <dd>{profile.email}</dd>
        <dt>Member since</dt>
        <dd>{formatDate(profile.created_at)}</dd>
        <dt>Active sessions</dt>
        <dd>
          {profile.sessions}{" "}
          {profile.sessions > 1 && (
            <button onClick={() => api.send("DELETE", "/v1/me/sessions").then(load).catch(fail)}>
              Log out other sessions
            </button>
          )}
        </dd>
      </dl>

      <h2>Change password</h2>
      <form className="stack" onSubmit={changePassword}>
        <input type="email" autoComplete="username" value={profile.email} readOnly hidden />
        <label>
          Current password <input name="current_password" type="password" autoComplete="current-password" required />
        </label>
        <label>
          New password (12+ characters)
          <input name="new_password" type="password" autoComplete="new-password" minLength={12} required />
        </label>
        <label>
          Repeat new password <input name="confirm" type="password" autoComplete="new-password" required />
        </label>
        {message && (
          <p className="notice" role="status">
            {message}
          </p>
        )}
        <button className="primary">Change password</button>
      </form>

      <h2>Delete account</h2>
      <form className="stack" onSubmit={deleteAccount}>
        <p className="muted">Deletes your recordings, predictions, API keys and webhooks immediately.</p>
        <label>
          Password <input name="password" type="password" autoComplete="current-password" required />
        </label>
        <button className="danger-solid">Delete account</button>
      </form>
    </>
  );
}

function Keys() {
  const [keys, load, error, fail] = useLoad<ApiKey[]>("/v1/keys");
  const [created, setCreated] = useState("");

  const create = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    api
      .send<{ key: string }>("POST", "/v1/keys", {
        name: f.get("name"),
        days: Number(f.get("days")),
      })
      .then((r) => {
        setCreated(r.key);
        load();
      })
      .catch(fail);
  };
  const revoke = (prefix: string) =>
    confirm(`Revoke eeg_${prefix}_…? Anything using it stops working.`) &&
    api.send("DELETE", `/v1/keys/${prefix}`).then(load).catch(fail);
  const state = (k: ApiKey) => (k.revoked_at ? "revoked" : new Date(k.expires_at) < new Date() ? "expired" : "active");

  return (
    <>
      <p className="muted lede">
        Send a key in the <code>X-API-Key</code> header to upload recordings and read results. Keys can't manage your
        account.
      </p>
      {error && <p className="notice error">{error}</p>}
      {created && <Secret label="Your new API key." value={created} />}
      <form className="inline" onSubmit={create}>
        <input name="name" placeholder="Name, e.g. lab server" maxLength={100} />
        <select name="days" defaultValue="90">
          {[30, 90, 180, 365].map((d) => (
            <option key={d} value={d}>
              expires in {d} days
            </option>
          ))}
        </select>
        <button className="primary">Create key</button>
      </form>
      {keys && (
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Key</th>
              <th>Created</th>
              <th>Last used</th>
              <th>Expires</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => {
              const s = state(k);
              return (
                <tr key={k.prefix}>
                  <td>{k.name || "—"}</td>
                  <td>
                    <code>eeg_{k.prefix}_…</code>
                  </td>
                  <td>{formatDate(k.created_at)}</td>
                  <td>{formatDate(k.last_used_at)}</td>
                  <td>{formatDate(k.expires_at)}</td>
                  <td>
                    <span className={`status ${s}`}>{KEY_LABELS[s]}</span>
                  </td>
                  <td>
                    {s === "active" && (
                      <button className="quiet danger" onClick={() => revoke(k.prefix)}>
                        Revoke
                      </button>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </>
  );
}

function Webhooks() {
  const [hooks, load, error, fail] = useLoad<Webhook[]>("/v1/webhooks");
  const [secret, setSecret] = useState("");

  const create = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    api
      .send<{ secret: string }>("POST", "/v1/webhooks", {
        url: f.get("url"),
        events: f.getAll("events"),
      })
      .then((r) => {
        setSecret(r.secret);
        form.reset();
        load();
      })
      .catch(fail);
  };
  const remove = (id: string) =>
    confirm("Delete this webhook?") && api.send("DELETE", `/v1/webhooks/${id}`).then(load).catch(fail);

  return (
    <>
      <p className="muted lede">
        Get a POST with JSON at your URL when a recording is ready or fails. Verify the <code>X-EEG-Signature</code>{" "}
        header with the signing secret: <code>t=&lt;unix time&gt;,v1=HMAC-SHA256(secret, "&lt;t&gt;." + body)</code>.
      </p>
      {error && <p className="notice error">{error}</p>}
      {secret && <Secret label="Signing secret for the new webhook." value={secret} />}
      <form className="inline" onSubmit={create}>
        <input name="url" type="url" placeholder="https://example.com/eeg-hook" required size={36} />
        {EVENTS.map((ev) => (
          <label key={ev}>
            <input type="checkbox" name="events" value={ev} defaultChecked /> {ev}
          </label>
        ))}
        <button className="primary">Add webhook</button>
      </form>
      {hooks && (
        <table>
          <thead>
            <tr>
              <th>URL</th>
              <th>Events</th>
              <th>Created</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {hooks.map((h) => (
              <tr key={h.id}>
                <td>
                  <code>{h.url}</code>
                </td>
                <td>{h.events.join(", ")}</td>
                <td>{formatDate(h.created_at)}</td>
                <td>
                  <button className="quiet danger" onClick={() => remove(h.id)}>
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
