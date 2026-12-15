import { useEffect, useState } from "react";
import { api, ApiKey, Profile } from "./api";
import { chooseTheme, savedTheme, ThemeChoice } from "./display";
import { formatDate } from "./Viewer";

const THEMES: Record<ThemeChoice, string> = { system: "Match this device", light: "Light", dark: "Dark" };
const EXPIRY_WARNING_DAYS = 30;
const DAY_MS = 86_400_000;

export function useLoad<T>(
  path: string,
  fetchData: (path: string) => Promise<T> = (p) => api.get<T>(p),
): [T | undefined, () => void, string, (e: Error) => void] {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  const load = () =>
    fetchData(path)
      .then(setData)
      .catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, [path]);
  return [data, load, error, (e) => setError(e.message)];
}

export function Secret({ title, detail, value }: { title: string; detail: string; value: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="secret" role="status">
      <p>
        <strong>{title}</strong>
      </p>
      <p className="muted small">{detail}</p>
      <div className="secret-row">
        <code>{value}</code>
        <button onClick={() => navigator.clipboard.writeText(value).then(() => setCopied(true))}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
    </div>
  );
}

export function Account(props: {
  profile: Profile;
  onChanged: () => void;
  onDeleted: () => void;
  onLogout: () => void;
}) {
  return (
    <section className="account">
      <h1>Account</h1>
      <div className="columns">
        <div>
          <ProfileSection {...props} />
          <PasswordSection onChanged={props.onChanged} email={props.profile.email} />
        </div>
        <div>
          <Keys />
          <DeleteSection onDeleted={props.onDeleted} />
        </div>
      </div>
    </section>
  );
}

function ProfileSection({
  profile,
  onChanged,
  onLogout,
}: {
  profile: Profile;
  onChanged: () => void;
  onLogout: () => void;
}) {
  const [theme, setTheme] = useState(savedTheme());
  const [error, setError] = useState("");
  const pick = (choice: ThemeChoice) => {
    chooseTheme(choice);
    setTheme(choice);
  };
  const signOutOthers = () =>
    api
      .send("DELETE", "/v1/me/sessions")
      .then(onChanged)
      .catch((e) => setError(e.message));
  return (
    <>
      <section className="panel">
        <h2>Profile</h2>
        <dl className="pairs">
          <dt>Email</dt>
          <dd>{profile.email}</dd>
          <dt>Member since</dt>
          <dd>{formatDate(profile.created_at)}</dd>
          <dt>Role</dt>
          <dd>{profile.is_admin ? "Admin, can train and promote models" : "Reviewer"}</dd>
        </dl>
      </section>
      <section className="panel">
        <h2 id="theme-heading">Appearance</h2>
        <div className="segmented" role="group" aria-labelledby="theme-heading">
          {(Object.keys(THEMES) as ThemeChoice[]).map((choice) => (
            <button key={choice} aria-pressed={theme === choice} onClick={() => pick(choice)}>
              {THEMES[choice]}
            </button>
          ))}
        </div>
      </section>
      <section className="panel">
        <h2>Sessions</h2>
        <p className="muted small">Where you are signed in to the viewer.</p>
        <p>
          {profile.sessions === 1 ? "Signed in on this browser only." : `Signed in on ${profile.sessions} browsers.`}
        </p>
        {error && <p className="error small">{error}</p>}
        <div className="inline">
          {profile.sessions > 1 && <button onClick={signOutOthers}>Sign out other sessions</button>}
          <button onClick={onLogout}>Log out</button>
        </div>
      </section>
    </>
  );
}

function PasswordSection({ email, onChanged }: { email: string; onChanged: () => void }) {
  const [message, setMessage] = useState<{ text: string; error?: boolean }>();
  const changePassword = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    if (f.get("new_password") !== f.get("confirm"))
      return setMessage({ text: "The new passwords don't match.", error: true });
    api
      .send("PUT", "/v1/me/password", {
        current_password: f.get("current_password"),
        new_password: f.get("new_password"),
      })
      .then(() => {
        form.reset();
        setMessage({ text: "Password changed. Your other sessions were signed out." });
        onChanged();
      })
      .catch((e) => setMessage({ text: e.message, error: true }));
  };
  return (
    <section className="panel">
      <h2>Change password</h2>
      <p className="muted small">At least 12 characters. Changing it signs out your other sessions.</p>
      <form className="stack" onSubmit={changePassword}>
        <input type="email" autoComplete="username" value={email} readOnly hidden />
        <label className="field">
          <span>Current password</span>
          <input name="current_password" type="password" autoComplete="current-password" required />
        </label>
        <div className="pair-fields">
          <label className="field">
            <span>New password</span>
            <input name="new_password" type="password" autoComplete="new-password" minLength={12} required />
          </label>
          <label className="field">
            <span>Repeat new password</span>
            <input name="confirm" type="password" autoComplete="new-password" required />
          </label>
        </div>
        {message && (
          <p className={message.error ? "error small" : "small"} role="status">
            {message.text}
          </p>
        )}
        <button>Change password</button>
      </form>
    </section>
  );
}

function DeleteSection({ onDeleted }: { onDeleted: () => void }) {
  const [error, setError] = useState("");
  const deleteAccount = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!confirm("Delete your account, every recording, key and webhook? This can't be undone.")) return;
    api
      .send("POST", "/v1/me/delete", { password: new FormData(e.currentTarget).get("password") })
      .then(onDeleted)
      .catch((e) => setError(e.message));
  };
  return (
    <section className="panel">
      <h2>Delete account</h2>
      <p className="muted small">
        Deletes your account, every recording and its signal, your API keys and webhooks. This cannot be undone.
      </p>
      <form className="inline" onSubmit={deleteAccount}>
        <label className="field grow">
          <span>Type your password to confirm</span>
          <input name="password" type="password" autoComplete="current-password" placeholder="Password" required />
        </label>
        <button className="danger-solid">Delete account</button>
      </form>
      {error && <p className="error small">{error}</p>}
    </section>
  );
}

function Keys() {
  const [keys, load, error, fail] = useLoad("/v1/keys", (p) => api.all<ApiKey>(p));
  const [created, setCreated] = useState("");
  const [creating, setCreating] = useState(false);

  const create = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    api
      .send<{ key: string }>("POST", "/v1/keys", { name: f.get("name"), days: Number(f.get("days")) })
      .then((r) => {
        setCreated(r.key);
        setCreating(false);
        load();
      })
      .catch(fail);
  };
  const revoke = (prefix: string) =>
    confirm(`Revoke eeg_${prefix}_…? Anything using it stops working.`) &&
    api.send("DELETE", `/v1/keys/${prefix}`).then(load).catch(fail);

  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>API keys</h2>
          <p className="muted small">
            Send a key in the <code>X-API-Key</code> header to upload recordings and read results. A key cannot change
            your account. See the <a href="#/docs">API reference</a>.
          </p>
        </div>
        {!creating && (
          <button className="primary" onClick={() => setCreating(true)}>
            New key
          </button>
        )}
      </div>
      {error && <p className="notice error">{error}</p>}
      {creating && (
        <form className="inline" onSubmit={create}>
          <label className="field grow">
            <span>Name</span>
            <input name="name" placeholder="Ward B pipeline" maxLength={100} autoFocus />
          </label>
          <label className="field">
            <span>Expires</span>
            <select name="days" defaultValue="90">
              {[30, 90, 180, 365].map((d) => (
                <option key={d} value={d}>
                  in {d} days
                </option>
              ))}
            </select>
          </label>
          <button className="primary">Create key</button>
          <button type="button" className="quiet" onClick={() => setCreating(false)}>
            Cancel
          </button>
        </form>
      )}
      {created && (
        <Secret
          title="Copy your new key now"
          detail="This is the only time the full key is shown. Store it in your secret manager; if you lose it, revoke it and make a new one."
          value={created}
        />
      )}
      {keys && keys.length > 0 && (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Key</th>
                <th>Created</th>
                <th>Last used</th>
                <th>Expires</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {keys.map((k) => {
                const daysLeft = Math.ceil((new Date(k.expires_at).getTime() - Date.now()) / DAY_MS);
                const usable = !k.revoked_at && daysLeft > 0;
                return (
                  <tr key={k.prefix} className={usable ? undefined : "retired"}>
                    <td>{k.name || "—"}</td>
                    <td>
                      <code>eeg_{k.prefix}_…</code>
                    </td>
                    <td>{formatDay(k.created_at)}</td>
                    <td>{k.last_used_at ? formatDate(k.last_used_at) : "Never"}</td>
                    <td>
                      {k.revoked_at ? (
                        <span className="status revoked">Revoked {formatDay(k.revoked_at)}</span>
                      ) : !usable ? (
                        <span className="status expired">Expired {formatDay(k.expires_at)}</span>
                      ) : (
                        <>
                          {formatDay(k.expires_at)}
                          {daysLeft <= EXPIRY_WARNING_DAYS && <span className="warn small"> in {daysLeft} days</span>}
                        </>
                      )}
                    </td>
                    <td>
                      {usable && (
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
        </div>
      )}
    </section>
  );
}

export function formatDay(s: string) {
  return new Date(s).toLocaleDateString(undefined, { dateStyle: "medium" });
}
