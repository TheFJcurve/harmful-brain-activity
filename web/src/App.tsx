import { useEffect, useRef, useState } from "react";
import { Account } from "./Account";
import { api, isProcessing, Profile, Recording, Unauthorized } from "./api";
import { chooseTheme, useNarrow, useTheme } from "./display";
import { Login, Mark } from "./Login";
import { Models } from "./Models";
import { Recordings } from "./Recordings";
import { Viewer } from "./Viewer";
import { Webhooks } from "./Webhooks";

type Page = "review" | "list" | "account" | "webhooks" | "models" | "docs";
type Link = [Page, string, string];

const TAB_ICONS: Record<Page, string> = {
  review: "M2 13h5l2-6 3 11 3-9 2 4h5",
  list: "M4 6h16M4 12h16M4 18h16",
  webhooks:
    "M12 4a3 3 0 1 1 0 6 3 3 0 0 1 0-6zM6 14a3 3 0 1 1 0 6 3 3 0 0 1 0-6zm12 0a3 3 0 1 1 0 6 3 3 0 0 1 0-6zM11 9.5 7.5 14.5m5.5-5 3.5 5",
  account: "M12 4a4 4 0 1 1 0 8 4 4 0 0 1 0-8zM4 21c1-4 4.5-6 8-6s7 2 8 6",
  models: "M5 19V11m7 8V5m7 14v-6",
  docs: "M6 3h9l4 4v14H6zM9 11h7M9 15h7",
};

export function App() {
  const narrow = useNarrow();
  const theme = useTheme();
  const [profile, setProfile] = useState<Profile | "login" | null>(null);
  const [recordings, setRecordings] = useState<Recording[]>();
  const [hash, setHash] = useState(location.hash);
  const [error, setError] = useState("");

  const loadRecordings = () =>
    api
      .all<Recording>("/v1/recordings")
      .then((r) => {
        setRecordings(r);
        setError("");
      })
      .catch((e) => e instanceof Unauthorized || setError(e.message));

  const load = () =>
    api
      .get<Profile>("/v1/me")
      .then((p) => {
        setProfile(p);
        return loadRecordings();
      })
      .catch((e) => e instanceof Unauthorized || setError(e.message));

  useEffect(() => {
    load();
    const onHash = () => {
      setHash(location.hash);
      scrollTo(0, 0);
    };
    addEventListener("hashchange", onHash);
    const stopListening = api.onSignedOut(() => setProfile("login"));
    return () => {
      removeEventListener("hashchange", onHash);
      stopListening();
    };
  }, []);

  const processing = recordings?.some(isProcessing) ?? false;
  useEffect(() => {
    if (!processing) return;
    const timer = setInterval(loadRecordings, 5000);
    return () => clearInterval(timer);
  }, [processing]);

  const logout = () => api.send("DELETE", "/v1/session").then(() => setProfile("login"));

  if (profile === "login") return <Login onLogin={load} />;
  if (!profile) return error ? <p className="notice error">{error}</p> : null;

  const id = hash.match(/^#\/recordings\/([\w-]+)$/)?.[1];
  const page: Page = hash.startsWith("#/account")
    ? "account"
    : hash === "#/webhooks"
      ? "webhooks"
      : hash.startsWith("#/docs")
        ? "docs"
        : hash === "#/models" && profile.is_admin
          ? "models"
          : hash === "#/recordings" && narrow
            ? "list"
            : "review";
  const shownId = id ?? recordings?.[0]?.id;
  const reviewHref = shownId ? `#/recordings/${shownId}` : "#/";
  const models: Link[] = profile.is_admin ? [["models", "Models", "#/models"]] : [];
  const nav: Link[] = [
    ["review", "Recordings", reviewHref],
    ["account", "Account", "#/account"],
    ["webhooks", "Webhooks", "#/webhooks"],
    ...models,
    ["docs", "Docs", "#/docs"],
  ];
  const tabs: Link[] = [
    ["review", "Review", reviewHref],
    ["list", "Recordings", "#/recordings"],
    ["webhooks", "Webhooks", "#/webhooks"],
    ["account", "Account", "#/account"],
    ...models,
  ];

  return (
    <div className={narrow ? "shell narrow" : "shell"}>
      {!narrow && (
        <header className="bar">
          <a href="#/" className="wordmark">
            <Mark />
            EEG review
          </a>
          <nav aria-label="Main">
            {nav.map(([key, label, href]) => (
              <a key={key} href={href} aria-current={page === key ? "page" : undefined}>
                {label}
              </a>
            ))}
          </nav>
          <span className="muted small push">{profile.email}</span>
          <button
            className="quiet icon"
            onClick={() => chooseTheme(theme === "dark" ? "light" : "dark")}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
              <path
                d={
                  theme === "dark"
                    ? "M12 7a5 5 0 1 1 0 10 5 5 0 0 1 0-10zM12 1v3m0 16v3M1 12h3m16 0h3M4.2 4.2l2.1 2.1m11.4 11.4 2.1 2.1M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"
                    : "M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z"
                }
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
              />
            </svg>
          </button>
          <button className="quiet" onClick={logout}>
            Log out
          </button>
        </header>
      )}
      <main className={`page-${page}`}>
        {error && <p className="notice error">{error}</p>}
        {page === "account" ? (
          <Account profile={profile} onChanged={load} onDeleted={() => setProfile("login")} onLogout={logout} />
        ) : page === "webhooks" ? (
          <Webhooks />
        ) : page === "models" ? (
          <Models />
        ) : page === "docs" ? (
          <Docs hash={hash} theme={theme} />
        ) : page === "list" ? (
          recordings && <Recordings recordings={recordings} current={shownId} onUpload={loadRecordings} />
        ) : (
          <div className="review">
            {!narrow && recordings && (
              <Recordings recordings={recordings} current={shownId} onUpload={loadRecordings} />
            )}
            {shownId ? (
              <Viewer key={shownId} id={shownId} onChanged={loadRecordings} />
            ) : (
              recordings && <EmptyReview narrow={narrow} />
            )}
          </div>
        )}
      </main>
      {narrow && (
        <nav className="tab-bar" aria-label="Main">
          {tabs.map(([key, label, href]) => (
            <a key={key} href={href} aria-current={page === key ? "page" : undefined}>
              <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
                <path d={TAB_ICONS[key]} fill="none" stroke="currentColor" strokeWidth="1.8" />
              </svg>
              {label}
            </a>
          ))}
        </nav>
      )}
    </div>
  );
}

function Docs({ hash, theme }: { hash: string; theme: string | undefined }) {
  const section = hash.replace(/^#\/docs\/?/, "");
  const frame = useRef<HTMLIFrameElement>(null);
  const [src] = useState(section ? `/docs#${section}` : "/docs");
  useEffect(() => {
    const docsWindow = frame.current?.contentWindow;
    if (docsWindow?.location.pathname === "/docs" && docsWindow.location.hash.slice(1) !== section)
      docsWindow.location.hash = section;
  }, [section]);
  useEffect(() => {
    frame.current?.contentWindow?.postMessage({ theme }, location.origin);
  }, [theme]);
  return <iframe ref={frame} className="docs-frame" src={src} title="API reference" />;
}

function EmptyReview({ narrow }: { narrow: boolean }) {
  return (
    <div className="empty-review">
      <h1>Nothing to review yet</h1>
      {narrow ? (
        <p className="muted">
          Open <a href="#/recordings">Recordings</a> to upload an EDF or Parquet file.
        </p>
      ) : (
        <p className="muted">
          Upload an EDF or Parquet file on the left. Its traces and the model's opinion appear here.
        </p>
      )}
    </div>
  );
}
