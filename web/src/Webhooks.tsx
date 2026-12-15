import { useState } from "react";
import { formatDay, Secret, useLoad } from "./Account";
import { api, Delivery, Webhook } from "./api";
import { formatDate } from "./Viewer";

const EVENTS = ["recording.completed", "recording.failed"];
const MAX_WEBHOOKS = 5;
const ATTEMPTS = 6;

const VERIFY_SAMPLE = `signed = f"{t}.".encode() + raw_body
expected = hmac.new(secret, signed, hashlib.sha256).hexdigest()
ok = hmac.compare_digest(expected, v1)`;

const EXAMPLE_BODY = `{
  "event": "recording.completed",
  "recording_id": "5b0e7c1a-…-9d24",
  "status": "completed",
  "error": null
}`;

export function Webhooks() {
  const [hooks, load, error, fail] = useLoad("/v1/webhooks", (p) => api.all<Webhook>(p));
  const [secret, setSecret] = useState("");

  const create = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const f = new FormData(form);
    api
      .send<{ secret: string }>("POST", "/v1/webhooks", { url: f.get("url"), events: f.getAll("events") })
      .then((r) => {
        setSecret(r.secret);
        form.reset();
        load();
      })
      .catch(fail);
  };
  const remove = (id: string) =>
    confirm("Delete this webhook? Deliveries stop immediately.") &&
    api.send("DELETE", `/v1/webhooks/${id}`).then(load).catch(fail);

  return (
    <section className="webhooks">
      <div className="webhooks-main">
        <h1>
          Webhooks{" "}
          {hooks && (
            <span className="mono muted count">
              {hooks.length} of {MAX_WEBHOOKS} used
            </span>
          )}
        </h1>
        <p className="muted">
          We send a JSON POST to your URL when a recording is ready or fails, so your system does not have to poll.
        </p>
        <h2>Add a webhook</h2>
        <form className="hook-form" onSubmit={create}>
          <label className="field grow">
            <span>URL</span>
            <input name="url" type="url" placeholder="https://ehr-bridge.example.org/hooks/eeg" required />
            <span className="muted small hint">Local and private network addresses are refused.</span>
          </label>
          <fieldset className="field">
            <legend>Events</legend>
            {EVENTS.map((ev) => (
              <label key={ev} className="check">
                <input type="checkbox" name="events" value={ev} defaultChecked /> <code>{ev}</code>
              </label>
            ))}
          </fieldset>
          <button className="primary" disabled={(hooks?.length ?? 0) >= MAX_WEBHOOKS}>
            Add webhook
          </button>
        </form>
        {error && <p className="notice error">{error}</p>}
        {secret && (
          <Secret
            title="Copy the signing secret now"
            detail="It is shown once, for the webhook you just added. You need it to check that deliveries come from EEG review."
            value={secret}
          />
        )}
        <h2>Your webhooks</h2>
        {hooks && hooks.length === 0 && <p className="muted">No webhooks yet.</p>}
        {hooks && hooks.length > 0 && (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>URL</th>
                  <th>Events</th>
                  <th>Created</th>
                  <th>Last delivery</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {hooks.map((h) => (
                  <tr key={h.id}>
                    <td>
                      <code className="url">{h.url}</code>
                    </td>
                    <td>
                      {h.events.map((ev) => (
                        <code key={ev} className="event">
                          {ev}
                        </code>
                      ))}
                    </td>
                    <td>{formatDay(h.created_at)}</td>
                    <td>
                      <LastDelivery delivery={h.last_delivery} />
                    </td>
                    <td>
                      <button className="quiet danger" onClick={() => remove(h.id)}>
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <aside className="panel verify">
        <h2>Verify each delivery</h2>
        <p className="muted small">
          Every delivery carries an <code>X-EEG-Signature</code> header. Check it before you trust the body.
        </p>
        <ol>
          <li>
            Split the header <code>t=…,v1=…</code> into <code>t</code>, the Unix time, and <code>v1</code>, the
            signature.
          </li>
          <li>Compute HMAC-SHA256 with your signing secret over t, a full stop, then the raw body bytes.</li>
          <li>Compare with v1 in constant time. Reject a t more than 5 minutes old.</li>
        </ol>
        <pre>{VERIFY_SAMPLE}</pre>
        <h3>Example body</h3>
        <pre>{EXAMPLE_BODY}</pre>
        <p className="muted small">
          Reply with any 2xx status. Failed deliveries are retried after 1 min, 5 min, 30 min, 2 h and 12 h.
        </p>
      </aside>
    </section>
  );
}

function LastDelivery({ delivery }: { delivery: Delivery | null }) {
  if (!delivery) return <span className="muted">Nothing sent yet</span>;
  if (delivery.status === "delivered")
    return (
      <span className="delivery">
        <span className="status completed">Delivered</span>
        <span className="muted small">{formatDate(delivery.next_attempt_at)}</span>
      </span>
    );
  if (delivery.attempts === 0) return <span className="status queued">Queued</span>;
  return (
    <span className="delivery">
      <span className="status failed">Failed, {delivery.last_error}</span>
      <span className="muted small">
        {delivery.status === "failed"
          ? `Gave up after ${delivery.attempts} attempts`
          : `Retrying at ${formatDate(delivery.next_attempt_at)}, attempt ${delivery.attempts + 1} of ${ATTEMPTS}`}
      </span>
    </span>
  );
}
