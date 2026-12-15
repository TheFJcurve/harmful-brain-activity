import { useEffect } from "react";
import { useLoad } from "./Account";
import { api, ModelVersion, TrainingJob } from "./api";
import { formatDate } from "./Viewer";

const MODEL_TYPES = { lightgbm: "LightGBM", mlp: "Neural network (MLP)" };
const JOB_LABELS = { queued: "Waiting", running: "Training", completed: "Done", failed: "Failed" };

const isActive = (job: TrainingJob) => job.status === "queued" || job.status === "running";
const formatKl = (kl: number | null) => (kl === null ? "—" : kl.toFixed(3));

export function Models() {
  const [versions, loadVersions, versionsError, failVersions] = useLoad("/v1/admin/models", (p) =>
    api.all<ModelVersion>(p),
  );
  const [jobs, loadJobs, jobsError, failJobs] = useLoad("/v1/admin/training", (p) => api.all<TrainingJob>(p));
  const training = jobs?.some(isActive) ?? false;

  useEffect(() => {
    if (!training) return;
    const timer = setInterval(() => {
      loadJobs();
      loadVersions();
    }, 5000);
    return () => clearInterval(timer);
  }, [training]);

  const train = (modelType: keyof typeof MODEL_TYPES) =>
    api.send("POST", "/v1/admin/training", { model_type: modelType }).then(loadJobs).catch(failJobs);

  const promote = (version: ModelVersion) =>
    confirm(`Score new uploads with version ${version.version} (${MODEL_TYPES[version.model_type]})?`) &&
    api.send("POST", `/v1/admin/models/${version.version}/promote`).then(loadVersions).catch(failVersions);

  return (
    <section>
      <h1>Models</h1>
      <p className="muted lede">
        Train on the training patients, compare on the validation patients, then choose which version scores new
        uploads. Lower KL divergence is better. Recordings already scored keep their predictions.
      </p>

      <h2>Versions</h2>
      {versionsError && <p className="notice error">{versionsError}</p>}
      {versions && versions.length > 0 ? (
        <table>
          <thead>
            <tr>
              <th>Version</th>
              <th>Model</th>
              <th>Validation KL</th>
              <th>KL, 10+ votes</th>
              <th>Features</th>
              <th>Created</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {versions.map((v) => (
              <tr key={v.version}>
                <td className="mono">{v.version}</td>
                <td>{MODEL_TYPES[v.model_type] ?? v.model_type}</td>
                <td className="mono">{formatKl(v.val_kl)}</td>
                <td className="mono">{formatKl(v.val_kl_10plus_votes)}</td>
                <td className="mono">v{v.feature_version ?? "?"}</td>
                <td>{formatDate(v.created_at)}</td>
                <td>
                  {v.is_production ? (
                    <span className="status completed">Scoring uploads</span>
                  ) : (
                    <button className="quiet" onClick={() => promote(v)}>
                      Use for new uploads
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        versions && <p className="muted">No model versions yet. Train one below.</p>
      )}

      <h2>Training</h2>
      {jobsError && <p className="notice error">{jobsError}</p>}
      <div className="inline">
        {Object.entries(MODEL_TYPES).map(([type, label]) => (
          <button
            key={type}
            className="primary"
            disabled={training}
            onClick={() => train(type as keyof typeof MODEL_TYPES)}
          >
            Train {label}
          </button>
        ))}
      </div>
      {training && <p className="muted small">One training run at a time. This page refreshes while it runs.</p>}
      {jobs && jobs.length > 0 && (
        <table>
          <thead>
            <tr>
              <th>Started</th>
              <th>Model</th>
              <th>Status</th>
              <th>Result</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((job) => (
              <tr key={job.id}>
                <td>{formatDate(job.created_at)}</td>
                <td>{MODEL_TYPES[job.model_type] ?? job.model_type}</td>
                <td>
                  <span className={`status ${job.status}`}>{JOB_LABELS[job.status]}</span>
                </td>
                <td className={job.error ? "error" : undefined}>
                  {job.error ?? (job.model_version ? `Version ${job.model_version}` : "—")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
