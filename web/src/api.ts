export class Unauthorized extends Error {}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  if (r.status === 401) throw new Unauthorized();
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `HTTP ${r.status}`);
  return r.status === 204 ? (undefined as T) : r.json();
}

export function send<T>(method: string, path: string, body?: unknown): Promise<T> {
  return api<T>(path, {
    method,
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

export type Recording = {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  error?: string | null;
  duration_s: number;
  created_at: string;
};

export type Signal = { start_s: number; step_s: number; channels: string[]; data: (number | null)[][] };

export type Window = { window_start_s: number } & Record<string, number>;

export type Predictions = { model_version: string; windows: Window[] };

export type Profile = { email: string; created_at: string; sessions: number };

export type ApiKey = {
  prefix: string;
  name: string;
  created_at: string;
  last_used_at: string | null;
  expires_at: string;
  revoked_at: string | null;
};

export type Webhook = { id: string; url: string; events: string[]; created_at: string };
