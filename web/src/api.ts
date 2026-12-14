export class Unauthorized extends Error {
  constructor() {
    super("Your session has ended. Log in again.");
  }
}

class ApiClient {
  static readonly SIGNED_OUT = "signed-out";

  async request<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(path, init);
    if (response.status === 401) {
      dispatchEvent(new Event(ApiClient.SIGNED_OUT));
      throw new Unauthorized();
    }
    if (!response.ok) throw new Error((await response.json().catch(() => null))?.detail ?? `HTTP ${response.status}`);
    return response.status === 204 ? (undefined as T) : response.json();
  }

  get<T>(path: string): Promise<T> {
    return this.request<T>(path);
  }

  send<T>(method: string, path: string, body?: unknown): Promise<T> {
    const json = body !== undefined;
    return this.request<T>(path, {
      method,
      headers: json ? { "Content-Type": "application/json" } : {},
      body: json ? JSON.stringify(body) : undefined,
    });
  }

  upload<T>(path: string, file: File): Promise<T> {
    const body = new FormData();
    body.append("file", file);
    return this.request<T>(path, { method: "POST", body });
  }

  onSignedOut(callback: () => void): () => void {
    addEventListener(ApiClient.SIGNED_OUT, callback);
    return () => removeEventListener(ApiClient.SIGNED_OUT, callback);
  }
}

export const api = new ApiClient();

export type Recording = {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  error?: string | null;
  duration_s: number;
  top_class: string | null;
  top_confidence: number | null;
  created_at: string;
};

export const isProcessing = (r: Recording) => r.status === "queued" || r.status === "running";

export type Signal = {
  start_s: number;
  step_s: number;
  channels: string[];
  data: (number | null)[][];
};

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

export type Webhook = {
  id: string;
  url: string;
  events: string[];
  created_at: string;
};
