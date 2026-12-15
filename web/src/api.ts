import type { Window } from "./findings";

export class Unauthorized extends Error {
  constructor() {
    super("Your session has ended. Log in again.");
  }
}

class ApiClient {
  static readonly SIGNED_OUT = "signed-out";
  static readonly PAGE_SIZE = 1000;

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

  async allPages<P extends Page<unknown>>(path: string): Promise<P> {
    const separator = path.includes("?") ? "&" : "?";
    const pagePath = (page: number) => `${path}${separator}page=${page}&page_size=${ApiClient.PAGE_SIZE}`;
    const first = await this.get<P>(pagePath(1));
    for (let page = 2; first.items.length < first.total; page++) {
      const next = await this.get<P>(pagePath(page));
      if (next.items.length === 0) break;
      first.items.push(...next.items);
    }
    return first;
  }

  all<T>(path: string): Promise<T[]> {
    return this.allPages<Page<T>>(path).then((page) => page.items);
  }

  send<T>(method: string, path: string, body?: unknown): Promise<T> {
    const json = body !== undefined;
    return this.request<T>(path, {
      method,
      headers: json ? { "Content-Type": "application/json" } : {},
      body: json ? JSON.stringify(body) : undefined,
    });
  }

  upload<T>(path: string, file: File, label: string): Promise<T> {
    const body = new FormData();
    body.append("file", file);
    if (label.trim()) body.append("label", label.trim());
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
  label: string | null;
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
  chains: { name: string; channels: string[] }[];
  data: (number | null)[][];
};

export type Page<T> = { items: T[]; page: number; page_size: number; total: number };

export type Predictions = Page<Window> & { model_version: string };

export type Profile = { email: string; created_at: string; sessions: number; is_admin: boolean };

export type ApiKey = {
  prefix: string;
  name: string;
  created_at: string;
  last_used_at: string | null;
  expires_at: string;
  revoked_at: string | null;
};

export type Delivery = {
  status: "pending" | "delivered" | "failed";
  attempts: number;
  last_error: string | null;
  next_attempt_at: string;
};

export type Webhook = {
  id: string;
  url: string;
  events: string[];
  created_at: string;
  last_delivery: Delivery | null;
};

export type ModelVersion = {
  version: string;
  run_id: string;
  model_type: "lightgbm" | "mlp";
  feature_version: string | null;
  val_kl: number | null;
  val_kl_10plus_votes: number | null;
  created_at: string;
  is_production: boolean;
};

export type TrainingJob = {
  id: string;
  model_type: "lightgbm" | "mlp";
  status: "queued" | "running" | "completed" | "failed";
  mlflow_run_id: string | null;
  model_version: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
};
