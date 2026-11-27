// All HTTP calls to the FastAPI backend. Components never call fetch directly.
import type {
  AppConfig,
  ClassesResponse,
  Health,
  LatLon,
  Performance,
  Report,
  ReportFilters,
  ReportList,
  Stats,
} from "../types/api";

export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

/** Absolute URL for media paths returned by the API ("/media/..."). */
export function mediaUrl(path: string | null | undefined): string | undefined {
  if (!path) return undefined;
  return path.startsWith("http") ? path : `${API_URL}${path}`;
}

function detailMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc: [...], msg: "..."}]
    return detail.map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
  }
  if (status === 0) return "Cannot reach the API server. Is the backend running?";
  return `Request failed (${status})`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(0, detailMessage(null, 0));
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, detailMessage(body, res.status));
  return body as T;
}

function query(params: object): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

function form(file: File, fields: Record<string, string | number | undefined>): FormData {
  const fd = new FormData();
  fd.append("file", file);
  for (const [k, v] of Object.entries(fields)) if (v !== undefined) fd.append(k, String(v));
  return fd;
}

export const api = {
  health: () => request<Health>("/api/health"),
  classes: () => request<ClassesResponse>("/api/classes"),
  config: () => request<AppConfig>("/api/config"),
  stats: () => request<Stats>("/api/stats"),
  performance: () => request<Performance>("/api/performance"),
  reports: (filters: ReportFilters = {}) => request<ReportList>(`/api/reports${query(filters)}`),
  report: (id: number) => request<Report>(`/api/reports/${id}`),
  deleteReport: (id: number) => request<void>(`/api/reports/${id}`, { method: "DELETE" }),
  setLocation: (id: number, loc: LatLon | null, source: "exif" | "manual") =>
    request<Report>(`/api/reports/${id}/location`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(loc ? { ...loc, source } : { latitude: null, longitude: null }),
    }),
  analyzeImage: (file: File) => request<Report>("/api/predict/image", { method: "POST", body: form(file, {}) }),
  analyzeVideo: (file: File, line?: number[]) =>
    request<Report>("/api/predict/video", {
      method: "POST",
      body: form(file, { line: line ? line.join(",") : undefined }),
    }),
};
