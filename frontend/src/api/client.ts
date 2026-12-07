import { Capacitor } from "@capacitor/core";
import { Preferences } from "@capacitor/preferences";
import {
  localAnalyticsSummary,
  localCreatePatient,
  localCreateScreening,
  localDownloadPdf,
  localExportCsvText,
  localFetchModels,
  localGeoAnalytics,
  localGetTrends,
  localListPatients,
  localListSamples,
  localListScreenings,
  localLogin,
  localModelAgreement,
  localSampleImageUrl,
  localSubmitReview,
} from "../engine/localStore";
import type {
  AnalyticsSummary,
  GeoFacilityPoint,
  ModelAgreementData,
  ModelVersionRecord,
  PatientRecord,
  SamplePresetItem,
  ScreeningResult,
  TrendPoint,
  UserProfile,
} from "../types/api";

export type AppEngineMode = "standalone" | "remote";

const STORAGE_API_KEY = "ocusense_api_base_url";
const STORAGE_MODE_KEY = "ocusense_engine_mode";

let authToken: string | null = null;
let cachedApiBase = "";
let cachedMode: AppEngineMode = Capacitor.isNativePlatform() ? "standalone" : "remote";

export async function initApiBaseUrl(): Promise<{ apiBase: string; mode: AppEngineMode }> {
  let savedUrl = "";
  let savedMode: string | null = null;
  try {
    const pUrl = await Preferences.get({ key: STORAGE_API_KEY });
    const pMode = await Preferences.get({ key: STORAGE_MODE_KEY });
    if (pUrl.value) savedUrl = pUrl.value.replace(/\/+$/, "");
    if (pMode.value) savedMode = pMode.value;
  } catch {
    // Browser fallback
  }
  if (!savedUrl && typeof window !== "undefined") {
    savedUrl = (window.localStorage.getItem(STORAGE_API_KEY) || "").replace(/\/+$/, "");
  }
  if (!savedMode && typeof window !== "undefined") {
    savedMode = window.localStorage.getItem(STORAGE_MODE_KEY);
  }

  cachedApiBase = savedUrl || (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

  if (savedMode === "standalone" || savedMode === "remote") {
    cachedMode = savedMode;
  } else if (Capacitor.isNativePlatform()) {
    // Native Android app defaults to 100% Standalone On-Device mode (zero laptop needed!)
    cachedMode = "standalone";
  } else {
    // On web browser, check if FastAPI backend responds; if not, seamlessly switch to On-Device Standalone!
    try {
      const resp = await fetch(`${cachedApiBase}/api/v1/health`);
      cachedMode = resp.ok ? "remote" : "standalone";
    } catch {
      cachedMode = "standalone";
    }
  }
  return { apiBase: cachedApiBase, mode: cachedMode };
}

export function getEngineMode(): AppEngineMode {
  return cachedMode;
}

export function getApiBaseUrl(): string {
  return cachedApiBase;
}

export async function setEngineConfig(mode: AppEngineMode, url: string): Promise<{ apiBase: string; mode: AppEngineMode }> {
  const clean = url.trim().replace(/\/+$/, "");
  cachedMode = mode;
  cachedApiBase = clean;
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_MODE_KEY, mode);
    window.localStorage.setItem(STORAGE_API_KEY, clean);
  }
  try {
    await Preferences.set({ key: STORAGE_MODE_KEY, value: mode });
    await Preferences.set({ key: STORAGE_API_KEY, value: clean });
  } catch {
    // Ignore on web
  }
  return { apiBase: cachedApiBase, mode: cachedMode };
}

export function setAuthToken(token: string | null): void {
  authToken = token;
}

export function getSamplePreviewUrl(preset: string): string {
  if (cachedMode === "standalone") {
    return localSampleImageUrl(preset);
  }
  return `${cachedApiBase}/api/v1/samples/${preset}.png`;
}

function fullUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("data:") || path.startsWith("/samples/")) {
    return path;
  }
  return `${cachedApiBase}${path}`;
}

async function apiJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    ...(init.headers as Record<string, string> | undefined),
  };
  if (authToken) {
    headers.Authorization = `Bearer ${authToken}`;
  }
  if (init.body && typeof init.body === "string" && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }

  const resp = await fetch(fullUrl(path), { ...init, headers });
  const text = await resp.text();
  let parsed: Record<string, unknown> = {};
  try {
    parsed = text ? (JSON.parse(text) as Record<string, unknown>) : {};
  } catch {
    parsed = { message: text };
  }
  if (!resp.ok) {
    const errObj = parsed.error as { message?: string } | undefined;
    const msg = errObj?.message || (parsed.message as string) || `Request failed (${resp.status})`;
    const err = new Error(msg) as Error & { status?: number; payload?: Record<string, unknown> };
    err.status = resp.status;
    err.payload = parsed;
    throw err;
  }
  return parsed as T;
}

export async function fetchProtectedBlobUrl(path: string): Promise<string> {
  if (path.startsWith("data:") || path.startsWith("/samples/")) {
    return path;
  }
  const headers: Record<string, string> = {};
  if (authToken) {
    headers.Authorization = `Bearer ${authToken}`;
  }
  const resp = await fetch(fullUrl(path), { headers });
  if (!resp.ok) {
    throw new Error(`Failed to load resource (${resp.status})`);
  }
  const blob = await resp.blob();
  return URL.createObjectURL(blob);
}

export async function checkServerHealth(): Promise<{ status: string; core_version: string }> {
  if (cachedMode === "standalone") {
    return { status: "ok", core_version: "ocusense-v1.0.0-ondevice" };
  }
  return apiJson("/api/v1/health");
}

export async function login(
  email: string,
  password: string
): Promise<{ access_token: string; user: UserProfile }> {
  if (cachedMode === "standalone") {
    const res = localLogin(email, password);
    setAuthToken(res.access_token);
    return res;
  }
  const data = await apiJson<{ access_token: string; user: UserProfile }>("/api/v1/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  setAuthToken(data.access_token);
  return data;
}

export async function listSamples(): Promise<SamplePresetItem[]> {
  if (cachedMode === "standalone") return localListSamples();
  const data = await apiJson<{ items: SamplePresetItem[] }>("/api/v1/samples");
  return data.items;
}

export async function listPatients(search = ""): Promise<PatientRecord[]> {
  if (cachedMode === "standalone") return localListPatients(search);
  const q = search ? `?search=${encodeURIComponent(search)}` : "";
  const data = await apiJson<{ items: PatientRecord[] }>(`/api/v1/patients${q}`);
  return data.items;
}

export async function createPatient(payload: {
  display_name?: string;
  age_years: number;
  sex: "F" | "M" | "O";
  is_pregnant: boolean;
  trimester?: number | null;
  village: string;
  consent: boolean;
}): Promise<PatientRecord> {
  if (cachedMode === "standalone") return localCreatePatient(payload);
  return apiJson("/api/v1/patients", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function getPatientTrends(patientId: string): Promise<{ patient_code: string; points: TrendPoint[] }> {
  if (cachedMode === "standalone") return localGetTrends(patientId);
  return apiJson(`/api/v1/patients/${encodeURIComponent(patientId)}/trends`);
}

export async function createScreening(payload: {
  patient_id: string;
  image_base64?: string;
  sample_preset?: string;
  manual_bbox?: [number, number, number, number];
  lat?: number;
  lon?: number;
  captured_at?: string;
}): Promise<ScreeningResult> {
  if (cachedMode === "standalone") return localCreateScreening(payload);
  return apiJson("/api/v1/screenings", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function listScreenings(): Promise<ScreeningResult[]> {
  if (cachedMode === "standalone") return localListScreenings();
  const data = await apiJson<{ items: ScreeningResult[] }>("/api/v1/screenings");
  return data.items;
}

export async function downloadScreeningPdf(pdfUrl: string, screeningId: string): Promise<void> {
  if (cachedMode === "standalone" || pdfUrl.startsWith("local-pdf:")) {
    localDownloadPdf(screeningId);
    return;
  }
  const objUrl = await fetchProtectedBlobUrl(pdfUrl);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = `OcuSense_${screeningId}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
}

export async function downloadAnalyticsCsv(): Promise<void> {
  if (cachedMode === "standalone") {
    const csv = localExportCsvText();
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = "ocusense_ondevice_export.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
    return;
  }
  const objUrl = await fetchProtectedBlobUrl("/api/v1/analytics/export.csv");
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = "ocusense_deidentified_export.csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
}

export async function submitReview(
  screeningId: string,
  payload: { decision: "agree" | "disagree" | "refer"; lab_hb?: number | null; remark?: string }
): Promise<void> {
  if (cachedMode === "standalone") {
    localSubmitReview(screeningId, payload);
    return;
  }
  await apiJson(`/api/v1/screenings/${encodeURIComponent(screeningId)}/reviews`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchAnalyticsSummary(): Promise<AnalyticsSummary> {
  if (cachedMode === "standalone") return localAnalyticsSummary();
  return apiJson("/api/v1/analytics/summary");
}

export async function fetchGeoAnalytics(): Promise<{ items: GeoFacilityPoint[]; district: string }> {
  if (cachedMode === "standalone") return localGeoAnalytics();
  return apiJson("/api/v1/analytics/geo");
}

export async function fetchModelAgreement(): Promise<ModelAgreementData> {
  if (cachedMode === "standalone") return localModelAgreement();
  return apiJson("/api/v1/analytics/model-agreement");
}

export async function fetchModels(): Promise<{ items: ModelVersionRecord[]; who_thresholds: Record<string, unknown> }> {
  if (cachedMode === "standalone") return localFetchModels();
  return apiJson("/api/v1/models");
}
