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
import { loadMobileModelBundle, runOnDeviceInference } from "./localMlEngine";
import { generateOnDevicePdf } from "./localPdf";

interface LocalReview {
  id: string;
  screening_id: string;
  patient_code: string;
  pred_hb: number;
  lab_hb: number | null;
  decision: "agree" | "disagree" | "refer";
  severity: string;
  remark: string;
  created_at: string;
}

interface LocalDbState {
  patients: PatientRecord[];
  screenings: ScreeningResult[];
  reviews: LocalReview[];
}

const DB_KEY = "ocusense_standalone_db_v1";

const DEMO_USERS: Record<string, { password: string; profile: UserProfile }> = {
  "asha@hemolens.in": {
    password: "asha123",
    profile: {
      id: "usr-asha-1",
      full_name: "Sunita Verma (ASHA)",
      email: "asha@hemolens.in",
      phone: "9826011101",
      role: "asha",
      facility_id: "fac-sanwer",
      facility_name: "PHC Sanwer",
    },
  },
  "doctor@hemolens.in": {
    password: "doctor123",
    profile: {
      id: "usr-sup-1",
      full_name: "Dr. Rajesh Sharma (MO)",
      email: "doctor@hemolens.in",
      phone: "9826022202",
      role: "supervisor",
      facility_id: "fac-sanwer",
      facility_name: "PHC Sanwer",
    },
  },
  "admin@hemolens.in": {
    password: "admin123",
    profile: {
      id: "usr-adm-1",
      full_name: "Priya Deshmukh (Admin)",
      email: "admin@hemolens.in",
      phone: "9826033303",
      role: "admin",
      facility_id: "fac-sanwer",
      facility_name: "PHC Sanwer",
    },
  },
};

const FACILITIES = [
  { id: "fac-sanwer", name: "PHC Sanwer", block: "Sanwer", lat: 22.975, lon: 75.828 },
  { id: "fac-mhow", name: "CHC Mhow", block: "Mhow", lat: 22.552, lon: 75.765 },
  { id: "fac-depalpur", name: "PHC Depalpur", block: "Depalpur", lat: 22.846, lon: 75.546 },
  { id: "fac-hatod", name: "SHC Hatod", block: "Hatod", lat: 22.796, lon: 75.736 },
];

// Keep full base64 images in memory cache for active session PDF/preview without hitting localStorage quota
const sessionImageCache = new Map<string, { original_url: string; roi_url: string | null; heatmap_url: string | null }>();

function defaultState(): LocalDbState {
  const patients: PatientRecord[] = [
    { id: "pat-demo-1", patient_code: "IND-SNW-001", display_name: "Kavita Patel", age_years: 24, sex: "F", is_pregnant: 1, trimester: 2, village: "Kshipra", facility_id: "fac-sanwer", facility_name: "PHC Sanwer" },
    { id: "pat-demo-2", patient_code: "IND-SNW-002", display_name: "Ananya Solanki", age_years: 13, sex: "F", is_pregnant: 0, trimester: null, village: "Mangliya", facility_id: "fac-sanwer", facility_name: "PHC Sanwer" },
    { id: "pat-demo-3", patient_code: "IND-MHW-003", display_name: "Aarav Chouhan", age_years: 3, sex: "M", is_pregnant: 0, trimester: null, village: "Pigdamber", facility_id: "fac-mhow", facility_name: "CHC Mhow" },
    { id: "pat-demo-4", patient_code: "IND-DPL-004", display_name: "Meera Rathore", age_years: 32, sex: "F", is_pregnant: 0, trimester: null, village: "Gautampura", facility_id: "fac-depalpur", facility_name: "PHC Depalpur" },
    { id: "pat-demo-5", patient_code: "IND-HTD-005", display_name: "Pooja Malviya", age_years: 27, sex: "F", is_pregnant: 0, trimester: null, village: "Hatod", facility_id: "fac-hatod", facility_name: "SHC Hatod" },
  ];

  const mkScr = (
    id: string,
    pat: PatientRecord,
    hb: number,
    sev: "normal" | "mild" | "moderate" | "severe",
    thr: number,
    date: string
  ): ScreeningResult => ({
    screening_id: id,
    patient_id: pat.id,
    patient_code: pat.patient_code,
    patient_name: pat.display_name,
    age_years: pat.age_years,
    sex: pat.sex,
    village: pat.village,
    facility_name: pat.facility_name,
    status: "completed",
    hb_estimate: hb,
    hb_interval: { low: Number((hb - 3.1).toFixed(1)), high: Number((hb + 3.1).toFixed(1)), confidence: 0.9 },
    anemia_probability: sev === "normal" ? 0.18 : sev === "mild" ? 0.68 : 0.94,
    severity: { level: sev, threshold_used: thr, borderline: Math.abs(hb - thr) <= 1.2, group_label: "WHO 2024" },
    quality: { passed: true, blur_score: 980, brightness_score: 152, glare_ratio: 0, roi_coverage: 0.12, resolution_ok: true, reasons: [], warnings: [] },
    roi_source: "ondevice_roi",
    explanation: { top_features: [] },
    images: { original_url: "/samples/clinical_fulleye.jpg", roi_url: "/samples/clinical_anemic.png", heatmap_url: "/samples/clinical_normal.png" },
    report_pdf_url: `local-pdf:${id}`,
    model_version: "ocusense-v1.0.0 (On-Device)",
    latency_ms: 95,
    captured_at: date,
    disclaimer: "Screening estimate only. Confirm with a laboratory CBC blood test.",
  });

  const screenings: ScreeningResult[] = [
    mkScr("scr-loc-01", patients[0], 10.1, "mild", 10.5, "2026-11-05T10:20:00Z"),
    mkScr("scr-loc-02", patients[0], 11.2, "normal", 10.5, "2026-11-15T11:00:00Z"),
    mkScr("scr-loc-03", patients[1], 11.1, "mild", 12.0, "2026-11-06T11:25:00Z"),
    mkScr("scr-loc-04", patients[2], 9.0, "moderate", 11.0, "2026-11-07T09:50:00Z"),
    mkScr("scr-loc-05", patients[3], 7.4, "severe", 12.0, "2026-11-08T14:15:00Z"),
    mkScr("scr-loc-06", patients[4], 12.8, "normal", 12.0, "2026-11-10T10:35:00Z"),
  ];

  const reviews: LocalReview[] = [
    { id: "rev-loc-1", screening_id: "scr-loc-01", patient_code: "IND-SNW-001", pred_hb: 10.1, lab_hb: 10.4, decision: "agree", severity: "mild", remark: "Confirmed via clinic CBC; IFA started.", created_at: "2026-11-06T12:00:00Z" },
    { id: "rev-loc-2", screening_id: "scr-loc-05", patient_code: "IND-DPL-004", pred_hb: 7.4, lab_hb: 7.1, decision: "refer", severity: "severe", remark: "Referred to District Hospital Indore.", created_at: "2026-11-09T09:30:00Z" },
  ];

  return { patients, screenings, reviews };
}

function loadDb(): LocalDbState {
  try {
    const raw = window.localStorage.getItem(DB_KEY);
    if (raw) return JSON.parse(raw) as LocalDbState;
  } catch {
    // Fallback to default seeded state
  }
  const init = defaultState();
  saveDb(init);
  return init;
}

function saveDb(state: LocalDbState): void {
  // Strip large data-URL images before persisting into localStorage so storage quota stays small
  const compact: LocalDbState = {
    ...state,
    screenings: state.screenings.map((s) => ({
      ...s,
      images: {
        original_url: s.images.original_url.startsWith("data:") ? "/samples/clinical_fulleye.jpg" : s.images.original_url,
        roi_url: s.images.roi_url?.startsWith("data:") ? "/samples/clinical_anemic.png" : s.images.roi_url,
        heatmap_url: s.images.heatmap_url?.startsWith("data:") ? "/samples/clinical_normal.png" : s.images.heatmap_url,
      },
    })),
  };
  try {
    window.localStorage.setItem(DB_KEY, JSON.stringify(compact));
  } catch {
    // Ignore storage full edge case
  }
}

export function localLogin(email: string, password: string): { access_token: string; user: UserProfile } {
  const key = email.trim().toLowerCase();
  const entry = DEMO_USERS[key];
  if (!entry || entry.password !== password) {
    throw new Error("Invalid demo credentials. Use one of the role chips above.");
  }
  return { access_token: `local-offline-token-${entry.profile.role}`, user: entry.profile };
}

export async function localListSamples(): Promise<SamplePresetItem[]> {
  try {
    const resp = await fetch("/samples/samples_meta.json");
    if (resp.ok) {
      const meta = (await resp.json()) as Record<string, { title: string; source?: string; ground_truth_hb?: number; age_years?: number; sex?: string }>;
      return Object.entries(meta).map(([preset, info]) => ({
        preset,
        kind: "clinical" as const,
        ...info,
      }));
    }
  } catch {
    // Fallback static list
  }
  return [
    { preset: "clinical_anemic", kind: "clinical", title: "Real Clinical Case — Anemic (Lab Hb 8.3 g/dL)" },
    { preset: "clinical_normal", kind: "clinical", title: "Real Clinical Case — Non-Anemic (Lab Hb 12.9 g/dL)" },
    { preset: "clinical_fulleye", kind: "clinical", title: "Real Full-Eye Photo (Conjunctiva ROI Demo)" },
  ];
}

export function localSampleImageUrl(preset: string): string {
  if (preset === "clinical_fulleye") return "/samples/clinical_fulleye.jpg";
  if (preset === "clinical_normal") return "/samples/clinical_normal.png";
  return "/samples/clinical_anemic.png";
}

export function localListPatients(search = ""): PatientRecord[] {
  const db = loadDb();
  const q = search.trim().toLowerCase();
  if (!q) return db.patients;
  return db.patients.filter(
    (p) =>
      p.patient_code.toLowerCase().includes(q) ||
      (p.display_name || "").toLowerCase().includes(q) ||
      p.village.toLowerCase().includes(q)
  );
}

export function localCreatePatient(payload: {
  display_name?: string;
  age_years: number;
  sex: "F" | "M" | "O";
  is_pregnant: boolean;
  trimester?: number | null;
  village: string;
  consent: boolean;
}): PatientRecord {
  if (!payload.consent) throw new Error("Informed patient consent is required.");
  const db = loadDb();
  const id = `pat-loc-${Date.now().toString(36)}`;
  const code = `IND-MOB-${Math.floor(100 + Math.random() * 899)}`;
  const pat: PatientRecord = {
    id,
    patient_code: code,
    display_name: payload.display_name || null,
    age_years: payload.age_years,
    sex: payload.sex,
    is_pregnant: payload.is_pregnant ? 1 : 0,
    trimester: payload.is_pregnant ? payload.trimester ?? 2 : null,
    village: payload.village,
    facility_id: "fac-sanwer",
    facility_name: "PHC Sanwer (Mobile)",
  };
  db.patients = [pat, ...db.patients];
  saveDb(db);
  return pat;
}

export function localGetTrends(patientId: string): { patient_code: string; points: TrendPoint[] } {
  const db = loadDb();
  const pat = db.patients.find((p) => p.id === patientId);
  const points: TrendPoint[] = db.screenings
    .filter((s) => s.patient_id === patientId && s.hb_estimate !== null)
    .sort((a, b) => (a.captured_at || "").localeCompare(b.captured_at || ""))
    .map((s) => ({
      screening_id: s.screening_id,
      captured_at: s.captured_at || "",
      status: s.status,
      hb_pred: s.hb_estimate!,
      hb_low: s.hb_interval?.low ?? s.hb_estimate!,
      hb_high: s.hb_interval?.high ?? s.hb_estimate!,
      severity: s.severity?.level || "unknown",
      borderline: Boolean(s.severity?.borderline),
    }));
  return { patient_code: pat?.patient_code || patientId, points };
}

export async function localCreateScreening(payload: {
  patient_id: string;
  image_base64?: string;
  sample_preset?: string;
  manual_bbox?: [number, number, number, number];
  captured_at?: string;
}): Promise<ScreeningResult> {
  const db = loadDb();
  const pat = db.patients.find((p) => p.id === payload.patient_id);
  if (!pat) throw new Error("Selected patient not found.");

  const imgSrc = payload.image_base64 || localSampleImageUrl(payload.sample_preset || "clinical_anemic");
  const result = await runOnDeviceInference({
    imageSrc: imgSrc,
    ageYears: pat.age_years,
    sex: pat.sex,
    isPregnant: Boolean(pat.is_pregnant),
    trimester: pat.trimester,
    manualBbox: payload.manual_bbox,
    patientId: pat.id,
    patientCode: pat.patient_code,
    patientName: pat.display_name,
    village: pat.village,
    facilityName: pat.facility_name,
    capturedAt: payload.captured_at,
  });

  sessionImageCache.set(result.screening_id, result.images);
  db.screenings = [result, ...db.screenings];
  saveDb(db);
  return result;
}

export function localListScreenings(): ScreeningResult[] {
  const db = loadDb();
  return db.screenings.map((s) => {
    const cached = sessionImageCache.get(s.screening_id);
    return cached ? { ...s, images: cached } : s;
  });
}

export function localDownloadPdf(screeningId: string): void {
  const db = loadDb();
  const scr = db.screenings.find((s) => s.screening_id === screeningId);
  if (!scr) throw new Error("Screening record not found.");
  const cachedImgs = sessionImageCache.get(screeningId);
  const fullScr = cachedImgs ? { ...scr, images: cachedImgs } : scr;
  const pat = db.patients.find((p) => p.id === scr.patient_id);
  generateOnDevicePdf(fullScr, pat);
}

export function localSubmitReview(
  screeningId: string,
  payload: { decision: "agree" | "disagree" | "refer"; lab_hb?: number | null; remark?: string }
): void {
  const db = loadDb();
  const scr = db.screenings.find((s) => s.screening_id === screeningId);
  if (!scr) throw new Error("Screening not found.");
  db.reviews = [
    {
      id: `rev-loc-${Date.now().toString(36)}`,
      screening_id: screeningId,
      patient_code: scr.patient_code || scr.patient_id,
      pred_hb: scr.hb_estimate ?? 0,
      lab_hb: payload.lab_hb ?? null,
      decision: payload.decision,
      severity: scr.severity?.level || "unknown",
      remark: payload.remark || "",
      created_at: new Date().toISOString(),
    },
    ...db.reviews,
  ];
  saveDb(db);
}

export function localAnalyticsSummary(): AnalyticsSummary {
  const db = loadDb();
  const completed = db.screenings.filter((s) => s.hb_estimate !== null);
  const sevCounts: Record<string, number> = { normal: 0, mild: 0, moderate: 0, severe: 0 };
  for (const s of completed) {
    const lvl = s.severity?.level || "normal";
    if (lvl in sevCounts) sevCounts[lvl]++;
  }
  const anemic = sevCounts.mild + sevCounts.moderate + sevCounts.severe;
  const hbs = completed.map((s) => s.hb_estimate!).filter((v) => Number.isFinite(v));
  const meanHb = hbs.length ? Number((hbs.reduce((a, b) => a + b, 0) / hbs.length).toFixed(2)) : null;

  return {
    total_screenings: db.screenings.length,
    completed_screenings: completed.length,
    rejected_quality_count: db.screenings.length - completed.length,
    rejection_rate: db.screenings.length ? Number(((db.screenings.length - completed.length) / db.screenings.length).toFixed(3)) : 0,
    anemic_count: anemic,
    anemic_rate: completed.length ? Number((anemic / completed.length).toFixed(3)) : 0,
    severe_count: sevCounts.severe,
    mean_hb: meanHb,
    severity_breakdown: sevCounts,
    facility_breakdown: FACILITIES.map((f) => {
      const fPats = new Set(db.patients.filter((p) => p.facility_id === f.id).map((p) => p.id));
      const fScrs = completed.filter((s) => fPats.has(s.patient_id));
      return {
        facility_id: f.id,
        facility_name: f.name,
        total: fScrs.length,
        anemic: fScrs.filter((s) => s.severity?.level && s.severity.level !== "normal").length,
      };
    }),
  };
}

export function localGeoAnalytics(): { items: GeoFacilityPoint[]; district: string } {
  const db = loadDb();
  const items: GeoFacilityPoint[] = FACILITIES.map((f) => {
    const fPats = new Set(db.patients.filter((p) => p.facility_id === f.id).map((p) => p.id));
    const fScrs = db.screenings.filter((s) => fPats.has(s.patient_id) && s.hb_estimate !== null);
    const anemic = fScrs.filter((s) => s.severity?.level && s.severity.level !== "normal").length;
    const severe = fScrs.filter((s) => s.severity?.level === "severe").length;
    const rate = fScrs.length ? Number((anemic / fScrs.length).toFixed(3)) : 0;
    const hbs = fScrs.map((s) => s.hb_estimate!);
    const risk: "low" | "moderate" | "high" = severe > 0 || rate >= 0.65 ? "high" : rate >= 0.35 ? "moderate" : "low";
    return {
      facility_id: f.id,
      name: f.name,
      block: f.block,
      lat: f.lat,
      lon: f.lon,
      total: fScrs.length,
      anemic_count: anemic,
      severe_count: severe,
      anemic_rate: rate,
      mean_hb: hbs.length ? Number((hbs.reduce((a, b) => a + b, 0) / hbs.length).toFixed(2)) : null,
      risk_level: risk,
    };
  });
  return { items, district: "Indore, Madhya Pradesh (On-Device)" };
}

export function localModelAgreement(): ModelAgreementData {
  const db = loadDb();
  const paired = db.reviews.filter((r) => r.lab_hb !== null);
  const errs = paired.map((r) => r.pred_hb - r.lab_hb!);
  const n = paired.length;
  return {
    paired_count: n,
    mae: n ? Number((errs.reduce((s, e) => s + Math.abs(e), 0) / n).toFixed(2)) : null,
    rmse: n ? Number(Math.sqrt(errs.reduce((s, e) => s + e * e, 0) / n).toFixed(2)) : null,
    mean_bias: n ? Number((errs.reduce((s, e) => s + e, 0) / n).toFixed(2)) : null,
    items: paired.map((r) => ({
      screening_id: r.screening_id,
      patient_code: r.patient_code,
      pred_hb: r.pred_hb,
      lab_hb: r.lab_hb!,
      error: Number((r.pred_hb - r.lab_hb!).toFixed(2)),
      decision: r.decision,
      severity: r.severity,
    })),
  };
}

export function localExportCsvText(): string {
  const db = loadDb();
  const header = "screening_id,patient_code,captured_at,village,age_years,sex,hb_pred,severity,roi_source,model_version";
  const rows = db.screenings.map((s) =>
    [
      s.screening_id,
      s.patient_code || "",
      s.captured_at || "",
      s.village || "",
      s.age_years ?? "",
      s.sex || "",
      s.hb_estimate ?? "",
      s.severity?.level || "",
      s.roi_source,
      s.model_version,
    ].join(",")
  );
  return [header, ...rows].join("\n");
}

export async function localFetchModels(): Promise<{ items: ModelVersionRecord[]; who_thresholds: Record<string, unknown> }> {
  const { bundle } = await loadMobileModelBundle();
  return {
    items: [
      {
        id: "mv-100-ocusense-mobile",
        version: `${bundle.version} (Standalone On-Device)`,
        is_active: true,
        metrics: {
          execution_mode: "100% On-Device TypeScript Engine (Zero Laptop/Server Required)",
          ensemble: bundle.ensemble,
          conformal: bundle.conformal,
          ...bundle.metrics_summary,
        },
        metadata: { version: bundle.version },
        created_at: "2026-12-07T09:00:00Z",
      },
    ],
    who_thresholds: bundle.who_thresholds,
  };
}
