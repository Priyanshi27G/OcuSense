export type UserRole = "asha" | "supervisor" | "admin";

export interface UserProfile {
  id: string;
  full_name: string;
  email: string;
  phone: string;
  role: UserRole;
  facility_id: string;
  facility_name: string;
}

export interface PatientRecord {
  id: string;
  patient_code: string;
  display_name?: string | null;
  age_years: number;
  sex: "F" | "M" | "O";
  is_pregnant: number | boolean;
  trimester?: number | null;
  village: string;
  facility_id: string;
  facility_name?: string;
}

export interface TrendPoint {
  screening_id: string;
  captured_at: string;
  status: string;
  hb_pred: number;
  hb_low: number;
  hb_high: number;
  severity: string;
  borderline: number | boolean;
}

export interface SamplePresetItem {
  preset: string;
  kind: "clinical" | "synthetic";
  title: string;
  source?: string;
  ground_truth_hb?: number;
  age_years?: number;
  sex?: string;
}

export interface QualityReport {
  passed: boolean;
  blur_score: number;
  brightness_score: number;
  glare_ratio: number;
  roi_coverage: number;
  resolution_ok: boolean;
  reasons: string[];
  warnings: string[];
}

export interface AdviceCard {
  title: string;
  summary: string;
  foods: string[];
  supplementation?: string;
  referral?: string;
}

export interface ScreeningResult {
  screening_id: string;
  patient_id: string;
  patient_code?: string;
  patient_name?: string | null;
  age_years?: number;
  sex?: string;
  village?: string;
  facility_name?: string;
  status: "completed" | "rejected_quality" | "low_confidence" | "failed";
  hb_estimate: number | null;
  hb_interval: { low: number; high: number; confidence: number } | null;
  anemia_probability: number | null;
  severity: {
    level: "normal" | "mild" | "moderate" | "severe" | "unknown";
    threshold_used: number | null;
    borderline: boolean;
    group_label: string;
  } | null;
  quality: QualityReport;
  roi_source: string;
  explanation: {
    top_features: Array<{ name: string; label: string; value: number; effect: number }>;
  };
  images: {
    original_url: string;
    roi_url: string | null;
    heatmap_url: string | null;
  };
  report_pdf_url: string;
  model_version: string;
  latency_ms: number;
  captured_at?: string;
  latest_review?: {
    lab_hb: number | null;
    decision: string;
    remark: string | null;
    reviewed_at: string;
  } | null;
  advice?: AdviceCard;
  disclaimer: string;
}

export interface AnalyticsSummary {
  total_screenings: number;
  completed_screenings: number;
  rejected_quality_count: number;
  rejection_rate: number;
  anemic_count: number;
  anemic_rate: number;
  severe_count: number;
  mean_hb: number | null;
  severity_breakdown: Record<string, number>;
  facility_breakdown: Array<{
    facility_id: string;
    facility_name: string;
    total: number;
    anemic: number;
  }>;
}

export interface GeoFacilityPoint {
  facility_id: string;
  name: string;
  block: string;
  lat: number;
  lon: number;
  total: number;
  anemic_count: number;
  severe_count: number;
  anemic_rate: number;
  mean_hb: number | null;
  risk_level: "low" | "moderate" | "high";
}

export interface ModelAgreementData {
  paired_count: number;
  mae: number | null;
  rmse: number | null;
  mean_bias: number | null;
  items: Array<{
    screening_id: string;
    patient_code: string;
    pred_hb: number;
    lab_hb: number;
    error: number;
    decision: string;
    severity: string;
  }>;
}

export interface ModelVersionRecord {
  id: string;
  version: string;
  is_active: boolean;
  metrics: Record<string, unknown>;
  metadata: Record<string, unknown>;
  created_at: string;
}
