import { jsPDF } from "jspdf";
import type { PatientRecord, ScreeningResult } from "../types/api";

export function generateOnDevicePdf(screening: ScreeningResult, patient?: PatientRecord): void {
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const primary: [number, number, number] = [14, 78, 113];

  // Header Banner
  doc.setFillColor(...primary);
  doc.rect(36, 32, 523, 54, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(15);
  doc.text("OCUSENSE (HemoLens) - On-Device AI Screening Report", 50, 56);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.text("Standalone Mobile Palpebral Conjunctiva Screening (UN SDG 3)", 50, 74);

  // Meta
  doc.setTextColor(30, 41, 59);
  doc.setFontSize(9);
  doc.text(`Screening ID: ${screening.screening_id}`, 36, 104);
  doc.text(`Captured: ${(screening.captured_at || "").slice(0, 19).replace("T", " ")}`, 300, 104);
  doc.text(`Model: ${screening.model_version}`, 36, 118);
  doc.text(`ROI Method: ${screening.roi_source} (${screening.latency_ms} ms)`, 300, 118);
  doc.setDrawColor(203, 213, 225);
  doc.line(36, 126, 559, 126);

  // Patient
  doc.setTextColor(...primary);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("1. Patient Demographics", 36, 145);
  doc.setTextColor(30, 41, 59);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.text(`Patient Code: ${patient?.patient_code || screening.patient_code || "-"}`, 44, 162);
  doc.text(`Name: ${patient?.display_name || screening.patient_name || "Minimal PII"}`, 270, 162);
  doc.text(`Age / Sex: ${patient?.age_years ?? screening.age_years ?? "-"} yrs / ${patient?.sex ?? screening.sex ?? "-"}`, 44, 177);
  doc.text(`Village: ${patient?.village || screening.village || "-"}`, 270, 177);

  // Estimate Box
  doc.setTextColor(...primary);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("2. Haemoglobin Estimate & WHO 2024 Triage", 36, 204);
  doc.setFillColor(240, 249, 255);
  doc.roundedRect(36, 214, 523, 76, 5, 5, "FD");

  doc.setTextColor(...primary);
  doc.setFontSize(16);
  doc.text(`Estimated Haemoglobin: ${screening.hb_estimate?.toFixed(1) ?? "--"} g/dL`, 50, 238);
  doc.setFontSize(12);
  const sevLvl = (screening.severity?.level || "unknown").toUpperCase();
  doc.setTextColor(sevLvl === "SEVERE" || sevLvl === "MODERATE" ? 185 : 15, sevLvl === "NORMAL" ? 110 : 40, 40);
  doc.text(`WHO Severity: ${sevLvl}`, 350, 238);

  doc.setTextColor(30, 41, 59);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  if (screening.hb_interval) {
    doc.text(
      `90% Conformal Interval: ${screening.hb_interval.low} - ${screening.hb_interval.high} g/dL`,
      50,
      258
    );
  }
  doc.text(`Anaemia Probability: ${Math.round((screening.anemia_probability ?? 0) * 100)}%`, 350, 258);
  doc.text(
    `WHO Group: ${screening.severity?.group_label || "-"}  |  Cutoff >= ${screening.severity?.threshold_used ?? "-"} g/dL`,
    50,
    276
  );

  // Embedded ROI & CAM images if data URLs
  let yCur = 314;
  doc.setTextColor(...primary);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("3. Visual Biomarker Explainability (ROI & CNN CAM)", 36, yCur);
  yCur += 12;

  try {
    if (screening.images.roi_url?.startsWith("data:image/")) {
      doc.addImage(screening.images.roi_url, "PNG", 44, yCur, 130, 86);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8);
      doc.setTextColor(71, 85, 105);
      doc.text("Isolated Conjunctiva ROI", 44, yCur + 98);
    }
    if (screening.images.heatmap_url?.startsWith("data:image/")) {
      doc.addImage(screening.images.heatmap_url, "PNG", 192, yCur, 130, 86);
      doc.text("CNN CAM Saliency Map", 192, yCur + 98);
    }
  } catch {
    // Skip image embedding if unsupported format
  }

  doc.setTextColor(30, 41, 59);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(9);
  doc.text("Top Biomarker Drivers:", 340, yCur + 12);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  let fy = yCur + 28;
  for (const feat of screening.explanation?.top_features || []) {
    const sign = feat.effect >= 0 ? "+" : "";
    doc.text(`* ${feat.label.slice(0, 34)}: ${sign}${feat.effect} g/dL`, 340, fy);
    fy += 15;
  }

  // Advice
  yCur += 124;
  doc.setTextColor(...primary);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("4. Nutrition & Referral Guidance (Anaemia Mukt Bharat)", 36, yCur);
  yCur += 16;

  if (screening.advice) {
    doc.setTextColor(30, 41, 59);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9.5);
    doc.text(screening.advice.title, 44, yCur);
    yCur += 15;
    doc.setFont("helvetica", "normal");
    doc.setFontSize(9);
    const sumLines = doc.splitTextToSize(screening.advice.summary, 505) as string[];
    doc.text(sumLines, 44, yCur);
    yCur += sumLines.length * 12 + 8;

    for (const food of screening.advice.foods.slice(0, 4)) {
      const fLines = doc.splitTextToSize(`* ${food}`, 495) as string[];
      doc.text(fLines, 52, yCur);
      yCur += fLines.length * 11 + 3;
    }
    if (screening.advice.referral) {
      yCur += 6;
      doc.setFont("helvetica", "bold");
      doc.text("Referral Action:", 44, yCur);
      yCur += 12;
      doc.setFont("helvetica", "normal");
      const rLines = doc.splitTextToSize(screening.advice.referral, 495) as string[];
      doc.text(rLines, 52, yCur);
    }
  }

  // Disclaimer Footer
  doc.setFillColor(254, 243, 199);
  doc.roundedRect(36, 756, 523, 46, 4, 4, "F");
  doc.setTextColor(146, 64, 14);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  doc.text("IMPORTANT MEDICAL DISCLAIMER", 46, 772);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.text(
    "OcuSense is a non-invasive screening-support tool, NOT a medical diagnostic device or substitute for a laboratory CBC test.",
    46,
    788
  );

  doc.save(`OcuSense_${screening.screening_id}.pdf`);
}
