"""ReportLab A4 PDF screening report generator with embedded ROI & CNN CAM saliency visuals."""

from __future__ import annotations

import io
import textwrap

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def _safe_str(text: object) -> str:
    """Normalize unsupported punctuation cleanly for Helvetica PDF rendering."""
    replacements = {
        "—": "-",
        "–": "-",
        "≥": ">=",
        "≤": "<=",
        "•": "*",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _to_image_reader(img_obj: object) -> ImageReader | None:
    if img_obj is None:
        return None
    if isinstance(img_obj, bytes):
        return ImageReader(io.BytesIO(img_obj))
    if hasattr(img_obj, "save"):
        buf = io.BytesIO()
        img_obj.save(buf, format="PNG")
        buf.seek(0)
        return ImageReader(buf)
    return None


def generate_screening_pdf(
    screening: dict,
    patient: dict,
    advice: dict,
    images: dict | None = None,
) -> bytes:
    """Generate a single-page A4 PDF 1.4 screening report for an OcuSense screening."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4, pdfVersion=(1, 4))
    w_page, h_page = A4  # 595.27 x 841.89

    primary = colors.Color(0.055, 0.305, 0.443)
    slate = colors.Color(0.12, 0.16, 0.22)
    muted = colors.Color(0.38, 0.44, 0.52)
    card_bg = colors.Color(0.945, 0.969, 0.984)
    border = colors.Color(0.82, 0.86, 0.90)

    # Header banner
    c.setFillColor(primary)
    c.rect(36, 756, 523, 54, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, 788, "OCUSENSE (HemoLens) - AI Anaemia Screening Report")
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.Color(0.84, 0.93, 0.98))
    c.drawString(
        50,
        770,
        "Non-Invasive Palpebral Conjunctiva Screening System (SDG 3: Good Health & Well-Being)",
    )

    # Metadata bar
    c.setFillColor(slate)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(36, 738, _safe_str(f"Screening ID: {screening.get('screening_id', '-')}"))
    c.setFont("Helvetica", 9)
    c.drawString(295, 738, _safe_str(f"Captured: {screening.get('captured_at', '-')}"))
    c.drawString(
        36,
        724,
        _safe_str(f"Model Version: {screening.get('model_version', 'ocusense-v1.0.0')}"),
    )
    c.drawString(295, 724, _safe_str(f"ROI Source: {screening.get('roi_source', 'auto')}"))
    c.setStrokeColor(border)
    c.line(36, 714, 559, 714)

    # 1. Patient Demographics
    c.setFillColor(primary)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(36, 697, "1. Patient Demographics")

    preg_str = "No"
    if patient.get("is_pregnant"):
        tri = patient.get("trimester")
        preg_str = f"Yes (Trimester {tri})" if tri else "Yes"

    c.setFillColor(slate)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(44, 680, _safe_str(f"Patient Code: {patient.get('patient_code', '-')}"))
    c.setFont("Helvetica", 9.5)
    c.drawString(
        260,
        680,
        _safe_str(f"Name: {patient.get('display_name') or 'Not recorded (Minimal PII)'}"),
    )
    c.drawString(44, 665, _safe_str(f"Age: {patient.get('age_years', '-')} years"))
    c.drawString(180, 665, _safe_str(f"Sex: {patient.get('sex', '-')}"))
    c.drawString(260, 665, _safe_str(f"Pregnancy: {preg_str}"))
    c.drawString(44, 650, _safe_str(f"Village / Area: {patient.get('village', '-')}"))
    c.drawString(260, 650, _safe_str(f"Facility ID: {patient.get('facility_id', '-')}"))
    c.setStrokeColor(border)
    c.line(36, 639, 559, 639)

    # 2. Screening Estimate & WHO Classification
    c.setFillColor(primary)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(36, 622, "2. Screening Estimate & WHO 2024 Classification")

    c.setFillColor(card_bg)
    c.setStrokeColor(border)
    c.roundRect(36, 534, 523, 80, 5, stroke=1, fill=1)

    hb_est = screening.get("hb_estimate")
    interval = screening.get("hb_interval") or {}
    sev = screening.get("severity") or {}
    sev_level = str(sev.get("level", "unknown")).upper()

    if hb_est is not None:
        c.setFillColor(primary)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(50, 592, _safe_str(f"Estimated Haemoglobin: {float(hb_est):.1f} g/dL"))

        low = interval.get("low", "-")
        high = interval.get("high", "-")
        conf = int(float(interval.get("confidence", 0.90)) * 100)
        c.setFillColor(slate)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(50, 573, _safe_str(f"{conf}% Conformal Interval: {low} - {high} g/dL"))

        sev_color = (
            colors.Color(0.72, 0.14, 0.14)
            if sev_level in {"MODERATE", "SEVERE"}
            else (
                colors.Color(0.72, 0.42, 0.04)
                if sev_level == "MILD"
                else colors.Color(0.08, 0.42, 0.25)
            )
        )
        c.setFillColor(sev_color)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(325, 592, _safe_str(f"WHO Severity: {sev_level}"))

        anaemia_p = screening.get("anemia_probability")
        if anaemia_p is None:
            anaemia_p = screening.get("anemia_prob") or 0.0
        c.setFillColor(slate)
        c.setFont("Helvetica", 9.5)
        c.drawString(325, 573, _safe_str(f"Anaemia Probability: {int(float(anaemia_p) * 100)}%"))

        c.drawString(
            50,
            555,
            _safe_str(
                f"WHO Group: {sev.get('group_label', '-')}  |  Normal Cutoff >= {sev.get('threshold_used', '-')} g/dL"
            ),
        )
        if sev.get("borderline"):
            c.setFillColor(colors.Color(0.72, 0.36, 0.04))
            c.setFont("Helvetica-Bold", 8.5)
            c.drawString(
                50,
                542,
                "NOTE: Prediction interval straddles WHO cutoff (Borderline). Confirmatory CBC blood test recommended.",
            )
    else:
        c.setFillColor(colors.Color(0.72, 0.14, 0.14))
        c.setFont("Helvetica-Bold", 13)
        c.drawString(50, 584, _safe_str(f"Status: {screening.get('status', 'rejected_quality').upper()}"))
        c.setFillColor(slate)
        c.setFont("Helvetica", 9.5)
        c.drawString(
            50,
            564,
            "No haemoglobin estimate generated because automated image quality checks did not pass.",
        )

    # 3. Quality Gate & Visual Explainability (ROI + CAM Heatmap)
    y_next = 516
    q = screening.get("quality") or {}
    c.setFillColor(primary)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(36, y_next, "3. Automated Quality Gate & Visual Biomarker Explainability")

    q_status = "PASSED" if q.get("passed") else "FAILED"
    c.setFillColor(slate)
    c.setFont("Helvetica", 8.5)
    c.drawString(
        44,
        y_next - 16,
        _safe_str(
            f"Quality: {q_status}  |  Blur: {q.get('blur_score', '-')}  |  Brightness: {q.get('brightness_score', '-')}  |  "
            f"Glare: {q.get('glare_ratio', '-')}  |  ROI Coverage: {q.get('roi_coverage', '-')}"
        ),
    )

    roi_reader = _to_image_reader((images or {}).get("roi"))
    cam_reader = _to_image_reader((images or {}).get("heatmap"))

    if roi_reader or cam_reader:
        thumb_y = y_next - 118
        if roi_reader:
            c.setStrokeColor(border)
            c.rect(44, thumb_y, 130, 88, stroke=1, fill=0)
            c.drawImage(roi_reader, 46, thumb_y + 2, width=126, height=84, preserveAspectRatio=True, anchor="c")
            c.setFillColor(muted)
            c.setFont("Helvetica", 7.5)
            c.drawString(44, thumb_y - 10, "Isolated Conjunctiva ROI")
        if cam_reader:
            c.setStrokeColor(border)
            c.rect(192, thumb_y, 130, 88, stroke=1, fill=0)
            c.drawImage(cam_reader, 194, thumb_y + 2, width=126, height=84, preserveAspectRatio=True, anchor="c")
            c.setFillColor(muted)
            c.setFont("Helvetica", 7.5)
            c.drawString(192, thumb_y - 10, "CNN CAM Saliency Map")

        # Biomarker drivers next to thumbnails
        c.setFillColor(slate)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(340, thumb_y + 78, "Top Biomarker Drivers:")
        c.setFont("Helvetica", 8)
        top_feats = (screening.get("explanation") or {}).get("top_features") or []
        fy = thumb_y + 64
        for feat in top_feats[:4]:
            lbl = _safe_str(str(feat.get("label", feat.get("name", "")))[:34])
            eff = feat.get("effect", 0.0)
            sign = "+" if float(eff) >= 0 else ""
            c.drawString(340, fy, _safe_str(f"* {lbl}: {sign}{eff} g/dL"))
            fy -= 14

        y_after_sec3 = thumb_y - 22
    else:
        y_after_sec3 = y_next - 30

    c.setStrokeColor(border)
    c.line(36, y_after_sec3, 559, y_after_sec3)

    # 4. Curated Nutrition & Referral Guidance
    y_cur = y_after_sec3 - 18
    c.setFillColor(primary)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(36, y_cur, "4. Curated Nutrition & Referral Guidance (Anaemia Mukt Bharat)")
    y_cur -= 16

    c.setFillColor(slate)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(44, y_cur, _safe_str(advice.get("title", "Screening Follow-up Advice")))
    y_cur -= 14

    c.setFont("Helvetica", 8.8)
    for line in textwrap.wrap(_safe_str(advice.get("summary", "")), width=95):
        c.drawString(44, y_cur, line)
        y_cur -= 11.5

    y_cur -= 4
    c.setFont("Helvetica-Bold", 8.8)
    c.drawString(44, y_cur, "Dietary Guidance:")
    y_cur -= 12
    c.setFont("Helvetica", 8.6)
    for item in advice.get("foods", [])[:4]:
        for idx, subline in enumerate(textwrap.wrap(_safe_str(item), width=90)):
            prefix = "* " if idx == 0 else "  "
            c.drawString(52, y_cur, prefix + subline)
            y_cur -= 11

    y_cur -= 3
    for label, key in [("Supplementation:", "supplementation"), ("Referral Action:", "referral")]:
        val = advice.get(key)
        if val and y_cur > 105:
            c.setFont("Helvetica-Bold", 8.8)
            c.drawString(44, y_cur, label)
            y_cur -= 11
            c.setFont("Helvetica", 8.6)
            for subline in textwrap.wrap(_safe_str(val), width=90):
                c.drawString(52, y_cur, subline)
                y_cur -= 11
            y_cur -= 2

    # Disclaimer footer box
    c.setFillColor(colors.Color(0.996, 0.953, 0.780))
    c.setStrokeColor(colors.Color(0.88, 0.72, 0.35))
    c.roundRect(36, 38, 523, 46, 4, stroke=1, fill=1)
    c.setFillColor(colors.Color(0.57, 0.25, 0.05))
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(46, 70, "IMPORTANT MEDICAL DISCLAIMER")
    c.setFillColor(colors.Color(0.35, 0.20, 0.05))
    c.setFont("Helvetica", 8)
    c.drawString(
        46,
        56,
        "OcuSense (HemoLens) is a non-invasive screening-support system. It is NOT a medical diagnostic device and NOT a",
    )
    c.drawString(
        46,
        45,
        "substitute for a laboratory Complete Blood Count (CBC) test. Always verify screening results with a qualified clinician.",
    )

    c.showPage()
    c.save()
    return buf.getvalue()
