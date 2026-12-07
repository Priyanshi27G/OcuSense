"""Download public clinical datasets (CP-AnemiC & Anemia-seg) and build leakage-free manifests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download
import numpy as np
import openpyxl
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "ml" / "data" / "raw"
DATA_DIR = REPO_ROOT / "ml" / "data"
SAMPLES_DIR = REPO_ROOT / "backend" / "app" / "assets" / "samples"


def download_datasets() -> tuple[Path, Path]:
    """Download CP-AnemiC and Anemia-seg from Hugging Face Hub without git-lfs issues."""
    cp_dir = RAW_DIR / "cp_anemic"
    seg_dir = RAW_DIR / "anemia_seg"
    cp_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading dawahealth/anaemia-conjunctival (CP-AnemiC)...")
    snapshot_download(
        repo_id="dawahealth/anaemia-conjunctival",
        repo_type="dataset",
        local_dir=str(cp_dir),
    )
    print("Downloading bharath56858/Anemia-seg (Apache-2.0)...")
    snapshot_download(
        repo_id="bharath56858/Anemia-seg",
        repo_type="dataset",
        local_dir=str(seg_dir),
    )
    return cp_dir, seg_dir


def build_anemia_seg_manifest(seg_dir: Path) -> list[dict]:
    """Build patient-grouped train/val/test manifest for Anemia-seg polygon masks."""
    records: list[dict] = []
    for folder in ("train", "val", "test"):
        img_dir = seg_dir / folder / "images"
        lbl_dir = seg_dir / folder / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists() or lbl_path.stat().st_size == 0:
                continue
            group_id = img_path.stem.split("-aug")[0]
            with Image.open(img_path) as im:
                w, h = im.size
            records.append(
                {
                    "sample_id": f"{folder}_{img_path.stem}",
                    "group_id": group_id,
                    "orig_split": folder,
                    "image_path": str(img_path.relative_to(REPO_ROOT)),
                    "label_path": str(lbl_path.relative_to(REPO_ROOT)),
                    "width": w,
                    "height": h,
                }
            )

    groups = np.array([r["group_id"] for r in records])
    idx_all = np.arange(len(records))

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trainval_idx, test_idx = next(gss1.split(idx_all, groups=groups))

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
    tr_rel, val_rel = next(gss2.split(trainval_idx, groups=groups[trainval_idx]))
    train_idx = trainval_idx[tr_rel]
    val_idx = trainval_idx[val_rel]

    for i in train_idx:
        records[i]["split"] = "train"
    for i in val_idx:
        records[i]["split"] = "val"
    for i in test_idx:
        records[i]["split"] = "test"

    # Leakage assertion
    tr_g = {records[i]["group_id"] for i in train_idx}
    va_g = {records[i]["group_id"] for i in val_idx}
    te_g = {records[i]["group_id"] for i in test_idx}
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g), (
        "Group leakage detected in Anemia-seg splits!"
    )

    out_csv = DATA_DIR / "anemia_seg_manifest.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "group_id", "orig_split", "split", "image_path", "label_path", "width", "height"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(
        f"Saved {out_csv}: total={len(records)} "
        f"(train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, "
        f"unique_groups={len(tr_g | va_g | te_g)})"
    )
    return records


def build_cp_anemic_manifest(cp_dir: Path) -> list[dict]:
    """Parse CP-AnemiC Excel metadata and build locked stratified test + 5-fold CV manifest."""
    ds_root = cp_dir / "data" / "CP-AnemiC dataset"
    xlsx_path = ds_root / "Anemia_Data_Collection_Sheet.xlsx"

    img_index: dict[str, Path] = {}
    for sub in ("Anemic", "Non-anemic"):
        sub_dir = ds_root / sub
        if sub_dir.exists():
            for p in sub_dir.iterdir():
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    img_index[p.stem.strip()] = p

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)
    header = [str(c).strip() if c is not None else "" for c in next(rows_iter)]
    col_idx = {name: i for i, name in enumerate(header)}

    records: list[dict] = []
    for row in rows_iter:
        if not row or row[col_idx["IMAGE_ID"]] is None:
            continue
        img_id = str(row[col_idx["IMAGE_ID"]]).strip()
        img_path = img_index.get(img_id)
        if img_path is None:
            continue
        hb_raw = row[col_idx["HB_LEVEL"]]
        if hb_raw is None:
            continue
        hb_val = round(float(hb_raw), 2)
        age_m = float(row[col_idx["Age(Months)"]] or 24.0)
        gender_raw = str(row[col_idx["GENDER"]] or "Female").strip().lower()
        sex = "F" if "female" in gender_raw else "M"
        sev = str(row[col_idx["Severity"]] or "").strip()
        remark = str(row[col_idx["REMARK"]] or "").strip()
        anemic_flag = 1 if ("anemic" in remark.lower() and "non" not in remark.lower()) else 0
        hospital = str(row[col_idx["HOSPITAL"]] or "").strip()
        region = str(row[col_idx["REGION"]] or "").strip()

        with Image.open(img_path) as im:
            w, h = im.size

        records.append(
            {
                "sample_id": img_id,
                "patient_id": f"CP_{img_id}",
                "image_path": str(img_path.relative_to(REPO_ROOT)),
                "hb": hb_val,
                "age_months": round(age_m, 1),
                "age_years": round(age_m / 12.0, 3),
                "sex": sex,
                "clinical_severity": sev,
                "anemic_clinical": anemic_flag,
                "hospital": hospital,
                "region": region,
                "width": w,
                "height": h,
            }
        )

    # Stratify by 4 Hb quantile bins to lock 15% held-out test set + 5-fold CV on train
    hbs = np.array([r["hb"] for r in records])
    q_edges = np.quantile(hbs, [0.0, 0.25, 0.50, 0.75, 1.0])
    hb_bins = np.digitize(hbs, q_edges[1:-1], right=True)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, test_idx = next(sss.split(np.arange(len(records)), hb_bins))

    for i in test_idx:
        records[i]["split"] = "test"
        records[i]["fold"] = -1

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_bins = hb_bins[train_idx]
    for fold_id, (_, val_rel) in enumerate(skf.split(train_idx, train_bins)):
        for rel_i in val_rel:
            idx = train_idx[rel_i]
            records[idx]["split"] = "train"
            records[idx]["fold"] = fold_id

    train_pids = {records[i]["patient_id"] for i in train_idx}
    test_pids = {records[i]["patient_id"] for i in test_idx}
    assert train_pids.isdisjoint(test_pids), "Patient leakage detected in CP-AnemiC splits!"

    out_csv = DATA_DIR / "cp_anemic_manifest.csv"
    fieldnames = [
        "sample_id", "patient_id", "split", "fold", "image_path", "hb",
        "age_months", "age_years", "sex", "clinical_severity", "anemic_clinical",
        "hospital", "region", "width", "height",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(
        f"Saved {out_csv}: total={len(records)} "
        f"(train={len(train_idx)}, test={len(test_idx)}, "
        f"hb_min={hbs.min():.1f}, hb_max={hbs.max():.1f}, hb_mean={hbs.mean():.2f})"
    )
    return records


def export_demo_clinical_samples(cp_records: list[dict], seg_records: list[dict]) -> None:
    """Copy 3 representative held-out test images to backend assets for live clinical demos."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    cp_test = [r for r in cp_records if r["split"] == "test"]
    anemic_candidates = [r for r in cp_test if r["anemic_clinical"] == 1 and 7.5 <= r["hb"] <= 9.8 and r["width"] >= 200]
    normal_candidates = [r for r in cp_test if r["anemic_clinical"] == 0 and r["hb"] >= 12.0 and r["width"] >= 200]
    seg_test = sorted([r for r in seg_records if r["split"] == "test"], key=lambda r: r["width"] * r["height"], reverse=True)

    anemic_pick = anemic_candidates[0] if anemic_candidates else [r for r in cp_test if r["anemic_clinical"] == 1][0]
    normal_pick = normal_candidates[0] if normal_candidates else [r for r in cp_test if r["anemic_clinical"] == 0][0]
    seg_pick = seg_test[0]

    shutil.copy2(REPO_ROOT / anemic_pick["image_path"], SAMPLES_DIR / "clinical_anemic.png")
    shutil.copy2(REPO_ROOT / normal_pick["image_path"], SAMPLES_DIR / "clinical_normal.png")
    shutil.copy2(REPO_ROOT / seg_pick["image_path"], SAMPLES_DIR / "clinical_fulleye.jpg")

    meta = {
        "clinical_anemic": {
            "filename": "clinical_anemic.png",
            "title": f"Real Clinical Case — Anemic (Lab Hb {anemic_pick['hb']} g/dL)",
            "source": f"CP-AnemiC Held-Out Test ({anemic_pick['sample_id']}, {anemic_pick['hospital']})",
            "ground_truth_hb": anemic_pick["hb"],
            "age_years": anemic_pick["age_years"],
            "sex": anemic_pick["sex"],
        },
        "clinical_normal": {
            "filename": "clinical_normal.png",
            "title": f"Real Clinical Case — Non-Anemic (Lab Hb {normal_pick['hb']} g/dL)",
            "source": f"CP-AnemiC Held-Out Test ({normal_pick['sample_id']}, {normal_pick['hospital']})",
            "ground_truth_hb": normal_pick["hb"],
            "age_years": normal_pick["age_years"],
            "sex": normal_pick["sex"],
        },
        "clinical_fulleye": {
            "filename": "clinical_fulleye.jpg",
            "title": "Real Full-Eye Photo (U-Net ROI Segmentation Demo)",
            "source": f"Anemia-seg Held-Out Test ({seg_pick['sample_id']}, Apache-2.0)",
            "ground_truth_hb": None,
            "age_years": 25.0,
            "sex": "F",
        },
    }
    (SAMPLES_DIR / "samples_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported 3 clinical demo samples to {SAMPLES_DIR}")


def main() -> None:
    cp_dir, seg_dir = download_datasets()
    seg_records = build_anemia_seg_manifest(seg_dir)
    cp_records = build_cp_anemic_manifest(cp_dir)
    export_demo_clinical_samples(cp_records, seg_records)


if __name__ == "__main__":
    main()
