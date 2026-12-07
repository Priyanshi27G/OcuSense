"""WHO 2024 age-, sex-, and pregnancy-aware anaemia severity classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass
class SeverityResult:
    """WHO anaemia classification outcome with threshold and borderline indicator."""

    level: str
    threshold_used: float
    group_label: str
    borderline: bool

    def to_dict(self) -> dict:
        """Convert severity outcome into a JSON-serializable dictionary."""
        return asdict(self)


@lru_cache(maxsize=1)
def load_who_thresholds() -> dict:
    """Load WHO threshold configuration from ml/configs/who_thresholds.yaml."""
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "who_thresholds.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["groups"]


def _select_who_group_key(
    age_years: float, sex: str, is_pregnant: bool = False, trimester: int | None = None
) -> str:
    """Map patient demographics to a WHO 2024 cutoff group key."""
    if age_years < 2.0:
        return "children_6_23m"
    if age_years < 5.0:
        return "children_24_59m"
    if age_years < 12.0:
        return "children_5_11y"
    if age_years < 15.0:
        return "adolescents_12_14y"

    sex_norm = (sex or "F").strip().upper()
    if sex_norm == "M":
        return "men_15_plus"
    if is_pregnant:
        if trimester == 2:
            return "pregnant_t2"
        return "pregnant_t1_t3"
    return "non_pregnant_women"


def classify_who_severity(
    hb: float,
    age_years: float,
    sex: str,
    is_pregnant: bool = False,
    trimester: int | None = None,
    hb_interval: tuple[float, float] | None = None,
) -> SeverityResult:
    """Classify predicted Hb (g/dL) into WHO severity level (normal/mild/moderate/severe)."""
    groups = load_who_thresholds()
    group_key = _select_who_group_key(age_years, sex, is_pregnant=is_pregnant, trimester=trimester)
    cfg = groups[group_key]

    normal_min = float(cfg["normal_min"])
    mild_min = float(cfg["mild_min"])
    moderate_min = float(cfg["moderate_min"])

    if hb >= normal_min:
        level = "normal"
    elif hb >= mild_min:
        level = "mild"
    elif hb >= moderate_min:
        level = "moderate"
    else:
        level = "severe"

    borderline = abs(hb - normal_min) <= 0.35
    if hb_interval is not None:
        lo, hi = hb_interval
        if lo < normal_min <= hi:
            borderline = True

    return SeverityResult(
        level=level,
        threshold_used=normal_min,
        group_label=cfg["label"],
        borderline=bool(borderline),
    )
