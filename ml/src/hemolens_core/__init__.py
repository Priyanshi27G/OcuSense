"""Shared CV/ML core package for HemoLens (train and serve parity)."""

__version__ = "0.1.0-prototype"

from hemolens_core.color import normalize_shades_of_gray, rgb_to_lab
from hemolens_core.features import extract_features
from hemolens_core.predictor import run_inference_pipeline
from hemolens_core.quality import QualityCheckResult, assess_image_quality, compute_laplacian_variance
from hemolens_core.sample_generator import generate_synthetic_eye_image
from hemolens_core.segmentation import SegmentationResult, segment_conjunctiva
from hemolens_core.severity import SeverityResult, classify_who_severity

__all__ = [
    "__version__",
    "QualityCheckResult",
    "SegmentationResult",
    "SeverityResult",
    "assess_image_quality",
    "classify_who_severity",
    "compute_laplacian_variance",
    "extract_features",
    "generate_synthetic_eye_image",
    "normalize_shades_of_gray",
    "rgb_to_lab",
    "run_inference_pipeline",
    "segment_conjunctiva",
]
