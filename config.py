# config.py
"""
Central configuration for MalTwin.
All modules import constants from here. Never hardcode paths or hyperparameters elsewhere.
"""
import os
import torch
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Repository root ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()

# ── Paths ───────────────────────────────────────────────────────────────────────
DATA_DIR        = Path(os.getenv("MALTWIN_DATA_DIR",        str(BASE_DIR / "data/malimg")))
PROCESSED_DIR   = Path(os.getenv("MALTWIN_PROCESSED_DIR",   str(BASE_DIR / "data/processed")))
MODEL_DIR       = Path(os.getenv("MALTWIN_MODEL_DIR",       str(BASE_DIR / "models")))
CHECKPOINT_DIR  = MODEL_DIR / "checkpoints"
LOG_DIR         = Path(os.getenv("MALTWIN_LOG_DIR",         str(BASE_DIR / "logs")))
REPORTS_DIR     = Path(os.getenv("MALTWIN_REPORTS_DIR",     str(BASE_DIR / "data" / "reports")))
MITRE_JSON_PATH  = BASE_DIR / "data" / "mitre_ics_mapping.json"
CLASS_NAMES_PATH = PROCESSED_DIR / "class_names.json"
DB_PATH          = LOG_DIR / "maltwin.db"
BEST_MODEL_PATH       = MODEL_DIR / "best_model.pt"
EVAL_METRICS_PATH     = PROCESSED_DIR / "eval_metrics.json"
CONFUSION_MATRIX_PATH = PROCESSED_DIR / "confusion_matrix.png"
ROC_CURVE_PATH        = PROCESSED_DIR / "roc_curves.png"
TRAINING_CURVES_PATH  = PROCESSED_DIR / "training_curves.png"
TRAINING_HISTORY_PATH = PROCESSED_DIR / "training_history.json"
UNSEEN_EVAL_PATH      = PROCESSED_DIR / "unseen_family_eval.json"
BALANCED_EVAL_PATH    = PROCESSED_DIR / "balanced_eval.json"

# ── Dynamic analysis (behavioural, IoT-23 / Digital Twin conn.log) ─────────────
DYNAMIC_DATA_DIR            = Path(os.getenv("MALTWIN_DYNAMIC_DATA_DIR", str(BASE_DIR / "data/iot23")))
DYNAMIC_MODEL_PATH          = MODEL_DIR / "dynamic_model.joblib"
DYNAMIC_METRICS_PATH        = PROCESSED_DIR / "dynamic_metrics.json"
DYNAMIC_CM_PATH             = PROCESSED_DIR / "dynamic_confusion_matrix.png"
DYNAMIC_IMPORTANCE_PATH     = PROCESSED_DIR / "dynamic_feature_importance.png"
MITRE_BEHAVIOUR_JSON_PATH   = BASE_DIR / "data" / "mitre_ics_behaviour_mapping.json"

# ─── Digital Twin (Module 1) ──────────────────────────────────────────────────
TWIN_DIR          = BASE_DIR / "twin"
TWIN_COMPOSE_FILE = TWIN_DIR / "docker-compose.yml"
TWIN_SAMPLES_DIR  = TWIN_DIR / "samples" / "bin"
TWIN_RUNS_DIR     = Path(os.getenv("MALTWIN_TWIN_RUNS_DIR", str(BASE_DIR / "data" / "twin_runs")))
TWIN_DATA_DIR     = Path(os.getenv("MALTWIN_TWIN_DATA_DIR", str(BASE_DIR / "data" / "twin")))
TWIN_IMAGE        = os.getenv("MALTWIN_TWIN_IMAGE", "maltwin-twin-node:latest")
TWIN_NETWORK      = "maltwin_iiot"
TWIN_BRIDGE       = "mt-br0"
TWIN_SUBNET       = "172.30.0.0/24"
TWIN_SANDBOX_IP   = "172.30.0.100"
ZEEK_IMAGE        = os.getenv("MALTWIN_ZEEK_IMAGE", "zeek/zeek:lts")
# "auto" uses Zeek in Docker when the image is present, else the built-in converter
TWIN_CONVERTER    = os.getenv("MALTWIN_TWIN_CONVERTER", "auto")
# Live (real) malware may only run when this is set to 1 on purpose, with approval.
TWIN_ALLOW_LIVE_SAMPLES = os.getenv("MALTWIN_ALLOW_LIVE_SAMPLES", "0") == "1"

# ── Decision thresholds ────────────────────────────────────────────────────────
# Defaults below; scripts/exp_thresholds.py --apply chooses them from validation
# data (ROC / PR analysis) and writes data/processed/thresholds.json, which is
# loaded here. An environment variable still overrides both.
THRESHOLDS_PATH = PROCESSED_DIR / "thresholds.json"


def _load_thresholds() -> dict:
    if os.getenv("MALTWIN_USE_THRESHOLDS", "1") != "1":
        return {}
    try:
        import json as _json
        with open(THRESHOLDS_PATH, encoding="utf-8") as _f:
            return {k: v for k, v in _json.load(_f).items() if isinstance(v, (int, float))}
    except (OSError, ValueError):
        return {}


_T = _load_thresholds()


def _thr(env: str, key: str, default: float) -> float:
    return float(os.getenv(env, _T.get(key, default)))


# ── Hybrid fusion ──────────────────────────────────────────────────────────────
FUSION_STATIC_WEIGHT  = _thr("MALTWIN_FUSION_STATIC_WEIGHT",  "fusion_static_weight", 0.5)
FUSION_DYNAMIC_WEIGHT = _thr("MALTWIN_FUSION_DYNAMIC_WEIGHT", "fusion_dynamic_weight", 0.5)
FUSION_MALICIOUS_THRESHOLD  = _thr("MALTWIN_FUSION_MALICIOUS",  "fusion_malicious", 0.70)
FUSION_SUSPICIOUS_THRESHOLD = _thr("MALTWIN_FUSION_SUSPICIOUS", "fusion_suspicious", 0.40)
# A view is "confident" (for the agreement category) at or above these scores
FUSION_STATIC_HIGH  = _thr("MALTWIN_FUSION_STATIC_HIGH",  "fusion_static_high", 0.80)
FUSION_DYNAMIC_HIGH = _thr("MALTWIN_FUSION_DYNAMIC_HIGH", "fusion_dynamic_high", 0.50)

# ── Dynamic model ──────────────────────────────────────────────────────────────
DYNAMIC_FLOW_THRESHOLD    = _thr("MALTWIN_DYNAMIC_FLOW_THRESHOLD", "dynamic_flow_threshold", 0.5)
DYNAMIC_CAPTURE_MALICIOUS = _thr("MALTWIN_DYNAMIC_CAPTURE_MALICIOUS", "dynamic_capture_malicious", 0.8)

# ── Static model: malware probability (1 − P(Benign)) above which a file is malware
STATIC_MALWARE_THRESHOLD = _thr("MALTWIN_STATIC_MALWARE_THRESHOLD", "static_malware_threshold", 0.5)

# Create directories at import time (safe to call repeatedly)
for _dir in [PROCESSED_DIR, MODEL_DIR, CHECKPOINT_DIR, LOG_DIR, REPORTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── Image settings ─────────────────────────────────────────────────────────────
IMG_SIZE = int(os.getenv("MALTWIN_IMG_SIZE", "128"))
# 2-D byte layout before resizing: 'malimg' matches how the training images were
# built (Nataraj et al. 2011 width table); 'square' is the earlier sqrt layout.
IMAGE_LAYOUT = os.getenv("MALTWIN_IMAGE_LAYOUT", "malimg")

# ── Training hyperparameters ───────────────────────────────────────────────────
BATCH_SIZE   = int(os.getenv("MALTWIN_BATCH_SIZE",   "32"))
EPOCHS       = int(os.getenv("MALTWIN_EPOCHS",        "30"))
LR           = float(os.getenv("MALTWIN_LR",          "0.001"))
WEIGHT_DECAY = float(os.getenv("MALTWIN_WEIGHT_DECAY","0.0001"))
LR_PATIENCE  = int(os.getenv("MALTWIN_LR_PATIENCE",   "5"))
NUM_WORKERS  = int(os.getenv("MALTWIN_NUM_WORKERS",    "4"))

# ── Dataset split ratios ───────────────────────────────────────────────────────
TRAIN_RATIO = float(os.getenv("MALTWIN_TRAIN_RATIO", "0.70"))
VAL_RATIO   = float(os.getenv("MALTWIN_VAL_RATIO",   "0.15"))
TEST_RATIO  = float(os.getenv("MALTWIN_TEST_RATIO",  "0.15"))
assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, \
    "MALTWIN_TRAIN_RATIO + MALTWIN_VAL_RATIO + MALTWIN_TEST_RATIO must equal 1.0"

# ── Oversampler ───────────────────────────────────────────────────────────────
OVERSAMPLE_STRATEGY = os.getenv("MALTWIN_OVERSAMPLE_STRATEGY", "oversample_minority")
# Geometric augmentation (rotation / flips) is OFF by default: it reorders the bytes of
# a Malimg-layout image and lowered test accuracy from 98.7% to 94.2% in the
# Evaluation 3 ablation (results/eval3/eval_metrics*.json). Enable with --augment.
AUGMENT_TRAIN = os.getenv("MALTWIN_AUGMENT", "false").lower() in ("1", "true", "yes")
assert OVERSAMPLE_STRATEGY in {"oversample_minority", "sqrt_inverse", "uniform"}, \
    f"MALTWIN_OVERSAMPLE_STRATEGY must be one of: oversample_minority, sqrt_inverse, uniform"

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = int(os.getenv("MALTWIN_RANDOM_SEED", "42"))

# ── Device ─────────────────────────────────────────────────────────────────────
_device_env = os.getenv("MALTWIN_DEVICE", "auto")
if _device_env == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(_device_env)

# ── Upload limits ──────────────────────────────────────────────────────────────
MAX_UPLOAD_BYTES    = 50 * 1024 * 1024   # 50 MB
ACCEPTED_EXTENSIONS = {".exe", ".dll", ".elf", ""}

# ── Confidence thresholds for UI color coding ──────────────────────────────────
CONFIDENCE_GREEN = _thr('MALTWIN_CONFIDENCE_GREEN', 'confidence_green', 0.80)
CONFIDENCE_AMBER = _thr('MALTWIN_CONFIDENCE_AMBER', 'confidence_amber', 0.50)

# ── Dashboard ──────────────────────────────────────────────────────────────────
STREAMLIT_PORT  = 8501
DASHBOARD_TITLE = "MalTwin — IIoT Malware Detection"

# ── Malimg dataset metadata ────────────────────────────────────────────────────
MALIMG_EXPECTED_FAMILIES = 25
# Name of the optional clean-software class added with scripts/build_benign_class.py
BENIGN_CLASS_NAME = os.getenv("MALTWIN_BENIGN_CLASS", "Benign")
MALIMG_TOTAL_SAMPLES     = 9339

# Never crash on console output: Windows consoles and redirected output may use a
# code page that cannot print characters such as ★ → ± used in progress messages.
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
