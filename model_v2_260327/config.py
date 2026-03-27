"""
config.py — Optimized Face Verification
Single source-of-truth for all hyperparameters, paths, and constants.

Changes vs original:
  - MIN_IMAGES_PER_ID: 5 → 10  (K=8이라 sampling with replacement 방지)
  - N_EVAL_PAIRS: 10k → 50k    (TAR@FAR=0.001 estimate 정밀도 향상)
  - Normalize stats: [0.5,0.5,0.5] → ImageNet stats (pretrained backbone과 일치)
  - Added ArcFace hyperparams (ARCFACE_SCALE, ARCFACE_MARGIN)
  - Added LR warmup params (WARMUP_EPOCHS, FREEZE_EPOCHS)
  - Added best-checkpoint metric: 'auc' | 'tar_at_far' | 'val_loss'
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT            = Path(__file__).parent.parent          # project root (face-verification/)
RAW_DIR         = ROOT / "VN-celeb"
PROCESSED_DIR   = ROOT / "data" / "processed"
CHECKPOINT_DIR  = ROOT / "optimize" / "checkpoints"
PREPROCESS_CKPT = ROOT / "data" / "preprocess_checkpoint.json"

# ── Preprocessing ─────────────────────────────────────────────────────────────
IMG_SIZE          = 112
MIN_FACE_PROB     = 0.90
BLUR_THRESHOLD    = 80.0
BRIGHTNESS_MIN    = 30.0
BRIGHTNESS_MAX    = 230.0
MIN_IMAGES_PER_ID = 10          # was 5; raised to K=8 to avoid excessive replacement sampling
PREPROCESS_BATCH  = 32

# ── Dataset / Splits ──────────────────────────────────────────────────────────
SEED       = 42
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15  (implicit)

# ── Normalize stats ───────────────────────────────────────────────────────────
# Using ImageNet stats to match pretrained backbone expectations
# Original used [0.5, 0.5, 0.5] which is mismatched with torchvision pretrained
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

# ── Model ─────────────────────────────────────────────────────────────────────
BACKBONE  = "resnet50"
EMBED_DIM = 512

# ── ArcFace Loss ──────────────────────────────────────────────────────────────
# s=64, m=0.5 là giá trị chuẩn cho dataset lớn (10k+ IDs, VGGFace2, MS1M)
# Với dataset nhỏ (~500-2k IDs): hạ s xuống 32, m xuống 0.3-0.35
#   - s nhỏ hơn → gradient ổn định hơn, tránh loss spike
#   - m nhỏ hơn → margin không quá aggressive, model còn không gian học
ARCFACE_SCALE  = 32.0           # was 64.0; lowered for small dataset stability
ARCFACE_MARGIN = 0.35           # was 0.5;  lowered to reduce gradient instability

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE   = 128
NUM_WORKERS  = 4
EPOCHS       = 30              # fewer epochs needed — ArcFace converges faster than triplet

# Learning rate
LR           = 1e-3
WEIGHT_DECAY = 1e-4

# LR Warmup: linearly scale LR from LR*WARMUP_START_FACTOR → LR for WARMUP_EPOCHS
WARMUP_EPOCHS       = 5        # number of warmup epochs
WARMUP_START_FACTOR = 0.1      # initial LR = LR * WARMUP_START_FACTOR

# Backbone freeze: freeze backbone for first N epochs, only train head
# Then unfreeze entire network for fine-tuning
FREEZE_EPOCHS = 5              # 0 to disable; use same value as WARMUP_EPOCHS

# Cosine annealing after warmup
LR_T_MAX = EPOCHS - WARMUP_EPOCHS  # remaining epochs after warmup

# Triplet loss (kept for compatibility / ablation)
MARGIN = 0.5

# ── Training Monitoring ───────────────────────────────────────────────────────
# Metric used to decide the "best" checkpoint.
# Options: 'auc' | 'tar_at_far' | 'val_loss'
# AUC is threshold-independent and directly tracks verification quality
BEST_CKPT_METRIC = "auc"

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_THRESHOLD = 0.9
N_EVAL_PAIRS   = 50_000        # was 10k; 50k gives stable TAR@FAR=0.001 estimates
