"""Central configuration for the IDS experiments (5 models x 3 datasets)."""
import os

SEED = int(os.environ.get("IDS_SEED", 42))  # override with env var IDS_SEED for multi-seed runs

# ---------------------------------------------------------------- paths
# On Kaggle the attached datasets live under /kaggle/input; locally use ./data
ON_KAGGLE = os.path.exists("/kaggle/input")
INPUT_ROOT = "/kaggle/input" if ON_KAGGLE else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR = "/kaggle/working/results" if ON_KAGGLE else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Dataset key -> folder-name hints used to locate it under INPUT_ROOT
DATASETS = {
    "cicids2017": {"slug_hints": ["cicids2017", "cic-ids2017"], "display": "CIC-IDS2017"},
    "ciciot2023": {"slug_hints": ["ciciot2023", "cic-iot2023"], "display": "CICIoT2023"},
    "ids2025":    {"slug_hints": ["ids-dataset-2025", "ids_dataset_2025", "ids2025"], "display": "IDS-2025"},
    # Edge-IIoTset (Kaggle: mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot).
    # Only the curated 157,800-row ML file is used, not the 2.2M-row DNN file or raw traffic folders.
    "edgeiiot":   {"slug_hints": ["edgeiiotset", "edge-iiotset", "edgeiiot",
                                  "edgeiiotset-cyber-security-dataset-of-iot-iiot"],
                   "display": "Edge-IIoTset", "file_pattern": "ML-EdgeIIoT-dataset.csv"},
}

# Datasets run by default. CICIoT2023 is read file-by-file with per-class sampling, so it fits in
# ~8 GB RAM. Edge-IIoTset ("edgeiiot") stays available as a lighter IoT alternative.
ACTIVE_DATASETS = ["cicids2017", "ciciot2023", "ids2025"]

# Optional manual overrides if auto-detection picks the wrong column / class
LABEL_COLUMN_OVERRIDE = {"cicids2017": None, "ciciot2023": None, "ids2025": None, "edgeiiot": None}
BENIGN_VALUE_OVERRIDE = {"cicids2017": None, "ciciot2023": None, "ids2025": None, "edgeiiot": None}

# ---------------------------------------------------------------- sampling
# Laptop (CPU, ~8 GB RAM) gets a smaller budget than a Kaggle GPU session.
MAX_ROWS = 600_000 if ON_KAGGLE else 200_000        # total rows kept per dataset after sampling
MAX_PER_CLASS = 100_000 if ON_KAGGLE else 30_000    # cap each class (downsamples huge benign / DDoS classes)
MIN_PER_CLASS = 50          # classes rarer than this are dropped for multi-class (reported)
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# ---------------------------------------------------------------- training
TASKS = ["binary", "multiclass"]
MODELS = ["RF", "DNN", "RNN", "LSTM", "LightGRU"]
EPOCHS = 50
BATCH_SIZE = 1024 if ON_KAGGLE else 512
LEARNING_RATE = 1e-3
PATIENCE = 5
TIMESTEPS = 10              # feature vector reshaped to (TIMESTEPS, ceil(F / TIMESTEPS)) for recurrent models
USE_CLASS_WEIGHT = True
RF_ESTIMATORS = 100
