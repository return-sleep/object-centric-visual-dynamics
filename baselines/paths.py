"""Dataset locations shared by baseline evaluation. No torch dependency."""

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = REPO_ROOT / "Datasets" / "CoDy"
BACKGROUND_DIR = SPLIT_DIR / "backgrounds"
DATASET_DIR = REPO_ROOT / "Datasets" / "dataset_dir.json"


def split_path(dataset):
    return SPLIT_DIR / ("%s_4_samemass_test.txt" % dataset)


def split_ids(dataset):
    path = split_path(dataset)
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def resolve_predicted_steps(requested, configured):
    """Choose 25 or 50 future frames. The command-line value wins."""
    value = configured if requested is None else requested
    if value not in (25, 50):
        raise ValueError("predicted steps must be 25 or 50, got %s" % value)
    return int(value)


def metric_windows(n_frames):
    """Windows reported for a 25-frame run or a 50-frame run."""
    if n_frames == 25:
        return [("0-25", slice(0, 25))]
    if n_frames == 50:
        return [("0-25", slice(0, 25)), ("25-50", slice(25, 50))]
    raise ValueError("predicted length must be 25 or 50, got %s" % n_frames)


def background_names(dataset):
    if dataset in ("balls", "ballsCF"):
        return ["plane_%d_balls.png" % i for i in range(4)]
    if dataset in ("blocktower", "blocktowerCF"):
        return ["plane_%d.png" % i for i in range(4)]
    raise ValueError("unknown dataset %s" % dataset)


def resolve_data_root(dataset, override=""):
    """Use --data-root when given, otherwise Datasets/dataset_dir.json."""
    if override:
        return str(Path(override))
    if not DATASET_DIR.is_file():
        raise SystemExit(
            "pass --data-root, or register the dataset with "
            "tools/prepare_dataset.py")
    payload = json.loads(DATASET_DIR.read_text())
    for key in ("CoDy", "Cophy"):
        section = payload.get(key) or {}
        location = section.get(dataset) or ""
        if location:
            return str(location)
    raise SystemExit("no data root for %s in %s" % (dataset, DATASET_DIR))
