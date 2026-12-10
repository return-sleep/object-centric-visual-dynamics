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
