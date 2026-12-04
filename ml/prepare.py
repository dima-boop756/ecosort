"""Audit original JPEGs and create a reproducible, group-aware split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASSES, DATA, RESULTS, SEED, SOURCE

PHASH_DISTANCE = 5
SPLITS = ("train", "validation", "test")
RATIOS = np.asarray([0.7, 0.15, 0.15])


def write_json(file: Path, data) -> None:
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def phash(image: Image.Image) -> int:
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), byteorder="big")


def audit(folder: Path):
    records = []
    for label in CLASSES:
        for image_path in sorted((folder / label).glob("*.jpg")):
            row = {"path": image_path.relative_to(folder).as_posix(), "label": label, "sha256": "", "phash": "",
                   "group": "", "split": "", "status": "retained", "width": None, "height": None}
            try:
                row["sha256"] = sha256(image_path.read_bytes()).hexdigest()
                with Image.open(image_path, formats=["JPEG"]) as image:
                    image.verify()
                with Image.open(image_path, formats=["JPEG"]) as image:
                    upright = ImageOps.exif_transpose(image)
                    upright.load()
                    row["width"], row["height"] = upright.size
                    row["phash"] = f"{phash(upright):016x}"
            except (OSError, SyntaxError, ValueError):
                row["status"] = "corrupt"
            records.append(row)
    if any(not any(x["label"] == label and x["status"] == "retained" for x in records) for label in CLASSES):
        raise ValueError("At least one class has no valid images. Run python -m ml.download.")
    return records


def make_groups(records):
    valid = [row for row in records if row["status"] == "retained"]
    parents = list(range(len(valid)))
    exact = defaultdict(list)

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(a, b):
        first, second = sorted((root(a), root(b)))
        parents[second] = first

    for i, row in enumerate(valid):
        exact[row["sha256"]].append(i)
    for identical in exact.values():
        labels = {valid[i]["label"] for i in identical}
        if len(labels) > 1:
            for i in identical:
                valid[i]["status"] = "conflicting_duplicate"
        else:
            for i in identical[1:]:
                valid[i]["status"] = "exact_duplicate"
        for i in identical[1:]:
            join(identical[0], i)

    hashes = [int(row["phash"], 16) for row in valid]
    near_pairs = 0
    cross_label_pairs = 0
    for i, j in combinations(range(len(valid)), 2):
        if valid[i]["sha256"] != valid[j]["sha256"] and (hashes[i] ^ hashes[j]).bit_count() <= PHASH_DISTANCE:
            near_pairs += 1
            cross_label_pairs += int(valid[i]["label"] != valid[j]["label"])
            join(i, j)
    for i, row in enumerate(valid):
        row["group"] = f"g{root(i) + 1:04d}"

    return {
        "exact_sets": sum(len(items) > 1 for items in exact.values()),
        "exact_removed": sum(row["status"] == "exact_duplicate" for row in valid),
        "conflicting_removed": sum(row["status"] == "conflicting_duplicate" for row in valid),
        "near_pairs": near_pairs,
        "cross_label_pairs": cross_label_pairs,
        "phash_distance": PHASH_DISTANCE,
    }


def split_groups(records):
    keep = [row for row in records if row["status"] == "retained"]
    y = np.asarray([CLASSES.index(row["label"]) for row in keep])
    groups = np.asarray([row["group"] for row in keep])
    cv = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [held for _, held in cv.split(np.zeros(len(y)), y, groups)]
    fold_counts = np.asarray([np.bincount(y[held], minlength=len(CLASSES)) for held in folds])
    totals = fold_counts.sum(axis=0)

    def error(pair):
        val, test = pair
        actual = np.stack((totals - fold_counts[val] - fold_counts[test], fold_counts[val], fold_counts[test]))
        return float(np.square(actual / totals - RATIOS[:, None]).sum())

    val, test = min(permutations(range(7), 2), key=error)
    assignments = np.full(len(y), "train", dtype=object)
    assignments[folds[val]] = "validation"
    assignments[folds[test]] = "test"
    group_to_split = {}
    for row, split in zip(keep, assignments):
        if group_to_split.setdefault(row["group"], split) != split:
            raise RuntimeError("Group overlap in split")
        row["split"] = split
    return dict(Counter(group_to_split.values()))


def prepare(folder: Path, results: Path) -> None:
    if (results / "selection.json").exists():
        raise RuntimeError("This split is frozen. Use a new --results directory for independent reproduction.")
    rows = audit(folder)
    duplicates = make_groups(rows)
    group_counts = split_groups(rows)
    results.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(results / "split_manifest.csv", index=False)
    kept = frame[frame.status == "retained"]
    group_sizes = kept.groupby("group").size()
    classes = [{
        "id": label,
        "original": int((frame.label == label).sum()),
        "retained": int((kept.label == label).sum()),
        **{split: int(((kept.label == label) & (kept.split == split)).sum()) for split in SPLITS},
    } for label in CLASSES]
    checksum = DATA / "source_sha256.txt"
    summary = {
        "source": SOURCE, "license": "MIT", "archive_sha256": checksum.read_text().strip() if checksum.exists() else None,
        "seed": SEED, "original": len(frame), "retained": len(kept),
        "corrupt": int((frame.status == "corrupt").sum()),
        "classes": classes, "duplicates": duplicates, "groups": len(group_sizes),
        "related_groups": int((group_sizes > 1).sum()),
        "max_group_size": int(group_sizes.max()), "split_group_counts": group_counts,
        "group_overlap": 0, "splits": {split: int((kept.split == split).sum()) for split in SPLITS},
        "class_ratio": max(item["retained"] for item in classes) / min(item["retained"] for item in classes),
    }
    write_json(results / "dataset_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    prepare(DATA / "dataset-resized", args.results)


if __name__ == "__main__":
    main()
