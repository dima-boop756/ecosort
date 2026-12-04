"""Evaluate frozen model on explicitly manipulated copies of real holdout photos."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.color import rgb2lab

from .config import CLASSES, MODELS, RESULTS
from .features import extract, ranked
from .prepare import write_json
from .report import open_source, save_media

BACKGROUNDS = ("#506953", "#bc946d")


def mask_background(image):
    # Replace only similar-colored pixels connected to the border.
    lab = rgb2lab(np.asarray(image) / 255.0)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    estimate = np.median(border, axis=0)
    similar = np.linalg.norm(lab - estimate, axis=-1) < 19
    seed = np.zeros(similar.shape, dtype=bool)
    seed[[0, -1], :] = similar[[0, -1], :]
    seed[:, [0, -1]] = similar[:, [0, -1]]
    mask = ndimage.binary_propagation(seed, mask=similar)
    height, width = mask.shape
    axis_y, axis_x = np.ogrid[-1:1:complex(height), -1:1:complex(width)]
    mask[(axis_y / 0.24)**2 + (axis_x / 0.27)**2 < 1] = False
    return mask


def new_background(image, mask, color):
    alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=1)
    solid = Image.new("RGB", image.size, color)
    return Image.composite(solid, image, Image.fromarray(np.round(alpha * 255).astype(np.uint8)))


def montage(first, second):
    output = Image.new("RGB", (900, 420), "#d9d9cd")
    for index, image in enumerate((first, second)):
        tile = ImageOps.contain(image, (420, 384), Image.Resampling.LANCZOS)
        output.paste(tile, (225 + 450 * index - tile.width // 2, (420 - tile.height) // 2))
    return output


def study(results, models):
    bundle = joblib.load(models / "ecosort.joblib")
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    if metrics["model_version"] != bundle["version"]:
        raise RuntimeError("Study requires the released model")
    frame = pd.read_csv(results / "split_manifest.csv")
    test = frame[frame.split.eq("test")]
    used = {}
    rows = []

    def predict(image):
        order, values = ranked(bundle["classifier"], extract(image)[None, :])
        return str(order[0][0]), float(values[0][0])

    for label in CLASSES:
        used[label] = []
        for row in test[test.label.eq(label)].sort_values("path").itertuples():
            image = open_source(row.path)
            mask = mask_background(image)
            # Samples are selected by affected area only, before their predictions.
            area = float(mask.mean())
            if not 0.38 <= area <= 0.68:
                continue
            index = len(used[label])
            if any(record["group"] == row.group for record in used[label]):
                continue
            transformed = new_background(image, mask, BACKGROUNDS[index])
            original_path = save_media(results, f"robustness/{label}-{index}-source.webp", image, 900)
            after_path = save_media(results, f"robustness/{label}-{index}-background.webp", transformed, 900)
            before, old_score = predict(image)
            after, new_score = predict(transformed)
            rows.append({"kind": "background", "classes": [label], "paths": [row.path], "sources": [original_path],
                         "before": [before], "before_scores": [old_score], "image": after_path,
                         "prediction": after, "score": new_score, "hit": after == label, "mask_area": area})
            used[label].append({"image": image, "path": row.path, "media": original_path, "group": row.group,
                                "predicted": before, "score": old_score})
            if len(used[label]) == 2:
                break
        if len(used[label]) != 2:
            raise RuntimeError(f"Not enough background samples for {label}")

    pairs = (("paper", "cardboard"), ("glass", "plastic"), ("metal", "trash"),
             ("glass", "metal"), ("cardboard", "plastic"), ("trash", "paper"))
    for n, (left, right) in enumerate(pairs):
        first, second = used[left][n // 3], used[right][n // 3]
        composite = montage(first["image"], second["image"])
        path = save_media(results, f"robustness/pair-{n}.webp", composite, 900)
        predicted, value = predict(composite)
        rows.append({"kind": "multiple", "classes": [left, right], "paths": [first["path"], second["path"]],
                     "sources": [first["media"], second["media"]], "before": [first["predicted"], second["predicted"]],
                     "before_scores": [first["score"], second["score"]], "image": path, "prediction": predicted,
                     "score": value, "hit": predicted in (left, right), "mask_area": None})
    backgrounds = [row for row in rows if row["kind"] == "background"]
    multi = [row for row in rows if row["kind"] == "multiple"]
    summary = {"background_count": len(backgrounds),
               "background_original_correct": sum(row["before"][0] == row["classes"][0] for row in backgrounds),
               "background_changed_correct": sum(row["hit"] for row in backgrounds),
               "background_changed_predictions": sum(row["prediction"] != row["before"][0] for row in backgrounds),
               "multiple_count": len(multi), "multiple_hits": sum(row["hit"] for row in multi)}
    write_json(results / "robustness.json", {"summary": summary, "examples": rows})
    pd.DataFrame([{k: "|".join(map(str, value)) if isinstance(value, list) else value for k, value in row.items()}
                  for row in rows]).to_csv(results / "robustness_results.csv", index=False)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()
    study(args.results, args.models)
