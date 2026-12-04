"""Publish tables, charts and photograph evidence from recorded predictions."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import CLASSES, COLORS, DATA, LABELS, RESULTS
from .prepare import write_json

SOURCE_IMAGES = DATA / "dataset-resized"
COVER_IDS = {"glass": 85, "paper": 60, "cardboard": 133, "plastic": 66, "metal": 118, "trash": 136}
HERO_IDS = {"glass": 66, "metal": 254, "cardboard": 316, "plastic": 200}
PAIRS = ({"paper", "cardboard"}, {"glass", "plastic"})
CAUSES = {
    "glass": "Блики и прозрачные границы объекта могут сливаться со светлым фоном.",
    "paper": "Сгибы и тени на листе могут сильнее влиять на LBP и HOG, чем фактура бумаги.",
    "cardboard": "На плоском участке может быть плохо видна слоистая кромка картона.",
    "plastic": "Цвет этикетки и очертания упаковки могут быть сходны у разных материалов.",
    "metal": "Гладкая поверхность и локальные блики дают признаки, похожие на другие упаковки.",
    "trash": "Класс разнороден и представлен меньшим числом снимков. Упаковки могут быть похожи на отдельный материал.",
}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#183129", "axes.labelcolor": "#183129",
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#f7f8ef", "axes.facecolor": "#f7f8ef"})


def open_source(relative):
    with Image.open(SOURCE_IMAGES / relative) as file:
        return ImageOps.exif_transpose(file).convert("RGB")


def save_media(results, relative, image, maximum=720):
    dest = results / "media" / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    image = image.copy()
    image.thumbnail((maximum, maximum), Image.Resampling.LANCZOS)
    image.save(dest, format="WEBP", quality=89, method=6)
    return "/media/" + relative


def catalog(results):
    frame = pd.read_csv(results / "split_manifest.csv")
    train = frame[frame.split.eq("train") & frame.status.eq("retained")]
    samples = []
    for label in CLASSES:
        path = f"{label}/{label}{COVER_IDS[label]}.jpg"
        save_media(results, f"covers/{label}.webp", open_source(path))
        if label in HERO_IDS:
            hero_path = f"{label}/{label}{HERO_IDS[label]}.jpg"
            save_media(results, f"covers/hero-{label}.webp", open_source(hero_path))
        own = train[train.label.eq(label)].reset_index(drop=True)
        for index, row in enumerate(own.iloc[[len(own) // 5, len(own) // 2, len(own) * 4 // 5]].itertuples()):
            image = save_media(results, f"dataset/{Path(row.path).stem}.webp", open_source(row.path), 512)
            samples.append({"class_id": label, "path": row.path, "image": image, "split": "train", "demo": index == 0})
    write_json(results / "dataset_gallery.json", samples)
    summary = pd.read_json(results / "dataset_summary.json", typ="series")
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    values = summary["classes"]
    counts = [row["original"] for row in values]
    bars = ax.barh([LABELS[c] for c in CLASSES], counts, color=list(COLORS.values()), height=0.54)
    ax.bar_label(bars, padding=7)
    ax.set_xlim(0, max(counts) * 1.15)
    ax.invert_yaxis()
    ax.set_title("Распределение фотографий TrashNet")
    ax.set_xlabel("Исходных фотографий")
    fig.savefig(results / "class_distribution.png", dpi=170)
    plt.close(fig)


def possible_cause(true, predicted):
    if {true, predicted} == PAIRS[0]:
        return "Плоская поверхность и складки сближают признаки бумаги и картона. Толщина материала плохо видна на снимке."
    if {true, predicted} == PAIRS[1]:
        return "У стекла и прозрачного пластика сходные контуры и световые блики. По одному ракурсу толщина стенок плохо различима."
    return CAUSES[true]


def gallery_errors(results, all_predictions, active):
    candidates = [row for row in all_predictions if row["model"] == active and row["actual"] != row["predicted"]]
    candidates.sort(key=lambda row: (-row["score"], row["path"]))
    focused = []
    for pair in PAIRS:
        directions = sorted(pair)
        for actual, predicted in (directions, directions[::-1]):
            focused.extend([row for row in candidates if row["actual"] == actual and row["predicted"] == predicted][:2])
    chosen = focused + [row for row in candidates if row not in focused]
    chosen = chosen[:16]
    if len(chosen) < 10:
        validation = pd.read_csv(results / "validation_predictions.csv")
        fallback = validation[validation.actual.ne(validation.predicted)].sort_values("score", ascending=False)
        chosen.extend(fallback.head(10 - len(chosen)).to_dict("records"))
    outputs = []
    for row in chosen:
        relative = f"errors/{Path(row['path']).stem}.webp"
        image = save_media(results, relative, open_source(row["path"]), 512)
        outputs.append({**row, "image": image, "reason": possible_cause(row["actual"], row["predicted"])})
    return outputs


def export_charts(results, metrics, errors):
    models = metrics["models"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharey=True)
    for ax, (split, name) in zip(axes, (("validation", "Проверочная выборка"), ("test", "Тестовая выборка"))):
        x = np.arange(len(models))
        for offset, key, label, color in ((-0.17, "accuracy", "Accuracy", "#354f3b"),
                                           (0.17, "macro_f1", "Macro-F1", "#aabc72")):
            bars = ax.bar(x + offset, [row[split][key] for row in models], width=0.31, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
        ax.set_ylim(0, 1)
        ax.set_xticks(x, [row["name"] for row in models], fontsize=9)
        ax.set_title(name)
    axes[0].legend(loc="upper left", frameon=False)
    fig.savefig(results / "model_comparison.png", dpi=170)
    plt.close(fig)

    active = next(row for row in models if row["id"] == metrics["selected"])
    matrix = active["matrix"]
    fig, ax = plt.subplots(figsize=(9.4, 6.9), layout="constrained")
    mesh = ax.imshow(matrix, cmap="Greens")
    names = [LABELS[key] for key in CLASSES]
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Прогноз", ylabel="Истинный класс", title=f"Матрица ошибок · {active['name']} · test")
    max_value = max(map(max, matrix))
    for i, values in enumerate(matrix):
        for j, count in enumerate(values):
            ax.text(j, i, count, ha="center", va="center", color="white" if count > .55 * max_value else "#183129")
    fig.colorbar(mesh, ax=ax, fraction=0.04)
    fig.savefig(results / "confusion_matrix.png", dpi=170)
    plt.close(fig)

    cols = 4
    rows = math.ceil(len(errors) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.8 * rows), squeeze=False, layout="constrained")
    fig.suptitle("Ошибочные прогнозы · истинный → предсказанный класс", weight="bold")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, item in zip(axes.ravel(), errors):
        media = results / "media" / item["image"].removeprefix("/media/")
        with Image.open(media) as image:
            ax.imshow(np.asarray(image))
        ax.set_title(f"{LABELS[item['actual']]} → {LABELS[item['predicted']]}\n{item['split']} · оценка {item['score']:.2f}", fontsize=8)
    fig.savefig(results / "error_gallery.png", dpi=145)
    plt.close(fig)


def publish_evaluation(results, predictions, metrics):
    pd.DataFrame(predictions).to_csv(results / "predictions.csv", index=False)
    scores = [{"model": row["id"], "split": split, **values}
              for row in metrics["models"] for split, values in (("validation", row["validation"]), ("test", row["test"]))]
    pd.DataFrame(scores).to_csv(results / "metrics.csv", index=False)
    per_class = [{"model": row["id"], **class_row} for row in metrics["models"] for class_row in row["classes"]]
    pd.DataFrame(per_class).to_csv(results / "per_class_metrics.csv", index=False)
    cells = [{"model": row["id"], "actual": actual, "predicted": predicted, "count": row["matrix"][i][j]}
             for row in metrics["models"] for i, actual in enumerate(CLASSES) for j, predicted in enumerate(CLASSES)]
    pd.DataFrame(cells).to_csv(results / "confusion_matrix.csv", index=False)
    pd.DataFrame(metrics["threshold_curve"]).to_csv(results / "threshold_curve.csv", index=False)
    errors = gallery_errors(results, predictions, metrics["selected"])
    pd.DataFrame(errors).to_csv(results / "error_analysis.csv", index=False)
    write_json(results / "errors.json", errors)
    export_charts(results, metrics, errors)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export licensed illustrative samples and the dataset chart")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    catalog(args.results)
