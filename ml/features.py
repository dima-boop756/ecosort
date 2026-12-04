"""Deterministic image features shared by training, robustness and inference."""
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.util import img_as_ubyte

IMAGE_SIZE = 84
FEATURES = {
    "color": {"label": "Цвет", "dimensions": 161},
    "texture": {"label": "LBP", "dimensions": 140},
    "shape": {"label": "HOG", "dimensions": 800},
}
FEATURE_CONFIG = {"size": [IMAGE_SIZE, IMAGE_SIZE], "hsv_bins": [18, 10, 10], "lbp_points": [8, 16],
                  "lbp_radii": [1, 2], "hog_cell": [14, 14], "hog_block": [2, 2], "hog_orientations": 8}


def image_regions(array: np.ndarray):
    mid = IMAGE_SIZE // 2
    return (array, array[:mid, :mid], array[:mid, mid:], array[mid:, :mid], array[mid:, mid:])


def histogram(channel: np.ndarray, bins: int, upper: float) -> np.ndarray:
    indexes = np.minimum(np.floor(channel.ravel() * bins / upper).astype(np.intp), bins - 1)
    values = np.bincount(indexes, minlength=bins).astype(np.float32)
    return values / channel.size


def extract(image: Image.Image) -> np.ndarray:
    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.asarray(rgb_image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    hsv = rgb2hsv(rgb)
    color = [histogram(hsv[:, :, k], b, 1.0) for k, b in enumerate(FEATURE_CONFIG["hsv_bins"])]
    for region in image_regions(hsv):
        color.extend(histogram(region[:, :, k], 6, 1.0) for k in range(3))
    for region in (rgb, hsv):
        flat = region.reshape(-1, 3)
        color.extend([flat.mean(axis=0), flat.std(axis=0), *np.quantile(flat, [0.1, 0.5, 0.9], axis=0)])
    center = hsv[IMAGE_SIZE // 4: -IMAGE_SIZE // 4, IMAGE_SIZE // 4: -IMAGE_SIZE // 4]
    color.append(center.mean(axis=(0, 1)) - hsv.mean(axis=(0, 1)))
    gray = rgb2gray(rgb)
    byte_gray = img_as_ubyte(gray)
    texture = []
    for points, radius in zip(FEATURE_CONFIG["lbp_points"], FEATURE_CONFIG["lbp_radii"]):
        pattern = local_binary_pattern(byte_gray, points, radius, method="uniform")
        texture.extend(histogram(region, points + 2, points + 2) for region in image_regions(pattern))
    shape = hog(gray, orientations=8, pixels_per_cell=(14, 14), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True)
    return np.concatenate((*color, *texture, shape)).astype(np.float32)


def extract_path(path) -> np.ndarray:
    with Image.open(path) as image:
        return extract(image)


def slices() -> dict:
    ranges = {}
    offset = 0
    for key, feature in FEATURES.items():
        end = offset + feature["dimensions"]
        ranges[key] = slice(offset, end)
        offset = end
    return ranges


def model_scores(pipeline, features: np.ndarray):
    """Return ranking scores whose argmax also determines the displayed prediction."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "decision_function"):
        margins = pipeline.decision_function(features)
        values = np.exp(margins - margins.max(axis=1, keepdims=True))
        return estimator.classes_, values / values.sum(axis=1, keepdims=True)
    return estimator.classes_, pipeline.predict_proba(features)


def ranked(pipeline, features: np.ndarray):
    classes, scores = model_scores(pipeline, features)
    order = np.argsort(-scores, axis=1, kind="stable")
    return classes[order], np.take_along_axis(scores, order, axis=1)
