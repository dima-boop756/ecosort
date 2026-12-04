from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CLASSES = ("glass", "paper", "cardboard", "plastic", "metal", "trash")
LABELS = dict(zip(CLASSES, ("Стекло", "Бумага", "Картон", "Пластик", "Металл", "Прочие отходы")))
COLORS = dict(zip(CLASSES, ("#638767", "#b7c779", "#bc9366", "#78a4a0", "#7c919d", "#8c7a6b")))
EXPECTED = dict(zip(CLASSES, (501, 594, 403, 482, 410, 137)))
SEED = 42
SOURCE = "https://github.com/garythung/trashnet"
DOWNLOAD = "https://huggingface.co/datasets/garythung/trashnet/resolve/94cd17e/dataset-resized.zip?download=true"
OFFICIAL_SHA256 = "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"
FORMAT_VERSION = "1"
