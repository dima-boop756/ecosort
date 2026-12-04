"""Obtain the authors' resized TrashNet ZIP, optionally from a local ZIP."""
import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .config import CLASSES, DATA, DOWNLOAD, EXPECTED, OFFICIAL_SHA256

MAX_ZIP_BYTES = 100_000_000


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def extract(archive: Path, destination: Path) -> None:
    entries = {}
    with ZipFile(archive) as source:
        for info in source.infolist():
            parts = PurePosixPath(info.filename).parts
            if len(parts) not in (2, 3):
                continue
            if len(parts) == 3 and parts[0] != "dataset-resized":
                continue
            label, name = parts[-2:]
            if label not in CLASSES or not re.fullmatch(rf"{label}[1-9][0-9]*\.jpg", name):
                continue
            key = (label, name)
            if key in entries or info.is_dir() or not 0 < info.file_size <= 4_000_000:
                raise ValueError(f"Unexpected ZIP member: {info.filename}")
            entries[key] = info
        counts = dict(Counter(label for label, _ in entries))
        if counts != EXPECTED:
            raise ValueError(f"Unexpected TrashNet class counts: {counts}; expected {EXPECTED}")
        for (label, name), info in entries.items():
            target = destination / label / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(info))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Already downloaded original TrashNet resized ZIP")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    cached = DATA / "dataset-resized.zip"
    archive = args.zip.resolve() if args.zip else cached
    destination = DATA / "dataset-resized"
    with TemporaryDirectory(dir=DATA, prefix=".extract-") as temporary:
        stage = Path(temporary)
        if not archive.is_file() and args.zip:
            parser.exit(1, f"Файл не найден: {archive}\n")
        if not archive.is_file():
            download = stage / "download.zip"
            try:
                request = Request(DOWNLOAD, headers={"User-Agent": "EcoSort-research/1"})
                with urlopen(request, timeout=45) as response, download.open("wb") as target:
                    while chunk := response.read(1024 * 1024):
                        target.write(chunk)
                        if target.tell() > MAX_ZIP_BYTES:
                            raise ValueError("Author archive exceeds the expected download size")
            except URLError as exc:
                parser.exit(1, f"Официальный источник TrashNet недоступен: {exc}. Передайте исходный ZIP через --zip.\n")
            if sha256(download) != OFFICIAL_SHA256:
                parser.exit(1, "SHA-256 загрузки не совпадает с официальным архивом TrashNet.\n")
            download.replace(cached)
        digest = sha256(archive)
        if not args.zip and digest != OFFICIAL_SHA256:
            parser.exit(1, "SHA-256 data/dataset-resized.zip отличается от официального. Проверьте файл или явно укажите --zip.\n")
        extracted = stage / "images"
        extract(archive, extracted)
        # The directory is fixed and each accepted member has a validated path.
        for folder in extracted.iterdir():
            output = destination / folder.name
            output.mkdir(parents=True, exist_ok=True)
            for image in folder.iterdir():
                image.replace(output / image.name)
        if archive != cached:
            shutil.copyfile(archive, cached)
        (DATA / "source_sha256.txt").write_text(digest + "\n", encoding="ascii")
    print(f"TrashNet: {sum(EXPECTED.values())} JPEG, SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
