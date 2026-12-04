"""Build or verify a portable release without the original dataset or local state."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from socket import socket
import subprocess
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZipFile

from ml.config import ROOT

OUTPUT = ROOT / "ЭкоСорт_Проект.zip"
ROOT_FILES = ("README.md", "DEFENSE.md", "CHECKLIST.md", "requirements.txt", "start.bat", "train.bat",
              "Dockerfile", ".dockerignore", ".gitignore")
COMPONENTS = ("ml", "backend", "tests", "notebooks", "results", "screenshots", "frontend/src", "frontend/licenses",
              "frontend/public", "frontend/dist")
FRONTEND_FILES = ("package.json", "package-lock.json", "index.html", "tsconfig.json", "vite.config.ts")
RESEARCH_FILES = ("dataset_summary.json", "split_manifest.csv", "selection.json", "metrics.json", "metrics.csv",
                  "experiments.csv", "predictions.csv", "confusion_matrix.csv", "error_analysis.csv",
                  "robustness_results.csv", "class_distribution.png", "model_comparison.png",
                  "confusion_matrix.png", "error_gallery.png")


def gather():
    paths = {*(ROOT / name for name in ROOT_FILES), *(ROOT / "frontend" / name for name in FRONTEND_FILES),
             ROOT / "models/ecosort.joblib", ROOT / "data/TRASHNET-LICENSE.txt", ROOT / "data/README.md"}
    for name in COMPONENTS:
        for path in (ROOT / name).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                paths.add(path)
    for name in RESEARCH_FILES:
        if not (ROOT / "results" / name).is_file():
            raise FileNotFoundError(name)
    for viewport in ("1440x900", "1920x1080", "390x844"):
        views = [path for path in paths if path.parent.name == "screenshots" and path.name.endswith(viewport + ".png")
                 and path.name[:2] in {f"{i:02}" for i in range(1, 9)}]
        if len(views) != 8:
            raise ValueError(f"Expected eight screenshots for {viewport}, found {len(views)}")
    return {f"EcoSort/{path.relative_to(ROOT).as_posix()}": path for path in sorted(paths)}


def package(output, paths):
    scratch = output.with_suffix(".tmp")
    with ZipFile(scratch, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in paths.items():
            archive.write(path, arcname=name)
    scratch.replace(output)


def verify(output, paths):
    with ZipFile(output) as archive:
        if len(archive.namelist()) != len(paths) or set(archive.namelist()) != paths.keys():
            raise ValueError("Archive members differ from the approved release files")
        if damaged := archive.testzip():
            raise ValueError(f"Unusable archive member: {damaged}")
        for name, path in paths.items():
            if sha256(archive.read(name)).digest() != sha256(path.read_bytes()).digest():
                raise ValueError(f"Archive member differs from release file: {name}")
        notebook_file, = [name for name in paths if name.endswith(".ipynb")]
        notebook = json.loads(archive.read(notebook_file))
        if notebook["nbformat"] != 4:
            raise ValueError("Notebook nbformat mismatch")
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"notebook cell {i}", "exec")
        if not {"EcoSort/ml/train.py", "EcoSort/frontend/dist/index.html", "EcoSort/start.bat"} <= paths.keys():
            raise ValueError("Incomplete startup and research files")
    print(f"{output.name}: {len(paths)} checked entries, {output.stat().st_size:,} bytes")


def smoke_windows(output):
    from .api import http, upload

    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with TemporaryDirectory(prefix="ecosort-release-") as temporary:
        folder = Path(temporary)
        with ZipFile(output) as archive:
            archive.extractall(folder)
        project = folder / "EcoSort"
        env = {**os.environ, "ECOSORT_PORT": str(port)}
        for key in ("ECOSORT_STORAGE", "ECOSORT_MODEL", "ECOSORT_RESULTS"):
            env.pop(key, None)
        with (folder / "startup.log").open("w+", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen([os.environ["ComSpec"], "/d", "/c", "start.bat"],
                                       cwd=project, env=env, stdout=log, stderr=log)
            base = f"http://127.0.0.1:{port}"
            try:
                for _ in range(240):
                    if process.poll() is not None:
                        break
                    try:
                        if http(base, "/api/health")[1]["model_ready"]:
                            break
                    except OSError:
                        pass
                    time.sleep(0.35)
                else:
                    raise RuntimeError("Extracted release did not start")
                if process.poll() is not None:
                    raise RuntimeError("Extracted release startup exited early")
                code, page, _ = http(base, "/")
                assert code == 200 and b'type="module"' in page
                photo = min((project / "results/media/dataset").glob("glass*.webp"))
                code, result, headers = upload(base, photo.read_bytes(), photo.name)
                assert code == 201 and result["model_version"] and headers.get_content_type() == "application/json"
                assert (project / "data/runtime/history.sqlite3").is_file()
                assert not (project / "data/dataset-resized").exists()
                print(f"Fresh extraction: start.bat served the UI and classified photo {photo.name}")
            except Exception:
                log.seek(0)
                print(log.read()[-7000:])
                raise
            finally:
                if process.poll() is None:
                    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, check=False, timeout=10)
                    process.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run start.bat from a clean extracted Windows ZIP")
    args = parser.parse_args()
    release = gather()
    if not args.verify:
        package(args.output, release)
    verify(args.output, release)
    if args.smoke:
        if os.name != "nt":
            parser.error("--smoke requires Windows")
        smoke_windows(args.output)

