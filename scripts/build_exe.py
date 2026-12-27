"""Build standalone Windows executable via PyInstaller."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone 环带斗牌记牌器 executable")
    parser.add_argument("--onedir", action="store_true", help="Build folder bundle instead of single .exe")
    parser.add_argument("--name", default="环带斗牌记牌器", help="Output executable name")
    args = parser.parse_args()

    # Clean stale build artifacts.
    for d in (ROOT / "build", ROOT / "dist"):
        if d.exists():
            shutil.rmtree(d)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--noconsole",
        "--onedir" if args.onedir else "--onefile",
        "--name",
        args.name,
        "--paths",
        str(ROOT / "src"),
        "--add-data",
        f"{ROOT / 'assets'};assets",
        "--add-data",
        f"{ROOT / 'config'};config",
        "--add-data",
        f"{ROOT / 'models'};models",
        "--collect-binaries",
        "onnxruntime",
        "--hidden-import",
        "onnxruntime",
        "--hidden-import",
        "cv2",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "IPython",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "unittest",
        str(ROOT / "src" / "endfield_doudizhu" / "main.py"),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
