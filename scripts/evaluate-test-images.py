#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from background import BackgroundRemover, RemoveError


def main() -> None:
    remover = BackgroundRemover("models/u2net.onnx")
    output_dir = Path("/tmp/wine_bottle_bg_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, path in enumerate(sorted(Path("images/test_images").glob("*")), start=1):
        try:
            output = remover.remove_background(path.read_bytes())
            (output_dir / f"{index:02d}.png").write_bytes(output)
            status = "200"
        except RemoveError:
            status = "400"
        print(f"{index:02d} {status} {path.name}")


if __name__ == "__main__":
    main()
