"""Ordered, lossless frame transport between DROID-W producer and lens workers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def manifest(directory: Path | str) -> dict[str, Any] | None:
    path = Path(directory) / "stream-manifest.json"
    if not path.is_file():
        return None
    value: dict[str, Any] = json.loads(path.read_text())
    return value


def wait_file(path: Path | str, cancel: Path | str | None = None, timeout: float = 120) -> None:
    path = Path(path)
    deadline = time.monotonic() + timeout
    while True:
        if cancel and Path(cancel).exists():
            raise RuntimeError("Streaming producer failed: " + Path(cancel).read_text()[-2000:])
        if path.is_file():
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for streamed file {path}")
        time.sleep(0.002)


def publish_png(path: Path | str, pixels: Any, params: Any = ()) -> bool:
    import cv2

    path = Path(path)
    temporary = path.with_name(path.stem + ".pending.png")
    if not cv2.imwrite(str(temporary), pixels, list(params)):
        return False
    os.replace(temporary, path)
    return True


def publish_array(path: Path | str, pixels: Any) -> bool:
    import numpy as np

    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Raw frame transport requires uint8 HWC BGR pixels")
    path = Path(path)
    temporary = path.with_suffix(".pending.npy")
    with temporary.open("wb") as output:
        np.save(output, pixels, allow_pickle=False)
    os.replace(temporary, path)
    return True


def read_bgr(path: Path | str) -> Any:
    import cv2
    import numpy as np

    if Path(path).suffix != ".npy":
        return cv2.imread(str(path))
    value = np.load(path, allow_pickle=False)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("Malformed raw BGR frame")
    return value


def publish_manifest(directory: Path | str, paths: list[Path], cancel: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "stream-manifest.json"
    temporary = target.with_suffix(".pending")
    temporary.write_text(json.dumps({"paths": [str(p) for p in paths], "cancel": str(cancel)}))
    os.replace(temporary, target)
