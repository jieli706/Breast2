"""Shared output helpers used by the analysis and figure scripts.

Local output is always written first. Optional S3 mirroring is enabled only
when CRDRP_S3_URI is explicitly set; no remote destination is hard-coded.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _formats(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(str(value).lower().lstrip(".") for value in values)


def s3_upload(local_path, s3_subpath: str | None = None):
    """Mirror a local file when CRDRP_S3_URI is configured.

    Returns the target URI on success and ``None`` when mirroring is disabled
    or unsuccessful. A failed optional mirror never removes the local output.
    """

    path = Path(local_path)
    base = os.environ.get("CRDRP_S3_URI", "").strip().rstrip("/")
    if not base:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    relative = (s3_subpath or path.name).replace("\\", "/").lstrip("/")
    target = f"{base}/{relative}"
    try:
        completed = subprocess.run(
            ["aws", "s3", "cp", str(path), target, "--only-show-errors"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    if completed.returncode != 0:
        print(f"[s3] upload failed for {path}: {completed.stderr.strip()}")
        return None
    print(f"[s3] {path} -> {target}")
    return target


def save_fig(
    fig,
    name: str,
    subdir: str = "figures",
    formats=("pdf", "png"),
    close: bool = False,
    dpi: int = 300,
    **savefig_kwargs,
):
    """Save a matplotlib figure under ``out/<subdir>`` in each format."""

    out_dir = PROJECT_ROOT / "out" / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in _formats(formats):
        path = out_dir / f"{name}.{extension}"
        kwargs = dict(savefig_kwargs)
        kwargs.setdefault("bbox_inches", "tight")
        if extension.lower() in {"png", "jpg", "jpeg", "tif", "tiff"}:
            kwargs.setdefault("dpi", dpi)
        fig.savefig(path, **kwargs)
        paths.append(path)
    if close:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return paths


def save_table(
    frame,
    name: str,
    subdir: str = "tables",
    formats=("csv",),
    index: bool = False,
    **kwargs,
):
    """Save a pandas-compatible table under ``out/<subdir>``."""

    out_dir = PROJECT_ROOT / "out" / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in _formats(formats):
        path = out_dir / f"{name}.{extension}"
        if extension == "csv":
            frame.to_csv(path, index=index, **kwargs)
        elif extension in {"tsv", "txt"}:
            frame.to_csv(path, sep="\t", index=index, **kwargs)
        elif extension == "parquet":
            frame.to_parquet(path, index=index, **kwargs)
        elif extension in {"xlsx", "xls"}:
            frame.to_excel(path, index=index, **kwargs)
        else:
            raise ValueError(f"Unsupported table format: {extension}")
        paths.append(path)
    return paths

