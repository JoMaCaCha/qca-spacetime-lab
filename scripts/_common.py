#!/usr/bin/env python3
"""Shared stdlib utilities for independent Python verification and publication scripts."""

from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import re
import tempfile
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR: pathlib.Path = ROOT / "datos_investigacion"
E_PLANCK_GEV: float = 1.22089e19

_LATEX_SPECIAL_RE = re.compile(r"[\\{}%&#$_~^]")
_LATEX_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "%": r"\%",
    "&": r"\&",
    "#": r"\#",
    "$": r"\$",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def check(cond: bool, msg: str) -> None:
    """Runtime verification check that cannot be stripped by `python -O`."""
    if not cond:
        raise AssertionError(msg)


def max_propagating_nan(a: float, b: float) -> float:
    """Return max(a, b) while propagating NaN instead of silently dropping it."""
    if math.isnan(a) or math.isnan(b):
        return math.nan
    return a if a >= b else b


def escape_latex(text: str) -> str:
    """Escape all LaTeX special characters in a single pass."""
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_ESCAPES[m.group(0)], text)


def require_finite(val: float | str, label: str = "value") -> float:
    """Parse a float and fail fast on NaN/Inf before plotting or emitting LaTeX."""
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value for {label}: {val!r}")
    return num


def parse_int(val: float | str, label: str = "int") -> int:
    """Parse an integer consistently from CSV/JSON fields (e.g. '16' or '16.0')."""
    num = require_finite(val, label)
    rounded = round(num)
    if abs(num - rounded) > 1e-6:
        raise ValueError(f"Non-integer value for {label}: {val!r}")
    return rounded


def fmt_latex_sci(val: float, prec: int = 2, signed: bool = False) -> str:
    """Format a finite float as valid LaTeX math scientific notation (e.g. 3.00 \\times 10^{-15})."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float for LaTeX scientific notation: {val!r}")
    if val == 0.0:
        return f"{0.0:+.{prec}f}" if signed else f"{0.0:.{prec}f}"
    spec = f"+.{prec}e" if signed else f".{prec}e"
    mant, exp_str = format(val, spec).split("e")
    exp = int(exp_str)
    if exp == 0:
        return mant
    return rf"{mant} \times 10^{{{exp}}}"


def load_csv(path: pathlib.Path, missing_hint: str = "") -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of dicts, raising FileNotFoundError if absent."""
    if not path.exists():
        suffix = f" {missing_hint}" if missing_hint else ""
        raise FileNotFoundError(f"Missing dataset {path}.{suffix}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: pathlib.Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk, raising FileNotFoundError if absent."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset {path}.")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_pub_style(
    plt_mod: Any,
    *,
    font_family: str = "DejaVu Sans",
    font_size: float = 9.5,
    extra: dict[str, Any] | None = None,
) -> None:
    """Configure clean publication-ready Matplotlib rcParams."""
    params: dict[str, Any] = {
        "font.family": font_family,
        "font.size": font_size,
        "axes.titlesize": font_size + 1.0,
        "axes.titleweight": "bold",
        "axes.labelsize": font_size,
        "legend.fontsize": max(6.5, font_size - 1.3),
        "xtick.labelsize": max(7.0, font_size - 1.0),
        "ytick.labelsize": max(7.0, font_size - 1.0),
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
    if extra:
        params.update(extra)
    plt_mod.rcParams.update(params)


def _default_file_mode() -> int:
    """Compute standard file permissions honoring the current POSIX process umask."""
    mask = os.umask(0o022)
    os.umask(mask)
    return 0o666 & ~mask


def atomic_write_text(path: pathlib.Path, content: str) -> None:
    """Atomically write UTF-8 LF text via a sibling temporary file + os.replace."""
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        if os.name != "nt":
            os.chmod(tmp_path, _default_file_mode())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_fig(fig: Any, target: pathlib.Path) -> None:
    """Atomically render a Matplotlib figure to `target` without following symlinks."""
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".tmp"
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=suffix)
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        fig.savefig(tmp_path)
        if os.name != "nt":
            os.chmod(tmp_path, _default_file_mode())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
