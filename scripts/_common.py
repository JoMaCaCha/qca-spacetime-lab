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
import time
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


def lin_fit_r2(xs: Any, ys: Any) -> tuple[float, float, float]:
    """Ordinary least-squares fit y = a + b*x returning (intercept, slope, R^2); scale-invariant and NaN-safe."""
    x_list = [float(v) for v in xs]
    y_list = [float(v) for v in ys]
    n = len(x_list)
    if n < 2 or n != len(y_list):
        return math.nan, math.nan, math.nan
    if not (all(math.isfinite(v) for v in x_list) and all(math.isfinite(v) for v in y_list)):
        return math.nan, math.nan, math.nan
    mx = sum(x_list) / n
    my = sum(y_list) / n
    dx = [x - mx for x in x_list]
    dy = [y - my for y in y_list]
    sx_scale = max(abs(d) for d in dx)
    sy_scale = max(abs(d) for d in dy)
    if not (math.isfinite(sx_scale) and math.isfinite(sy_scale)) or sx_scale == 0.0:
        return math.nan, math.nan, math.nan
    if sy_scale == 0.0:
        return my, 0.0, 1.0
    sxx_s = sum((d / sx_scale) ** 2 for d in dx)
    syy_s = sum((d / sy_scale) ** 2 for d in dy)
    sxy_s = sum((a / sx_scale) * (b / sy_scale) for a, b in zip(dx, dy))
    if not (math.isfinite(sxx_s) and math.isfinite(syy_s) and math.isfinite(sxy_s)) or sxx_s <= 0.0:
        return math.nan, math.nan, math.nan
    slope = (sxy_s / sxx_s) * (sy_scale / sx_scale)
    intercept = my - slope * mx
    denom = math.sqrt(sxx_s * syy_s)
    r = (sxy_s / denom) if denom > 0.0 else 0.0
    r2 = r * r
    if not (math.isfinite(intercept) and math.isfinite(slope) and math.isfinite(r2)):
        return math.nan, math.nan, math.nan
    return intercept, slope, max(0.0, min(1.0, r2))


def escape_latex(text: str) -> str:
    """Escape all LaTeX special characters in a single pass."""
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_ESCAPES[m.group(0)], text)


def require_finite(val: float | str, label: str = "value") -> float:
    """Parse a float and fail fast on bool/NaN/Inf before plotting or emitting LaTeX."""
    if isinstance(val, bool):
        raise ValueError(f"Boolean is not a valid numeric value for {label}: {val!r}")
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
    """Read a UTF-8 CSV file into a list of dicts, rejecting missing or extra columns."""
    if not path.exists():
        suffix = f" {missing_hint}" if missing_hint else ""
        raise FileNotFoundError(f"Missing dataset {path}.{suffix}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV {path} is missing a header row.")
        rows: list[dict[str, str]] = []
        for idx, row in enumerate(reader, start=2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV row {idx} in {path}: column count mismatch ({row!r})")
            rows.append(row)
        return rows


def load_json(path: pathlib.Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk, raising FileNotFoundError if absent or ValueError if not a dict."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset {path}.")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}.")
    return data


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
    """Compute standard file permissions without mutating the process-global umask."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("Umask:"):
                    mask = int(line.split(":", 1)[1].strip(), 8)
                    return 0o666 & ~mask
    except OSError:
        pass
    return 0o644


def _replace_with_retry(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Atomically replace `dst` with `src`, retrying transient Windows/OneDrive PermissionError."""
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(0.02 * (1 << attempt))


def atomic_write_text(path: pathlib.Path, content: str) -> None:
    """Atomically write UTF-8 LF text via a sibling temporary file + fsync + os.replace."""
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = pathlib.Path(tmp_name)
    fd_owned = True
    try:
        f = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        fd_owned = False
        with f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if os.name != "nt":
            os.chmod(tmp_path, _default_file_mode())
        _replace_with_retry(tmp_path, path)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_fig(fig: Any, target: pathlib.Path, fmt: str | None = None) -> None:
    """Atomically render a Matplotlib figure to `target` without closing/reopening or following symlinks."""
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    out_fmt = (fmt or target.suffix.lstrip(".") or "png").lower()
    suffix = target.suffix or f".{out_fmt}"
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=suffix)
    tmp_path = pathlib.Path(tmp_name)
    fd_owned = True
    try:
        f = os.fdopen(fd, "wb")
        fd_owned = False
        with f:
            fig.savefig(f, format=out_fmt)
            f.flush()
            os.fsync(f.fileno())
        if os.name != "nt":
            os.chmod(tmp_path, _default_file_mode())
        _replace_with_retry(tmp_path, target)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise
