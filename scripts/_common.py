#!/usr/bin/env python3
"""Shared stdlib utilities for independent Python verification and publication scripts."""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
import json
import math
import os
import pathlib
import re
import stat
import tempfile
import threading
import time
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR: pathlib.Path = ROOT / "datos_investigacion"
E_PLANCK_GEV: float = 1.22089e19
MAX_DATA_FILE_BYTES: int = 32 * 1024 * 1024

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
    xs_raw = list(xs)
    ys_raw = list(ys)
    if any(isinstance(v, bool) or getattr(getattr(v, "dtype", None), "kind", "") == "b" for v in xs_raw) or any(
        isinstance(v, bool) or getattr(getattr(v, "dtype", None), "kind", "") == "b" for v in ys_raw
    ):
        return math.nan, math.nan, math.nan
    x_list = [float(v) for v in xs_raw]
    y_list = [float(v) for v in ys_raw]
    n = len(x_list)
    if n < 2 or n != len(y_list):
        return math.nan, math.nan, math.nan
    if not (all(math.isfinite(v) for v in x_list) and all(math.isfinite(v) for v in y_list)):
        return math.nan, math.nan, math.nan
    max_x = max(abs(x) for x in x_list)
    max_y = max(abs(y) for y in y_list)
    if max_x == 0.0:
        return math.nan, math.nan, math.nan
    mx_s = sum(x / max_x for x in x_list) / n
    my_s = (sum(y / max_y for y in y_list) / n) if max_y > 0.0 else 0.0
    if not (math.isfinite(mx_s) and math.isfinite(my_s)):
        return math.nan, math.nan, math.nan
    dx_s = [(x / max_x) - mx_s for x in x_list]
    dy_s = [(y / max_y) - my_s for y in y_list] if max_y > 0.0 else [0.0] * n
    sx_scale = max(abs(d) for d in dx_s)
    sy_scale = max(abs(d) for d in dy_s)
    if not (math.isfinite(sx_scale) and math.isfinite(sy_scale)) or sx_scale == 0.0:
        return math.nan, math.nan, math.nan
    if max_y == 0.0 or sy_scale == 0.0:
        my = my_s * max_y
        return (my, 0.0, 1.0) if math.isfinite(my) else (math.nan, math.nan, math.nan)
    sxx_s = sum((d / sx_scale) ** 2 for d in dx_s)
    syy_s = sum((d / sy_scale) ** 2 for d in dy_s)
    sxy_s = sum((a / sx_scale) * (b / sy_scale) for a, b in zip(dx_s, dy_s))
    if not (math.isfinite(sxx_s) and math.isfinite(syy_s) and math.isfinite(sxy_s)) or sxx_s <= 0.0:
        return math.nan, math.nan, math.nan
    slope_scaled = (sxy_s / sxx_s) * (sy_scale / sx_scale)
    slope = slope_scaled * (max_y / max_x)
    intercept = (my_s - slope_scaled * mx_s) * max_y
    denom = math.sqrt(sxx_s * syy_s)
    r = (sxy_s / denom) if denom > 0.0 else 0.0
    r2 = r * r
    if not (math.isfinite(intercept) and math.isfinite(slope) and math.isfinite(r2)):
        return math.nan, math.nan, math.nan
    return intercept, slope, max(0.0, min(1.0, r2))


def escape_latex(text: str) -> str:
    """Escape all LaTeX special characters in a single pass."""
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_ESCAPES[m.group(0)], text)


def _is_bool_like(val: Any) -> bool:
    """Return True for Python `bool` or NumPy boolean scalars (`np.bool_`) without importing numpy."""
    if isinstance(val, bool):
        return True
    t = type(val)
    return t.__module__ == "numpy" and t.__name__ in ("bool", "bool_", "bool8")


def require_finite(val: float | str, label: str = "value") -> float:
    """Parse a float and fail fast on bool/np.bool_/NaN/Inf before plotting or emitting LaTeX."""
    if _is_bool_like(val):
        raise ValueError(f"Boolean is not a valid numeric value for {label}: {val!r}")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value for {label}: {val!r}")
    return num


def parse_int(val: int | float | str, label: str = "int") -> int:
    """Parse an exact integer from CSV/JSON fields (e.g. '16', '16.0', or > 2^53 ints without float loss)."""
    if _is_bool_like(val):
        raise ValueError(f"Boolean is not a valid integer for {label}: {val!r}")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Empty integer value for {label}: {val!r}")
        try:
            return int(s, 10)
        except ValueError:
            pass
        try:
            dec = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid integer value for {label}: {val!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"Non-finite integer value for {label}: {val!r}")
        if dec.is_zero():
            return 0
        if abs(dec.adjusted()) > 308:
            raise ValueError(f"Integer magnitude out of safe bounds for {label}: {val!r}")
        if dec != dec.to_integral_value():
            raise ValueError(f"Non-integer value for {label}: {val!r}")
        return int(dec)
    num = require_finite(val, label)
    if not num.is_integer():
        raise ValueError(f"Non-integer value for {label}: {val!r}")
    return int(num)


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


def _check_regular_readable_file(path: pathlib.Path, missing_hint: str = "", max_bytes: int = MAX_DATA_FILE_BYTES) -> None:
    """Ensure `path` exists, is a regular file (not FIFO/dir/device), and stays within `max_bytes`."""
    try:
        st = os.stat(path)
    except FileNotFoundError as exc:
        suffix = f" {missing_hint}" if missing_hint else ""
        raise FileNotFoundError(f"Missing dataset {path}.{suffix}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular file {path}")
    if st.st_size > max_bytes:
        raise ValueError(f"Refusing oversized dataset {path} ({st.st_size} bytes > {max_bytes} limit)")


def load_csv(path: pathlib.Path, missing_hint: str = "", max_bytes: int = MAX_DATA_FILE_BYTES) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of dicts, rejecting duplicate headers or column count mismatches."""
    _check_regular_readable_file(path, missing_hint=missing_hint, max_bytes=max_bytes)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV {path} is missing a header row.")
        seen_headers: set[str] = set()
        for col in reader.fieldnames:
            if col is None or not col.strip() or col in seen_headers:
                raise ValueError(f"Duplicate or empty CSV header {col!r} in {path}")
            seen_headers.add(col)
        rows: list[dict[str, str]] = []
        for idx, row in enumerate(reader, start=2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV row {idx} in {path}: column count mismatch ({row!r})")
            rows.append(row)
        return rows


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key {k!r} is not allowed")
        obj[k] = v
    return obj


def load_json(path: pathlib.Path, max_bytes: int = MAX_DATA_FILE_BYTES) -> dict[str, Any]:
    """Read a UTF-8 RFC 8259 JSON object from disk, rejecting NaN/Infinity tokens, duplicate keys, and non-objects."""
    _check_regular_readable_file(path, max_bytes=max_bytes)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(
            f,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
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
        "svg.hashsalt": "qca-spacetime-lab",
    }
    if extra:
        params.update(extra)
    plt_mod.rcParams.update(params)


_UMASK_LOCK = threading.Lock()
_CACHED_FILE_MODE: int | None = None


def _default_file_mode() -> int:
    """Compute standard file permissions respecting POSIX umask (Linux /proc and macOS/BSD fallback)."""
    global _CACHED_FILE_MODE
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("Umask:"):
                    mask = int(line.split(":", 1)[1].strip(), 8)
                    return 0o666 & ~mask
    except OSError:
        pass
    if os.name != "nt":
        with _UMASK_LOCK:
            if _CACHED_FILE_MODE is None:
                cur = os.umask(0o022)
                os.umask(cur)
                _CACHED_FILE_MODE = 0o666 & ~cur
            return _CACHED_FILE_MODE
    return 0o644


def _is_symlink_or_junction(path: pathlib.Path) -> bool:
    """Return True if `path` is a symlink or (on Windows) an NTFS junction/mount point."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction is not None and isjunction(path))


def _reject_symlink_target_and_parent(path: pathlib.Path) -> None:
    """Refuse '..' traversal and symlink/junction components on the raw path, inside ROOT, or temp subtrees."""
    if ".." in path.parts:
        raise ValueError(f"Refusing '..' component in destination path: {path}")
    abs_path = pathlib.Path(os.path.abspath(str(path)))
    if _is_symlink_or_junction(abs_path):
        raise ValueError(f"Refusing to overwrite symlink or junction destination: {path}")
    if abs_path.exists() and abs_path.is_dir():
        raise ValueError(f"Refusing to overwrite directory destination: {path}")
    if _is_symlink_or_junction(abs_path.parent):
        raise ValueError(f"Refusing to write through symlink or junction parent directory: {abs_path.parent}")
    if not path.is_absolute():
        cur_rel = pathlib.Path(os.getcwd())
        for part in path.parts:
            if part == ".":
                continue
            cur_rel = cur_rel / part
            if _is_symlink_or_junction(cur_rel):
                raise ValueError(f"Refusing symlink or junction component in destination path: {cur_rel}")
    root_abs = pathlib.Path(os.path.abspath(str(ROOT)))
    try:
        rel = abs_path.relative_to(root_abs)
    except ValueError:
        rel = None
    if rel is not None:
        if _is_symlink_or_junction(root_abs):
            raise ValueError(f"Refusing symlink or junction root directory: {root_abs}")
        cur = root_abs
        for part in rel.parts:
            cur = cur / part
            if _is_symlink_or_junction(cur):
                raise ValueError(f"Refusing symlink or junction component in destination path: {cur}")
        return
    # For absolute paths outside ROOT, check every intermediate component below a known temp root
    # (including macOS `/tmp` -> `/private/tmp` without falsely flagging OS-level root symlinks).
    temp_roots = [
        pathlib.Path(os.path.abspath(tempfile.gettempdir())),
        pathlib.Path(os.path.realpath(tempfile.gettempdir())),
    ]
    if os.name != "nt":
        temp_roots.extend([pathlib.Path("/tmp"), pathlib.Path(os.path.realpath("/tmp"))])
    matched_root: pathlib.Path | None = None
    rel_tmp: pathlib.Path | None = None
    for cand_root in temp_roots:
        try:
            rel_tmp = abs_path.relative_to(cand_root)
            matched_root = cand_root
            break
        except ValueError:
            continue
    if matched_root is not None and rel_tmp is not None:
        cur = matched_root
        for part in rel_tmp.parts:
            cur = cur / part
            if _is_symlink_or_junction(cur):
                raise ValueError(f"Refusing symlink or junction component in destination path: {cur}")
    elif path.is_absolute():
        cur = pathlib.Path(path.anchor)
        for part in path.parts[1:]:
            cur = cur / part
            if _is_symlink_or_junction(cur):
                raise ValueError(f"Refusing symlink or junction component in destination path: {cur}")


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
    _reject_symlink_target_and_parent(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _is_symlink_or_junction(path.parent):
        raise ValueError(f"Refusing to write through symlink or junction parent directory: {path.parent}")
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
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_save_fig(fig: Any, target: pathlib.Path, fmt: str | None = None) -> None:
    """Atomically render a Matplotlib figure to `target` without closing/reopening or following symlinks."""
    _reject_symlink_target_and_parent(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if _is_symlink_or_junction(target.parent):
        raise ValueError(f"Refusing to write through symlink or junction parent directory: {target.parent}")
    out_fmt = (fmt or target.suffix.lstrip(".") or "png").lower()
    suffix = target.suffix or f".{out_fmt}"
    meta: dict[str, Any] | None = None
    if out_fmt == "svg":
        meta = {"Date": None}
    elif out_fmt == "pdf":
        meta = {"CreationDate": None}
    elif out_fmt == "png":
        meta = {"Software": "QCA Spacetime Lab"}
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=suffix)
    tmp_path = pathlib.Path(tmp_name)
    fd_owned = True
    try:
        f = os.fdopen(fd, "wb")
        fd_owned = False
        with f:
            save_kwargs: dict[str, Any] = {"format": out_fmt}
            if meta is not None:
                save_kwargs["metadata"] = meta
            fig.savefig(f, **save_kwargs)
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
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
