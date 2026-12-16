"""Golden data: flatten probe output, store it, load it, compare against it."""
import fnmatch
import pathlib
from dataclasses import dataclass, field

import numpy as np

GOLDEN_DIR = pathlib.Path(__file__).resolve().parent.parent / "golden"
SEP = "/"


def flatten(obj, prefix=""):
    """Turn nested dicts into {"a/b/c": ndarray}. Leaves become numpy arrays."""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if not isinstance(key, str) or SEP in key:
                raise ValueError(f"bad key {key!r} under {prefix!r}")
            out.update(flatten(value, f"{prefix}{key}{SEP}"))
        return out
    key = prefix[:-1]
    if obj is None:
        return {key: np.array("<None>")}
    arr = np.asarray(obj)
    if arr.dtype == object:
        raise TypeError(f"{key}: probe returned a ragged or object value: {obj!r}")
    return {key: arr}


# Port output with the box-box depth emulation off, pinned for regression tests.
BOXBOX_OFF = "port_boxbox_off"


def path_for(name, subdir=None):
    return (GOLDEN_DIR / subdir if subdir else GOLDEN_DIR) / f"{name}.npz"


def save(name, data, subdir=None):
    path = path_for(name, subdir)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = flatten(data)
    np.savez_compressed(path, **flat)
    return flat


def exists(name, subdir=None):
    return path_for(name, subdir).exists()


def load(name, subdir=None):
    with np.load(path_for(name, subdir), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@dataclass(frozen=True)
class Tol:
    """Comparison tolerance. ``exact`` means bit-for-bit equality."""
    atol: float = 0.0
    rtol: float = 0.0
    exact: bool = False

    def describe(self):
        return "exact" if self.exact else f"atol={self.atol:g} rtol={self.rtol:g}"


EXACT = Tol(exact=True)


@dataclass
class Policy:
    """Default tolerance for a probe plus per-key overrides (glob patterns)."""
    default: Tol
    overrides: tuple = field(default_factory=tuple)  # ((pattern, Tol), ...)

    def for_key(self, key):
        for pattern, tol in self.overrides:
            if fnmatch.fnmatchcase(key, pattern):
                return tol
        return self.default


@dataclass
class KeyResult:
    key: str
    tol: Tol
    ok: bool
    max_abs: float = 0.0
    max_rel: float = 0.0
    message: str = ""


def compare_key(key, actual, golden, tol):
    if actual.shape != golden.shape:
        return KeyResult(key, tol, False, np.inf, np.inf,
                         f"shape {actual.shape} != golden {golden.shape}")
    numeric = np.issubdtype(golden.dtype, np.number) or golden.dtype == np.bool_
    if not numeric or not (np.issubdtype(actual.dtype, np.number) or actual.dtype == np.bool_):
        ok = actual.dtype.kind == golden.dtype.kind and np.array_equal(actual, golden)
        msg = "" if ok else f"value {_short(actual)} != golden {_short(golden)}"
        return KeyResult(key, tol, ok, 0.0 if ok else np.inf, 0.0 if ok else np.inf, msg)
    a = actual.astype(np.float64)
    g = golden.astype(np.float64)
    nan_mismatch = np.isnan(a) != np.isnan(g)
    if nan_mismatch.any():
        return KeyResult(key, tol, False, np.inf, np.inf, "NaN pattern differs")
    finite = ~np.isnan(g)
    diff = np.abs(np.where(finite, a - g, 0.0))
    diff = np.where(np.isinf(g) & (a == g), 0.0, diff)
    max_abs = float(diff.max()) if diff.size else 0.0
    denom = np.maximum(np.abs(g), 1e-12)
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    if tol.exact:
        ok = np.array_equal(a[finite], g[finite])
    else:
        ok = bool(np.all(diff <= tol.atol + tol.rtol * np.abs(np.where(finite, g, 0.0))))
    msg = ""
    if not ok:
        idx = np.unravel_index(int(np.argmax(diff)), diff.shape) if diff.size else ()
        msg = (f"max |diff|={max_abs:.3e} at {idx}: actual={a[idx] if diff.size else a} "
               f"golden={g[idx] if diff.size else g}")
    return KeyResult(key, tol, ok, max_abs, max_rel, msg)


def compare(actual_flat, golden_flat, policy):
    results = []
    missing = sorted(set(golden_flat) - set(actual_flat))
    extra = sorted(set(actual_flat) - set(golden_flat))
    for key in missing:
        results.append(KeyResult(key, policy.for_key(key), False, np.inf, np.inf, "missing in actual"))
    for key in extra:
        results.append(KeyResult(key, policy.for_key(key), False, np.inf, np.inf, "not in golden"))
    for key in sorted(set(actual_flat) & set(golden_flat)):
        results.append(compare_key(key, np.asarray(actual_flat[key]), golden_flat[key], policy.for_key(key)))
    return results


def failure_report(name, results, limit=25):
    bad = [r for r in results if not r.ok]
    lines = [f"{name}: {len(bad)} of {len(results)} keys differ from the golden"]
    for r in bad[:limit]:
        lines.append(f"  {r.key} [{r.tol.describe()}]: {r.message}")
    if len(bad) > limit:
        lines.append(f"  ... and {len(bad) - limit} more")
    return "\n".join(lines)


def _short(arr, n=120):
    text = np.array2string(np.asarray(arr), threshold=8)
    return text if len(text) <= n else text[:n] + "..."
