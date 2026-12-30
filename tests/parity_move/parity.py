"""The engine of the parity record of the forms dmipy-analytic receives (dmrai-lab/dmipy-sim#834): run a group of
:mod:`calls` under a spelling of :mod:`apis`, flatten what it returns, write it as a record, and compare a record with
another. A change a pull request means to make is declared in ``reference/declared_changes.json`` (see
:func:`load_declared`): every other value must still be identical.

A record is a directory: ``manifest.json`` (the environment it was taken in and the packages' commits) and per group
``<group>.json`` (every value: an array's dtype, shape and sha256, a scalar or a string exactly, bytes by their
sha256) with ``<group>.npz`` (the arrays). Two records agree on a group when every key is in both and every value is
identical: arrays by ``np.array_equal(..., equal_nan=True)`` and their sha256, the rest exactly.

Every group runs in a fresh interpreter with one BLAS and XLA thread, a fixed hash seed, JAX on its CPU and the
packages' disk caches in an empty directory, so that a value cannot come from an earlier call or another order."""
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent

ENV = {
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_X64": "0", "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "", "DMIPY_REPLAY_CPU_THREADS": "1",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
}
PACKAGES = ("dmipy-replay", "dmipy-sim", "dmipy-analytic")
"""The packages a record names, with the commit each was installed from."""
MAX_DECLARED_RTOL = 1e-12
#: A declared complex number is a signal after some thousand matrix products: its last digits are the processor's and the
#: BLAS build's (6e-13 at most between eight environments), so it is held to this, on the modulus of the difference.
DECLARED_COMPLEX_RTOL = 1e-11


def _env(cache, spelling):
    env = dict(os.environ, **ENV)
    for var in ("DMIPY_SIM_CACHE", "DMIPY_REPLAY_CACHE", "DMIPY_SIM_RUN_DIR"):
        env[var] = str(Path(cache) / var.lower())
    # this directory only: the tests directory holds a package named ``jax`` (the twins' tests) that would shadow JAX
    env["PYTHONPATH"] = os.pathsep.join([str(HERE)] + [p for p in [env.get("PYTHONPATH")] if p])
    return env


# --------------------------------------------------------------------------------------------- values -> a record
def _sha(b):
    return hashlib.sha256(b).hexdigest()


def flatten(values, prefix=""):
    """``{key: value}`` with every dict and list flattened into ``key/child`` keys."""
    out = {}
    for k, v in values.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "/"))
        elif isinstance(v, (list, tuple)) and any(hasattr(x, "shape") or isinstance(x, (dict, list, tuple)) for x in v):
            out.update(flatten({str(i): x for i, x in enumerate(v)}, key + "/"))
        else:
            out[key] = v
    return out


def encode(values):
    """``(entries, arrays)``: the JSON entry of every value and the arrays to store."""
    import numpy as np
    entries, arrays = {}, {}
    for k, v in flatten(values).items():
        if isinstance(v, (bytes, bytearray)):
            entries[k] = {"kind": "bytes", "sha256": _sha(bytes(v)), "n": len(v)}
        elif hasattr(v, "shape") and hasattr(v, "dtype") and not np.isscalar(v):
            a = np.asarray(v)
            if a.dtype == object:
                entries[k] = {"kind": "repr", "value": repr(a.tolist())}
                continue
            a = np.ascontiguousarray(a)
            name = f"a{len(arrays)}"
            entries[k] = {"kind": "array", "dtype": a.dtype.str, "shape": list(a.shape), "sha256": _sha(a.tobytes()),
                          "npz": name}
            arrays[name] = a
        elif isinstance(v, (np.generic,)):
            entries[k] = {"kind": "scalar", "dtype": v.dtype.str, "value": repr(v.item())}
        elif v is None or isinstance(v, (bool, int, float, complex, str)):
            entries[k] = {"kind": type(v).__name__, "value": v if not isinstance(v, (float, complex)) else repr(v)}
        elif isinstance(v, (list, tuple)):
            entries[k] = {"kind": "list", "value": json.dumps(v, default=repr)}
        else:
            entries[k] = {"kind": "repr", "value": repr(v)}
    return entries, arrays


def run_group(group, spelling):
    """``(status, values or reason, seconds)`` of one group in this interpreter."""
    import apis
    import calls
    api = apis.SPELLINGS[spelling]()
    t0 = time.perf_counter()
    try:
        values = calls.GROUPS[group](api)
    except apis.Pending as exc:
        return "pending", str(exc), time.perf_counter() - t0
    return "ok", values, time.perf_counter() - t0


def _child(group, spelling, out_dir):
    status, values, seconds = run_group(group, spelling)
    out = Path(out_dir)
    if status == "pending":
        (out / f"{group}.json").write_text(json.dumps({"status": "pending", "reason": values, "seconds": seconds}, indent=1))
        return
    import numpy as np
    entries, arrays = encode(values)
    np.savez_compressed(out / f"{group}.npz", **arrays)
    (out / f"{group}.json").write_text(json.dumps({"status": "ok", "seconds": seconds, "entries": entries}, indent=1,
                                                  sort_keys=True))


def _git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def _package(name):
    """The installed package's version and the commit it was installed from."""
    try:
        dist = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    info = {"version": dist.version}
    direct = dist.read_text("direct_url.json")
    if direct:
        d = json.loads(direct)
        info["commit"] = (d.get("vcs_info") or {}).get("commit_id")
        if info["commit"] is None and d.get("url", "").startswith("file://"):
            info["commit"] = _git_commit(d["url"][7:])
    return info


def manifest(spelling):
    """The environment a record is taken in: what decides the last bit of a sum besides the code."""
    code = """
import json, platform, sys
import numpy, scipy
info = dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__)
try:
    import jax, jaxlib; info.update(jax=jax.__version__, jaxlib=jaxlib.__version__)
except ImportError: pass
try:
    import torch; info.update(torch=torch.__version__)
except ImportError: pass
try:
    from threadpoolctl import threadpool_info
    info["blas"] = [dict(api=p.get("internal_api"), version=p.get("version"), threads=p.get("num_threads"),
                         arch=p.get("architecture")) for p in threadpool_info() if p.get("user_api") == "blas"]
except ImportError: pass
print(json.dumps(info))
"""
    with tempfile.TemporaryDirectory() as cache:
        env = _env(cache, spelling)
        libs = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                         check=True).stdout)
    cpu = None
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor() or None
    return {"spelling": spelling, "packages": {name: _package(name) for name in PACKAGES},
            "libraries": libs, "machine": platform.machine(), "cpu": cpu, "env": dict(ENV)}


def record(out_dir, spelling, groups=None):
    """Run every group (or ``groups``) under ``spelling``, each in a fresh interpreter, into ``out_dir``."""
    import calls
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest(spelling), indent=1, sort_keys=True))
    for group in groups or list(calls.GROUPS):
        with tempfile.TemporaryDirectory() as cache:
            t0 = time.perf_counter()
            r = subprocess.run([sys.executable, str(HERE / "parity.py"), "_child", group, spelling, str(out)], env=_env(cache, spelling),
                               capture_output=True, text=True)
            if r.returncode:
                (out / f"{group}.json").write_text(json.dumps({"status": "failed", "stderr": r.stderr[-20000:]}, indent=1))
            status = json.loads((out / f"{group}.json").read_text())["status"]
            print(f"{group:24s} {status:8s} {time.perf_counter() - t0:7.1f} s", flush=True)
            if r.returncode:
                print(r.stderr[-4000:], file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------- record vs record
def _load(d, group):
    import numpy as np
    j = json.loads((Path(d) / f"{group}.json").read_text())
    if j.get("status") == "ok":
        with np.load(Path(d) / f"{group}.npz") as z:
            j["arrays"] = {k: z[e["npz"]] for k, e in j["entries"].items() if e["kind"] == "array"}
    return j


def load_declared(path):
    """The declared intended changes of ``path`` (JSON): ``{"rtol": r, "changes": [{"group", "key", "reason"}, ...]}``.

    Each change names one key of one group, exactly (no pattern), with the one line saying why it moves. The values
    of a declared key are no longer compared with the record taken before; they are compared with the committed
    reference (the directory holding ``path``) to a relative tolerance ``rtol`` on finite floating-point elements.
    The tolerance is required and capped at ``MAX_DECLARED_RTOL``. Returns ``(rtol, {(group, key): reason}, committed_dir)``."""
    path = Path(path)
    d = json.loads(path.read_text())
    rtol = d.get("rtol")
    if not isinstance(rtol, float) or not math.isfinite(rtol) or not 0 < rtol <= MAX_DECLARED_RTOL:
        raise ValueError(f"{path}: 'rtol' must be a finite positive float at most {MAX_DECLARED_RTOL:g}")
    reasons = {}
    for c in d["changes"]:
        group, key, reason = c["group"], c["key"], c["reason"]
        if any(ch in key for ch in "*?[]"):
            raise ValueError(f"{path}: {key!r} is a pattern; a declared change names one key")
        if not reason.strip():
            raise ValueError(f"{path}: {group}/{key} has no reason")
        if (group, key) in reasons:
            raise ValueError(f"{path}: {group}/{key} is declared twice")
        reasons[(group, key)] = reason
    return rtol, reasons, path.parent


def _declared_entry_error(entry):
    import numpy as np
    if entry is None:
        return "declared, but not in the committed reference"
    if entry["kind"] != "complex" and (entry["kind"] != "array" or np.dtype(entry["dtype"]).kind != "f"):
        return "a declared change requires a floating-point array or a complex number"
    return None


def _validate_declarations(declared, known_groups):
    _, reasons, committed_dir = declared
    for group in sorted({group for group, _ in reasons}):
        keys = sorted(key for g, key in reasons if g == group)
        if group not in known_groups:
            return f"{group}/{keys[0]}: unknown group"
        path = committed_dir / f"{group}.json"
        entries = json.loads(path.read_text()).get("entries", {}) if path.is_file() else {}
        for key in keys:
            error = _declared_entry_error(entries.get(key))
            if error:
                return f"{group}/{key}: {error}"
    return None


def _ratio(delta, r):
    """``delta / |r|`` as a float for the message (infinite for a zero reference or beyond the float range)."""
    try:
        return float(delta / abs(r)) if r else math.inf
    except OverflowError:
        return math.inf


def _declared_diffs(k, entry_new, arr_new, committed_dir, group, rtol):
    """Differences of the declared array (or complex number, whose modulus of the difference counts) ``k`` from the committed reference: its kind, dtype and shape must be the
    committed ones and every element within ``rtol`` of it (relative to the committed element, so a zero stays zero)."""
    import numpy as np
    c = _load(committed_dir, group)
    ec = c["entries"].get(k) if c.get("status") == "ok" else None
    error = _declared_entry_error(ec)
    if error:
        return [f"{k}: {error}"]
    if ec["kind"] == entry_new["kind"] == "complex":
        new, ref = complex(entry_new["value"]), complex(ec["value"])
        if abs(new - ref) <= DECLARED_COMPLEX_RTOL * abs(ref):
            return []
        return [f"{k}: declared change beyond its tolerance {DECLARED_COMPLEX_RTOL:g}: {new} against the committed {ref}"]
    if entry_new["kind"] != "array" or {x: ec.get(x) for x in ("kind", "dtype", "shape")} != \
            {x: entry_new.get(x) for x in ("kind", "dtype", "shape")}:
        return [f"{k}: declared, but its kind, dtype or shape is not the committed reference's"]
    n, ref = arr_new, c["arrays"][k]
    ok = np.array((np.isnan(n) & np.isnan(ref)) | (n == ref))
    finite = np.isfinite(n) & np.isfinite(ref)
    # Exact arithmetic: |new - ref| <= rtol * |ref| decided on Fractions of the floats (rounding in float arithmetic
    # admits changes just beyond the tolerance, notably among subnormals). The declared arrays are small.
    exact_rtol = Fraction(rtol)
    worst = 0.0
    for i in np.flatnonzero(finite):
        r, v = Fraction(float(ref.flat[i])), Fraction(float(n.flat[i]))
        delta = abs(v - r)
        if delta <= exact_rtol * abs(r):
            ok.flat[i] = True
        else:
            worst = max(worst, _ratio(delta, r))
    if ok.all():
        return []
    if not ok[~finite].all():
        worst = np.inf
    return [f"{k}: declared change beyond its tolerance {rtol:g}: {int((~ok).sum())} of {ok.size} elements, worst "
            f"relative difference from the committed reference {worst:g}"]


def compare(ref_dir, new_dir, group, declared=None):
    """``(status, differences)`` of one group: ``identical``, ``DIFFERENT``, ``pending`` or ``failed``.

    ``declared`` is :func:`load_declared`'s result: its keys of this group are compared with the committed reference
    to its tolerance instead of with ``ref_dir``; every other key must be identical."""
    import numpy as np
    a, b = _load(ref_dir, group), _load(new_dir, group)
    if a.get("status") != "ok":
        return "failed", [f"the reference did not run: {a.get('stderr', a.get('reason'))}"]
    if b.get("status") == "pending":
        return "pending", [b["reason"]]
    if b.get("status") != "ok":
        return "failed", [b.get("stderr", "")[-3000:]]
    rtol, reasons, committed_dir = declared if declared else (None, {}, None)
    diffs = []
    ea, eb = a["entries"], b["entries"]
    for k in sorted(set(ea) | set(eb)):
        if (group, k) in reasons:
            if k not in eb:
                diffs.append(f"{k}: missing")
            else:
                diffs += _declared_diffs(k, eb[k], b["arrays"].get(k), committed_dir, group, rtol)
        elif k not in eb:
            diffs.append(f"{k}: missing")
        elif k not in ea:
            diffs.append(f"{k}: not in the reference")
        elif {**ea[k], "npz": None} != {**eb[k], "npz": None}:
            diffs.append(f"{k}: {json.dumps(ea[k])[:300]} != {json.dumps(eb[k])[:300]}")
        elif ea[k]["kind"] == "array":
            ref, new = a["arrays"][k], b["arrays"][k]
            if not np.array_equal(ref, new, equal_nan=ref.dtype.kind in "fc"):
                diffs.append(f"{k}: the arrays differ")
    stale = sorted(k for g, k in reasons if g == group and k not in eb and k not in ea)
    diffs += [f"{k}: declared, but in no record" for k in stale]
    return ("identical" if not diffs else "DIFFERENT"), diffs


def compare_records(ref_dir, other_dir, groups=None):
    """Compare two records group by group without running anything; returns the exit status."""
    import calls
    worst = 0
    for group in groups or list(calls.GROUPS):
        status, diffs = compare(ref_dir, other_dir, group)
        print(f"{group:24s} {status:10s}")
        for d in diffs[:10]:
            print("    " + d)
        worst |= status != "identical"
    return worst


def check(ref_dir, spelling, groups=None, require_all=False, keep=None, declared=None):
    """Run the groups under ``spelling`` and compare them with the record in ``ref_dir`` (``declared``: see
    :func:`compare`); returns the exit status."""
    import calls
    if declared is not None:
        error = _validate_declarations(declared, calls.GROUPS)
        if error:
            print(error, file=sys.stderr)
            return 1
    groups = groups or list(calls.GROUPS)
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(keep or tmp)
        record(new, spelling, groups)
        print()
        worst = 0
        ref_env = json.loads((Path(ref_dir) / "manifest.json").read_text())
        new_env = json.loads((new / "manifest.json").read_text())
        if ref_env["libraries"] != new_env["libraries"] or ref_env["cpu"] != new_env["cpu"]:
            print("note: the environment differs from the record's:", json.dumps(ref_env["libraries"]), ref_env["cpu"],
                  "vs", json.dumps(new_env["libraries"]), new_env["cpu"])
        for group in groups:
            status, diffs = compare(ref_dir, new, group, declared)
            n = len(json.loads((Path(ref_dir) / f"{group}.json").read_text()).get("entries", {}))
            print(f"{group:24s} {status:10s} {n:5d} values")
            for d in diffs[:40]:
                print("    " + d)
            if status in ("DIFFERENT", "failed") or (status == "pending" and require_all):
                worst = 1
        return worst


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "_child":
    sys.path[:0] = [str(HERE)]
    _child(*sys.argv[2:5])
