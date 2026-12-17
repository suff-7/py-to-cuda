"""
Py-to-CUDA, Stage 2, step 2 of 2: test every kernel the model wrote, and sum up what happened.

For each saved attempt (from stage2_generate.py) it:
  1. pulls the CUDA code out of the answer        -> kernel.cu        (no code block = "no_code")
  2. compiles it with load_inline                 -> compile error, or a loaded extension
  3. runs it on the real problem (200k oscillators, 2000 steps) and compares x and v with
     PyTorch eager (same 1e-2 tolerance as v1-v3). The buffers have "guard zones" of a known
     value before and after the data: if the kernel writes outside its array, the guard changes.
  4. runs a small odd case (1003 oscillators, 7 steps, dt 0.01), to catch kernels that only
     work for the test sizes (for example, hard-coded N, steps or dt)
  5. if everything is correct: times it against your hand-written kernel in the same process.
     Both run for 3 s first (the pilot showed the GPU starting at 300-585 MHz after the idle
     compile), then 7 rounds alternate the order; the speedup is the median of the 7 round ratios.
     The ratio to torch.compile (500 steps/call) is estimated from the baseline's ratio.
  6. puts it in exactly one class (see CLASSES below) and writes result.json

Safety and robustness
  - Every attempt runs in its own Python process, with a time limit for compiling and a
    separate one for running. A kernel that hangs or crashes kills only its own process.
  - Generated code runs with your Colab's file access. So this script refuses to run while
    Google Drive is mounted: copy the run folder to /content first, then unmount Drive.
  - Resumable: attempts that already have result.json are skipped. --limit N does only the
    next N, so you can work in chunks.

Run on Colab, after generation (see the README in this folder for the full cell list):
    !python stage2_evaluate.py --run /content/s2 --limit 2      # quick check on 2 attempts
    !python stage2_evaluate.py --run /content/s2                # all the rest
    !python stage2_evaluate.py --run /content/s2 --summary-only # rebuild summary.md

Only quote numbers this script printed. Its classes are rules applied to logs; read the
code of a few attempts in each class before drawing conclusions.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-2                         # main test tolerance, same as v1-v3
EDGE_N, EDGE_STEPS, EDGE_DT = 1003, 7, 0.01
EDGE_TOL = 1e-3                    # small run: errors should be tiny, so a tighter bar
GUARD, GUARD_VAL = 4096, 12345.0   # guard zone length (elements) and value, on both sides
VARIANTS = ("base", "hint", "fixed", "sig", "sigreg", "dtcheck")
SAME_SPEED_BAND = 0.05             # within +-5% of the hand kernel counts as "about the same"
EVAL_VERSION = 2                   # bump when checks/timing change: older results are redone automatically
# v2 timing (after the pilot showed the GPU at 300-585 MHz when timing started):
WARM_S = 3.0                       # run both kernels for this long first, so the GPU clock rises
ROUNDS, REPS = 7, 5                # 7 rounds; each round times A and B (median of 5 calls each), order alternates

# Every attempt gets exactly one class. Order = order of checks.
CLASSES = [
    "no_code",            # no code in the answer
    "compile_error",      # nvcc / compiler / linker failed
    "compile_timeout",    # compiling took longer than --compile-timeout
    "load_error",         # compiled, but Python could not load it (e.g. wrong function signature)
    "runtime_error",      # CUDA or C++ error while running (e.g. illegal memory access)
    "crash",              # the process died from a signal (e.g. segfault)
    "run_timeout",        # running took longer than --run-timeout (e.g. infinite loop)
    "wrong_result",       # ran, but wrong numbers or wrote outside its arrays
    "correct",            # passed every check (subclass says how fast)
]
FAILURE_GROUPS = {        # the 4 groups from the project plan
    "no_code": "no usable code", "compile_error": "compile error", "compile_timeout": "compile error",
    "load_error": "compile error", "runtime_error": "out-of-bounds / crash", "crash": "out-of-bounds / crash",
    "run_timeout": "out-of-bounds / crash", "wrong_result": "wrong math",
}


# ======================= plain-Python helpers (no torch; tested on CPU) =======================
def write_atomic(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[^\n]*\n(.*?)```", re.S)


def extract_code(text):
    """Take the CUDA source out of the model's answer.
    Rule: the longest closed fenced block tagged cuda/cu/cpp/c++/c (or untagged) that contains
    __global__ or vdp_rk4; if none, the whole answer if it has no fences but has both __global__
    and vdp_rk4; else None. A block that never closes (answer cut off at the token limit) counts
    as no code, since half a file can't compile.
    Returns (code, how)."""
    blocks = [(lang.lower(), body) for lang, body in FENCE.findall(text)]
    ok_lang = {"cuda", "cu", "cpp", "c++", "c", "cc", "cxx", ""}
    good = [b for lang, b in blocks if lang in ok_lang and ("__global__" in b or "vdp_rk4" in b)]
    if good:
        return max(good, key=len), "code block"
    if "```" in text:
        # an unclosed block (answer cut off at the token limit)
        m = re.search(r"```[ \t]*(cuda|cu|cpp|c\+\+)?[^\n]*\n(.*)\Z", text, re.S | re.I)
        if m and "__global__" in m.group(2):
            return None, "unclosed code block (answer cut off)"
        return None, "no code block with a kernel"
    if "__global__" in text and "vdp_rk4" in text:
        return text, "whole answer"
    return None, "no code in answer"


def _device_part(code):
    """Rough cut: the text of __global__/__device__ functions (for float-literal counting)."""
    out, i = [], 0
    for m in re.finditer(r"__(global|device)__", code):
        start = m.start()
        brace = code.find("{", start)
        if brace < 0:
            continue
        depth, j = 0, brace
        while j < len(code):
            if code[j] == "{":
                depth += 1
            elif code[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if start >= i:
            out.append(code[start:j + 1])
            i = j + 1
    return "\n".join(out)


def strip_comments(code):
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    return re.sub(r"//[^\n]*", " ", code)


def static_features(code):
    """Simple text checks on the code. These are heuristics (regex), not a compiler's view."""
    if not code:
        return {}
    c = strip_comments(code)
    dev = _device_part(c)
    host = c.replace(dev, " ") if dev else c
    launch_re = re.compile(r"<<<")
    # a kernel launch inside a host-side for/while loop body (one launch per step = slow pattern)
    launch_in_loop = False
    for m in re.finditer(r"\b(for|while)\s*\(", host):
        body_start = host.find("{", m.end())
        semi = host.find(";", m.end())
        seg_end = host.find("}", body_start) if body_start >= 0 else -1
        if body_start >= 0 and seg_end > 0 and launch_re.search(host[body_start:seg_end]):
            launch_in_loop = True
        elif semi >= 0 and launch_re.search(host[m.end():semi + 1]):
            launch_in_loop = True
    block = re.search(r"(?:threads|block_size|blockSize|THREADS|BLOCK_SIZE|threadsPerBlock|block)\w*\s*=\s*(\d+)", c)
    lits = re.findall(r"(?<![\w.])(\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?(?![fF\w])", dev)
    return {
        "lines": code.count("\n") + 1,
        "n_global_kernels": len(re.findall(r"__global__", c)),
        "step_loop_in_kernel": bool(re.search(r"for\s*\([^)]*steps", dev)),
        "launch_in_host_loop": launch_in_loop,
        "uses_shared_memory": "__shared__" in c,
        "uses_double_in_device": bool(re.search(r"\bdouble\b", dev)),
        "unsuffixed_float_literals_in_device": len(lits),
        "grid_stride_loop": bool(re.search(r"gridDim\.x\s*\*\s*blockDim\.x|blockDim\.x\s*\*\s*gridDim\.x", c)),
        "block_size": int(block.group(1)) if block else None,
        "bounds_check": bool(re.search(r"if\s*\(\s*\w+\s*(<|>=)\s*\w+", dev)),
        "uses_current_stream": "getCurrentCUDAStream" in c,
        "uses_restrict": "__restrict__" in c,
        "uses_fma_or_fast_math": bool(re.search(r"\b(fmaf|__fmaf_rn|__fmul_rn|__fdividef)\b", c)),
        "has_pybind_module": "PYBIND11_MODULE" in c,
        "has_main": bool(re.search(r"\bint\s+main\s*\(", c)),
        "signature_ok": bool(re.search(
            r"void\s+vdp_rk4\s*\(\s*(const\s+)?(torch|at)::Tensor\s*&?\s*\w+\s*,\s*(const\s+)?(torch|at)::Tensor\s*&?\s*\w+\s*,"
            r"\s*(const\s+)?(torch|at)::Tensor\s*&?\s*\w+\s*,\s*(const\s+)?int64_t\s+\w+\s*,\s*(const\s+)?double\s+\w+\s*\)", c)),
    }


def compile_subclass(log, code):
    t = log or ""
    if code and "PYBIND11_MODULE" in strip_comments(code):
        return "pybind_module_included"
    if code and re.search(r"\bint\s+main\s*\(", strip_comments(code)) and re.search(r"multiple definition|main", t):
        return "main_included"
    rules = [
        ("undeclared_identifier", r"is undefined|was not declared|undeclared identifier|not declared in this scope|has no member"),
        ("type_or_overload", r"no instance of overloaded|no matching function|cannot be used to initialize|"
                             r"cannot convert|argument of type .* is incompatible|no suitable conversion|invalid conversion|"
                             r"no suitable user-defined conversion|pointer-to-class type|expression must have|"
                             r"a value of type .* cannot be|incompatible with parameter|too few arguments|too many arguments"),
        ("redefinition", r"redefinition|has already been defined|multiple definition"),
        ("syntax", r"expected an? |expected '|syntax error|unrecognized token|missing closing"),
        ("missing_header", r"No such file or directory|cannot open source file"),
    ]
    for name, pat in rules:
        if re.search(pat, t):
            return name
    return "other"


def runtime_subclass(msg):
    t = (msg or "").lower()
    rules = [
        ("illegal_memory_access", "illegal memory access"),
        ("bad_launch_config", "invalid configuration argument"),
        ("too_many_resources", "too many resources requested"),
        ("misaligned_address", "misaligned address"),
        ("launch_failure", "unspecified launch failure"),
        ("invalid_argument", "invalid argument"),
        ("wrong_argument_types", "incompatible function arguments"),
    ]
    for name, needle in rules:
        if needle in t:
            return name
    if "expected" in t or "check failed" in t or "must be" in t:
        return "own_input_check_failed"
    return "other"


def classify(w, returncode, timed_out, code, extract_note, log_tail, base):
    """Turn what happened into (class, subclass). Pure function: unit-tested on CPU."""
    if code is None:
        return "no_code", ("cut_off_at_token_limit" if "unclosed" in extract_note or "cut" in extract_note
                           else extract_note.replace(" ", "_"))
    w = w or {}
    stage = w.get("stage", "starting")
    if timed_out:
        if stage in ("starting", "compiling"):
            return "compile_timeout", "-"
        if stage == "timing" and w.get("checks_passed"):
            return "correct", "too_slow_to_time"
        return "run_timeout", f"during_{stage}"
    if stage == "compile_failed":
        err = (w.get("error") or "") + "\n" + (log_tail or "")
        if "undefined symbol" in err:
            return "load_error", ("signature_mismatch" if not static_features(code).get("signature_ok")
                                  else "undefined_symbol")
        if re.search(r"Error building extension|error:|ninja: build stopped|nvcc", err, re.I):
            return "compile_error", compile_subclass(err, code)
        return "load_error", "other"
    if returncode is not None and returncode < 0:
        try:
            sig = signal.Signals(-returncode).name
        except ValueError:
            sig = f"signal_{-returncode}"
        return "crash", f"{sig}_during_{stage}"
    if stage.endswith("_error"):
        return "runtime_error", runtime_subclass(w.get("error", "") + "\n" + (log_tail or ""))
    if stage != "done":
        return "crash", f"exit_{returncode}_during_{stage}"
    main, edge = w.get("main") or {}, w.get("edge") or {}
    if not main.get("guards_intact", True) or not edge.get("guards_intact", True):
        return "wrong_result", "out_of_bounds_write"
    if not main.get("mu_unchanged", True) or not edge.get("mu_unchanged", True):
        return "wrong_result", "modifies_mu"
    if not main.get("finite", True):
        return "wrong_result", "nan_or_inf"
    if main.get("unchanged_from_input"):
        return "wrong_result", "did_not_update_x_v"
    if not main.get("match"):
        return "wrong_result", "mismatch_main"
    if not edge.get("match"):
        return "wrong_result", "fails_small_odd_case"
    t = w.get("timing") or {}
    sp = t.get("speedup_vs_hand")
    vc = t.get("speedup_vs_compile_est")
    if sp is None:
        return "correct", "not_timed"
    if vc is not None and vc < 1.0:
        return "correct", "slower_than_torch_compile"
    if sp < 1 - SAME_SPEED_BAND:
        return "correct", "between_compile_and_hand"
    if sp <= 1 + SAME_SPEED_BAND:
        return "correct", "about_same_as_hand"
    return "correct", "faster_than_hand"


def drive_mounted(mounts_text=None):
    """True if something that looks like Google Drive is mounted (Colab mounts it at /content/drive)."""
    if mounts_text is None:
        try:
            with open("/proc/mounts") as f:
                mounts_text = f.read()
        except OSError:
            mounts_text = ""
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and ("/content/drive" in parts[1] or "drivefs" in parts[2].lower()
                                or "drivefs" in parts[0].lower()):
            return True
    return False


def list_attempts(run, variants):
    out = []
    for v in variants:
        vdir = os.path.join(run, "attempts", v)
        if not os.path.isdir(vdir):
            continue
        for name in sorted(os.listdir(vdir)):
            d = os.path.join(vdir, name)
            if os.path.isfile(os.path.join(d, "response.txt")):
                out.append((v, name, d))
    return out


def tail(path, n_chars=6000):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            s = f.read()
        return s[-n_chars:]
    except OSError:
        return ""


def first_error_line(text):
    """The most useful error line: a compiler 'error:' line first, then anything with 'error'."""
    lines = (text or "").splitlines()
    for pat in (r"\berror\b.*:|: error|undefined symbol|multiple definition", r"[Ee]rror"):
        for line in lines:
            if re.search(pat, line) and "Traceback" not in line and "Error building extension" not in line:
                return _short_path(line.strip())[:200]
    for line in lines:
        if "Error building extension" in line:
            return line.strip()[:200]
    return ""


def _short_path(line):
    return re.sub(r"\S*/(cuda\.cu|main\.cpp)", r"\1", line)


# ======================= running one attempt in its own process =======================
def child_env():
    env = dict(os.environ)
    env.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")   # compile only for the T4: same for hand kernel and attempts
    env.setdefault("MAX_JOBS", "2")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_child(cmd, log_path, status_path, compile_timeout, run_timeout, poll=0.5):
    """Run cmd in its own process group. Two clocks: compile_timeout while the status file says
    starting/compiling, then run_timeout from the moment it leaves compiling.
    Returns (returncode, timed_out_bool, last_status_dict)."""
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env(),
                             start_new_session=True, cwd=HERE)
        t0 = time.monotonic()
        run_start = None
        timed_out = False
        while True:
            rc = p.poll()
            if rc is not None:
                break
            st = read_json(status_path) or {}
            stage = st.get("stage", "starting")
            now = time.monotonic()
            if stage in ("starting", "compiling"):
                if now - t0 > compile_timeout:
                    timed_out = True
            else:
                run_start = run_start or now
                if now - run_start > run_timeout:
                    timed_out = True
            if timed_out:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                break
            time.sleep(poll)
    return p.returncode, timed_out, read_json(status_path) or {}


def evaluate_attempt(run, variant, name, d, compile_timeout, run_timeout, keep_build=False):
    with open(os.path.join(d, "response.txt"), encoding="utf-8") as f:
        text = f.read()
    meta = read_json(os.path.join(d, "meta.json")) or {}
    code, how = extract_code(text)
    if code is None and meta.get("finished") is False:
        how = "cut off at token limit (" + how + ")"
    res = {"variant": variant, "attempt": name, "extracted": how, "new_tokens": meta.get("new_tokens"),
           "finished": meta.get("finished"), "eval_version": EVAL_VERSION}
    for f in ("worker.json", "log.txt", "kernel.cu"):
        try:
            os.remove(os.path.join(d, f))
        except OSError:
            pass
    shutil.rmtree(os.path.join(d, "build"), ignore_errors=True)
    if code is None:
        res["class"], res["subclass"] = classify(None, None, False, None, how, "", None)
        res["features"] = {}
        res["seconds"] = 0.0
        write_atomic(os.path.join(d, "result.json"), json.dumps(res, indent=2))
        return res
    write_atomic(os.path.join(d, "kernel.cu"), code)
    res["features"] = static_features(code)
    t0 = time.monotonic()
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", d, "--run", run]
    rc, timed_out, w = run_child(cmd, os.path.join(d, "log.txt"), os.path.join(d, "worker.json"),
                                 compile_timeout, run_timeout)
    log = tail(os.path.join(d, "log.txt"))
    res["seconds"] = round(time.monotonic() - t0, 1)
    res["returncode"] = rc
    res["timed_out"] = timed_out
    res["last_stage"] = w.get("stage")
    for k in ("compile_seconds", "main", "edge", "timing", "error"):
        if k in w:
            res[k] = w[k]
    res["class"], res["subclass"] = classify(w, rc, timed_out, code, how, log, None)
    if res["class"] in ("compile_error", "load_error", "runtime_error"):
        res["first_error_line"] = first_error_line(log + "\n" + (w.get("error") or ""))
    if not keep_build:
        shutil.rmtree(os.path.join(d, "build"), ignore_errors=True)
    write_atomic(os.path.join(d, "result.json"), json.dumps(res, indent=2))
    return res


# ======================= worker / baseline (these import torch; run on the GPU) =======================
def _save_status(path, info):
    write_atomic(path, json.dumps(info, indent=2, default=str))


def _short(e, n=600):
    return f"{type(e).__name__}: {str(e).strip()[:n]}"


def hand_sources(v3):
    """v3's hand-written kernel, with its function names changed (vdp_rk4 -> vdp_rk4_hand,
    vdp_rk4_kernel -> vdp_rk4_hand_kernel). The code is otherwise identical. Different names mean
    the hand kernel and an attempt loaded in the same process can never be mixed up."""
    cuda = v3.CUDA_SRC.replace("vdp_rk4_kernel", "vdp_rk4_hand_kernel").replace("void vdp_rk4(", "void vdp_rk4_hand(")
    cpp = v3.CPP_SRC.replace("void vdp_rk4(", "void vdp_rk4_hand(")
    assert cuda.count("vdp_rk4_hand(") == 1 and "vdp_rk4_hand(" in cpp and "void vdp_rk4(" not in cuda
    return cpp, cuda


def _hand_ext(run, v3):
    """Build once in the baseline step; later processes just load the cached build."""
    from torch.utils.cpp_extension import load_inline
    bdir = os.path.join(run, "baseline", "hand_build")
    os.makedirs(bdir, exist_ok=True)
    cpp, cuda = hand_sources(v3)
    ext = load_inline(name="vdp_rk4_hand_s2", cpp_sources=cpp, cuda_sources=cuda,
                      functions=["vdp_rk4_hand"], build_directory=bdir, verbose=False)
    return ext.vdp_rk4_hand


def _import_v3():
    sys.path.insert(0, HERE)
    import py_to_cuda_v3 as v3
    return v3


def _guarded(torch, src):
    """Copy src into the middle of a bigger buffer filled with GUARD_VAL. Returns (buffer, view)."""
    n = src.numel()
    buf = torch.full((n + 2 * GUARD,), GUARD_VAL, dtype=torch.float32, device="cuda")
    view = buf[GUARD:GUARD + n]
    view.copy_(src)
    return buf, view


def _guards_ok(torch, buf, n):
    return bool((buf[:GUARD] == GUARD_VAL).all().item()) and bool((buf[GUARD + n:] == GUARD_VAL).all().item())


def _check(torch, ext_fn, mu, x0, v0, xref, vref, steps, dt, tol):
    n = x0.numel()
    mb, mv = _guarded(torch, mu)
    xb, xv = _guarded(torch, x0)
    vb, vv = _guarded(torch, v0)
    ext_fn(mv, xv, vv, steps, dt)
    torch.cuda.synchronize()
    ex = (xv - xref).abs().max().item()
    ev = (vv - vref).abs().max().item()
    finite = bool(torch.isfinite(xv).all().item()) and bool(torch.isfinite(vv).all().item())
    return {
        "max_abs_err_x": ex, "max_abs_err_v": ev, "finite": finite,
        "match": bool(finite and ex < tol and ev < tol),
        "guards_intact": _guards_ok(torch, xb, n) and _guards_ok(torch, vb, n) and _guards_ok(torch, mb, n),
        "mu_unchanged": bool(torch.equal(mv, mu)),
        "unchanged_from_input": bool(torch.equal(xv, x0)) and bool(torch.equal(vv, v0)),
    }


def paired_timing(torch, fa, fb, warm_s=None, rounds=None, reps=None):
    """Time fa and fb against each other, robust to GPU clock changes.
    1) run both for warm_s seconds so the clock rises from idle;
    2) ROUNDS rounds, each timing fa and fb (median of REPS calls), order swapped every round;
    3) per-round ratio fa/fb. Returns medians of fa ms, fb ms and the ratio, and the ratio range."""
    warm_s = WARM_S if warm_s is None else warm_s
    rounds = ROUNDS if rounds is None else rounds
    reps = REPS if reps is None else reps

    def med_ms(f):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        return median(ts)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warm_s:
        fa()
        fb()
        torch.cuda.synchronize()
    a_ms, b_ms, ratio = [], [], []
    for r in range(rounds):
        if r % 2 == 0:
            ta, tb = med_ms(fa), med_ms(fb)
        else:
            tb, ta = med_ms(fb), med_ms(fa)
        a_ms.append(ta)
        b_ms.append(tb)
        ratio.append(ta / tb)
    return {"a_ms": median(a_ms), "b_ms": median(b_ms), "ratio": median(ratio),
            "ratio_min": min(ratio), "ratio_max": max(ratio)}


def worker_main(d, run):
    status = os.path.join(d, "worker.json")
    info = {"stage": "starting"}
    _save_status(status, info)
    import torch
    v3 = _import_v3()
    base = read_json(os.path.join(run, "baseline", "baselines.json"))
    ref = torch.load(os.path.join(run, "baseline", "ref.pt"))
    n, steps, dt = ref["n"], ref["steps"], ref["dt"]
    mu, x0, v0 = ref["mu"].cuda(), ref["x0"].cuda(), ref["v0"].cuda()
    xref, vref = ref["xref"].cuda(), ref["vref"].cuda()
    with open(os.path.join(d, "kernel.cu"), encoding="utf-8") as f:
        code = f.read()

    # 1. compile
    info["stage"] = "compiling"
    _save_status(status, info)
    from torch.utils.cpp_extension import load_inline
    bdir = os.path.join(d, "build")
    os.makedirs(bdir, exist_ok=True)
    tag = re.sub(r"\W", "_", os.path.basename(os.path.dirname(d)) + "_" + os.path.basename(d))
    name = f"s2_{tag}_{hashlib.sha1(code.encode()).hexdigest()[:8]}"
    t0 = time.perf_counter()
    try:
        ext = load_inline(name=name, cpp_sources=v3.CPP_SRC, cuda_sources=code, functions=["vdp_rk4"],
                          build_directory=bdir, verbose=True)
    except BaseException as e:      # noqa: BLE001  (SystemExit from a bad build counts too)
        info.update(stage="compile_failed", error=_short(e, 3000),
                    compile_seconds=round(time.perf_counter() - t0, 1))
        _save_status(status, info)
        return 0
    info["compile_seconds"] = round(time.perf_counter() - t0, 1)
    print(f"[worker] compiled and loaded in {info['compile_seconds']} s", flush=True)

    # 2. main test (the real problem size)
    info["stage"] = "test_main"
    _save_status(status, info)
    try:
        info["main"] = _check(torch, ext.vdp_rk4, mu, x0, v0, xref, vref, steps, dt, TOL)
    except Exception as e:
        info.update(stage="test_main_error", error=_short(e))
        _save_status(status, info)
        return 0
    print(f"[worker] main test: {info['main']}", flush=True)

    # 3. small odd case: N not a multiple of a block size, few steps, different dt
    info["stage"] = "test_edge"
    _save_status(status, info)
    try:
        g = torch.Generator(device="cpu").manual_seed(1)
        mu_e = (0.5 + 2.5 * torch.rand(EDGE_N, generator=g)).float().cuda()
        x_e = (torch.rand(EDGE_N, generator=g) * 2 - 1).float().cuda()
        v_e = (torch.rand(EDGE_N, generator=g) * 2 - 1).float().cuda()
        xr_e, vr_e = v3.rk4(mu_e, x_e, v_e, EDGE_STEPS, EDGE_DT)
        info["edge"] = _check(torch, ext.vdp_rk4, mu_e, x_e, v_e, xr_e, vr_e, EDGE_STEPS, EDGE_DT, EDGE_TOL)
    except Exception as e:
        info.update(stage="test_edge_error", error=_short(e))
        _save_status(status, info)
        return 0
    print(f"[worker] small odd case: {info['edge']}", flush=True)

    m, e = info["main"], info["edge"]
    info["checks_passed"] = bool(m["match"] and e["match"] and m["guards_intact"] and e["guards_intact"]
                                 and m["mu_unchanged"] and e["mu_unchanged"])
    # 4. timing, only for fully correct kernels
    if info["checks_passed"]:
        info["stage"] = "timing"
        _save_status(status, info)
        try:
            hand = _hand_ext(run, v3)        # cached build from the baseline step: loads in seconds

            def run_with(fn):
                def go():
                    x, v = x0.clone(), v0.clone()     # same as v3's run_cuda: input copies are timed too
                    fn(mu, x, v, steps, dt)
                return go
            gs0 = v3.gpu_state()
            p = paired_timing(torch, run_with(hand), run_with(ext.vdp_rk4))
            t = {"attempt_ms_median": p["b_ms"], "hand_ms": p["a_ms"], "speedup_vs_hand": p["ratio"],
                 "speedup_vs_hand_min": p["ratio_min"], "speedup_vs_hand_max": p["ratio_max"],
                 "gpu_state_start": gs0, "gpu_state_end": v3.gpu_state()}
            if base and base.get("compile_over_hand"):
                t["speedup_vs_compile_est"] = base["compile_over_hand"] * p["ratio"]
            info["timing"] = t
        except Exception as ex:
            info.update(stage="timing_error", error=_short(ex))
            _save_status(status, info)
            return 0
        print(f"[worker] timing: {info['timing']}", flush=True)
    info["stage"] = "done"
    _save_status(status, info)
    return 0


def baseline_main(run, compile_k):
    """Reference data, the hand kernel and the torch.compile baseline, all measured on this GPU."""
    import platform
    import torch
    v3 = _import_v3()
    assert torch.cuda.is_available(), "Needs a CUDA GPU (Colab: Runtime > Change runtime type > T4 GPU)"
    bdir = os.path.join(run, "baseline")
    os.makedirs(bdir, exist_ok=True)
    n, steps, dt = v3.N, v3.STEPS, v3.DT
    out = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0), "n": n, "steps": steps, "dt": dt,
           "gpu_state_start": v3.gpu_state()}
    print(out["gpu_state_start"], flush=True)
    # same inputs as py_to_cuda_v3.py (same seed, same order of random draws)
    torch.manual_seed(0)
    mu = (0.5 + 2.5 * torch.rand(n, device="cuda")).float()
    x0 = (torch.rand(n, device="cuda") * 2 - 1).float()
    v0 = torch.zeros(n, device="cuda")
    t0 = time.perf_counter()
    xref, vref = v3.rk4(mu, x0, v0, steps, dt)
    torch.cuda.synchronize()
    print(f"eager reference: {time.perf_counter() - t0:.1f} s", flush=True)
    torch.save({"mu": mu.cpu(), "x0": x0.cpu(), "v0": v0.cpu(), "xref": xref.cpu(), "vref": vref.cpu(),
                "n": n, "steps": steps, "dt": dt}, os.path.join(bdir, "ref.pt"))

    t0 = time.perf_counter()
    hand = _hand_ext(run, v3)
    print(f"hand kernel built/loaded: {time.perf_counter() - t0:.1f} s", flush=True)

    def run_hand():
        x, v = x0.clone(), v0.clone()
        hand(mu, x, v, steps, dt)
        return x, v
    fn = torch.compile(v3.make_chunk_fn(compile_k, "s2"), fullgraph=True, dynamic=False)

    def run_compile():
        return v3.run_chunks(fn, compile_k, mu, x0, v0, steps)
    t0 = time.perf_counter()
    run_compile()
    torch.cuda.synchronize()
    out["compile_first_call_s"] = round(time.perf_counter() - t0, 1)
    print(f"torch.compile ({compile_k} steps/call) first call: {out['compile_first_call_s']} s", flush=True)
    for label, f in (("hand", run_hand), ("compile", run_compile)):
        xm, vm = f()
        out[f"{label}_err_x"] = (xm - xref).abs().max().item()
        out[f"{label}_err_v"] = (vm - vref).abs().max().item()
    out["gpu_state_timing"] = v3.gpu_state()
    p = paired_timing(torch, run_compile, run_hand)
    out.update(compile_k=compile_k, compile_ms=p["a_ms"], hand_ms=p["b_ms"], compile_over_hand=p["ratio"],
               compile_over_hand_min=p["ratio_min"], compile_over_hand_max=p["ratio_max"],
               eval_version=EVAL_VERSION)
    out["gpu_state_end"] = v3.gpu_state()
    write_atomic(os.path.join(bdir, "baselines.json"), json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)
    ok = max(out["hand_err_x"], out["hand_err_v"]) < TOL and max(out["compile_err_x"], out["compile_err_v"]) < TOL
    return 0 if ok else 1


def prepare_main(run):
    """Start of every evaluation session: make sure the hand kernel is built for THIS runtime
    (a new Colab runtime has an empty /content and maybe a newer PyTorch), and still correct."""
    import torch
    v3 = _import_v3()
    t0 = time.perf_counter()
    hand = _hand_ext(run, v3)
    ref = torch.load(os.path.join(run, "baseline", "ref.pt"))
    mu, x, v = ref["mu"].cuda(), ref["x0"].cuda().clone(), ref["v0"].cuda().clone()
    hand(mu, x, v, ref["steps"], ref["dt"])
    torch.cuda.synchronize()
    err = max((x - ref["xref"].cuda()).abs().max().item(), (v - ref["vref"].cuda()).abs().max().item())
    info = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "hand_err": err,
            "seconds": round(time.perf_counter() - t0, 1)}
    write_atomic(os.path.join(run, "baseline", "session.json"), json.dumps(info, indent=2))
    print(f"hand kernel ready in {info['seconds']} s, max error vs reference {err:.2e}", flush=True)
    return 0 if err < TOL else 1


# ======================= summary (plain Python; tested on CPU) =======================
def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else f"{a}/0"


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def write_summary(run, variants):
    results = []
    for v, name, d in list_attempts(run, variants):
        r = read_json(os.path.join(d, "result.json"))
        if r and r.get("eval_version") == EVAL_VERSION:
            results.append(r)
    base = read_json(os.path.join(run, "baseline", "baselines.json")) or {}
    settings = read_json(os.path.join(run, "run_settings.json")) or {}
    L = ["# Stage 2 summary: LLM-written CUDA kernels", ""]
    L.append(f"Model: {settings.get('model', '?')} ({'4-bit' if settings.get('four_bit') else 'float16'}), "
             f"sampling {settings.get('sampling', '?')}, max new tokens {settings.get('max_new_tokens', '?')}.")
    if base:
        L.append(f"Baselines on {base.get('gpu')}, torch {base.get('torch')}: hand-written kernel "
                 f"{base.get('hand_ms', 0):.3f} ms, torch.compile ({base.get('compile_k')} steps/call) "
                 f"{base.get('compile_ms', 0):.3f} ms, ratio {base.get('compile_over_hand', 0):.2f} "
                 f"(range over {ROUNDS} rounds {base.get('compile_over_hand_min', 0):.2f}-"
                 f"{base.get('compile_over_hand_max', 0):.2f}; {base.get('steps')} steps, {base.get('n')} oscillators).")
    L.append("Counts only. Classes come from fixed rules on logs and checks; read the code before "
             "explaining any class. With a few dozen attempts per variant, small differences between "
             "variants can be chance.")
    L.append("")

    by_var = {v: [r for r in results if r["variant"] == v] for v in variants}
    by_var = {v: rs for v, rs in by_var.items() if rs}
    L += ["## Funnel", "", "| step | " + " | ".join(by_var) + " |", "|---" * (len(by_var) + 1) + "|"]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(pct(sum(1 for r in rs if f(r)), len(rs)) for rs in by_var.values()) + " |")
    compiled = lambda r: r["class"] not in ("no_code", "compile_error", "compile_timeout", "load_error")
    row("code found in answer", lambda r: r["class"] != "no_code")
    row("compiled and loaded", compiled)
    row("ran without error/crash/timeout", lambda r: r["class"] in ("wrong_result", "correct"))
    row("correct on main test", lambda r: (r.get("main") or {}).get("match") and r["class"] in ("wrong_result", "correct"))
    row("correct on all checks", lambda r: r["class"] == "correct")
    row("correct and faster than torch.compile (est.)",
        lambda r: r["class"] == "correct" and (r.get("timing") or {}).get("speedup_vs_compile_est", 0) >= 1)
    row("correct and at least as fast as hand kernel (within 5%)",
        lambda r: r["class"] == "correct" and (r.get("timing") or {}).get("speedup_vs_hand", 0) >= 1 - SAME_SPEED_BAND)
    L.append("")

    L += ["## Classes (each attempt counted once)", "", "| class | subclass | " + " | ".join(by_var) + " |",
          "|---|---" + "|---" * len(by_var) + "|"]
    keys = sorted({(r["class"], r.get("subclass", "-")) for r in results},
                  key=lambda k: (CLASSES.index(k[0]) if k[0] in CLASSES else 99, k[1]))
    for c, s in keys:
        L.append(f"| {c} | {s} | " + " | ".join(str(sum(1 for r in rs if r["class"] == c and r.get("subclass", "-") == s))
                                                for rs in by_var.values()) + " |")
    L.append("")
    L += ["## Failure groups (project plan's 4 groups)", "", "| group | " + " | ".join(by_var) + " |",
          "|---" * (len(by_var) + 1) + "|"]
    groups = ["no usable code", "compile error", "out-of-bounds / crash", "wrong math", "correct but slow"]

    def group_of(r):
        if r["class"] == "correct":
            return "correct but slow" if r.get("subclass") == "slower_than_torch_compile" else None
        if r["class"] == "wrong_result" and r.get("subclass") == "out_of_bounds_write":
            return "out-of-bounds / crash"
        return FAILURE_GROUPS.get(r["class"])
    for gname in groups:
        L.append(f"| {gname} | " + " | ".join(str(sum(1 for r in rs if group_of(r) == gname)) for rs in by_var.values()) + " |")
    L.append("")

    L += ["## Speed of correct kernels", "",
          "speedup vs hand = hand-kernel ms / attempt ms, measured in the same process (above 1 = attempt faster). "
          "vs torch.compile is an estimate: baseline compile/hand ratio x this attempt's ratio to the hand kernel.", ""]
    for v, rs in by_var.items():
        sp = [r["timing"]["speedup_vs_hand"] for r in rs if r["class"] == "correct" and r.get("timing")]
        if sp:
            L.append(f"- {v}: {len(sp)} timed; speedup vs hand min {min(sp):.2f}, median {median(sp):.2f}, "
                     f"max {max(sp):.2f}")
        else:
            L.append(f"- {v}: no correct kernels were timed")
    timed = [r for r in results if r["class"] == "correct" and r.get("timing")]
    if timed:
        best = max(timed, key=lambda r: r["timing"]["speedup_vs_hand"])
        t = best["timing"]
        L.append(f"- best: {best['variant']}/{best['attempt']}: {t['attempt_ms_median']:.3f} ms vs hand "
                 f"{t['hand_ms']:.3f} ms (speedup {t['speedup_vs_hand']:.2f}"
                 + (f", vs torch.compile est. {t['speedup_vs_compile_est']:.2f}" if "speedup_vs_compile_est" in t else "")
                 + ")")
    L.append("")

    feat_names = ["step_loop_in_kernel", "launch_in_host_loop", "uses_shared_memory", "uses_double_in_device",
                  "grid_stride_loop", "bounds_check", "uses_current_stream", "has_pybind_module", "signature_ok"]
    L += ["## Code features vs outcome (all variants; regex heuristics, not proof)", "",
          "| feature | attempts with it | of those correct | attempts without | of those correct |",
          "|---|---|---|---|---|"]
    coded = [r for r in results if r.get("features")]
    for fn_ in feat_names:
        yes = [r for r in coded if r["features"].get(fn_)]
        no = [r for r in coded if not r["features"].get(fn_)]
        L.append(f"| {fn_} | {len(yes)} | {sum(r['class'] == 'correct' for r in yes)} | {len(no)} | "
                 f"{sum(r['class'] == 'correct' for r in no)} |")
    L.append("")
    L += ["## Every attempt", "", "| attempt | class | subclass | compile s | max err x / v | speedup vs hand (round range) | first error |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        m = r.get("main") or {}
        err = (f"{m['max_abs_err_x']:.1e} / {m['max_abs_err_v']:.1e}" if "max_abs_err_x" in m else "")
        tm = r.get("timing") or {}
        sp = tm.get("speedup_vs_hand")
        if sp is not None and "speedup_vs_hand_min" in tm:
            sp_txt = f"{sp:.2f} ({tm['speedup_vs_hand_min']:.2f}-{tm['speedup_vs_hand_max']:.2f})"
        else:
            sp_txt = "" if sp is None else f"{sp:.2f}"
        L.append(f"| {r['variant']}/{r['attempt']} | {r['class']} | {r.get('subclass', '-')} | "
                 f"{r.get('compile_seconds', '')} | {err} | {sp_txt} | "
                 f"{(r.get('first_error_line') or '').replace('|', '/')[:120]} |")
    text = "\n".join(L) + "\n"
    write_atomic(os.path.join(run, "summary.md"), text)

    cols = ["variant", "attempt", "class", "subclass", "extracted", "new_tokens", "finished", "compile_seconds",
            "seconds", "max_abs_err_x", "max_abs_err_v", "attempt_ms_median", "hand_ms", "speedup_vs_hand",
            "speedup_vs_hand_min", "speedup_vs_hand_max", "speedup_vs_compile_est"] + ["f_" + k for k in feat_names + ["lines", "block_size",
                                                                      "unsuffixed_float_literals_in_device"]]
    tmp = os.path.join(run, "summary.csv.tmp")
    with open(tmp, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for r in results:
            m, t, fe = r.get("main") or {}, r.get("timing") or {}, r.get("features") or {}
            vals = {**{k: r.get(k) for k in cols}, **{k: m.get(k) for k in ("max_abs_err_x", "max_abs_err_v")},
                    **{k: t.get(k) for k in ("attempt_ms_median", "hand_ms", "speedup_vs_hand", "speedup_vs_hand_min",
                                             "speedup_vs_hand_max", "speedup_vs_compile_est")},
                    **{"f_" + k: fe.get(k) for k in feat_names + ["lines", "block_size",
                                                                  "unsuffixed_float_literals_in_device"]}}
            wr.writerow([vals.get(k) for k in cols])
    os.replace(tmp, os.path.join(run, "summary.csv"))
    return text


# ======================= main =======================
def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder made by stage2_generate.py (a copy on /content)")
    p.add_argument("--variants", default="base,hint")
    p.add_argument("--limit", type=int, default=None, help="evaluate at most this many new attempts, then stop")
    p.add_argument("--compile-timeout", type=float, default=300, help="seconds allowed for compiling one attempt")
    p.add_argument("--run-timeout", type=float, default=120, help="seconds allowed for testing+timing one attempt")
    p.add_argument("--compile-k", type=int, default=500, help="steps per call for the torch.compile baseline")
    p.add_argument("--redo", action="store_true", help="evaluate attempts again even if they have result.json")
    p.add_argument("--redo-baseline", action="store_true", help="measure the baselines again")
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.md / summary.csv")
    p.add_argument("--keep-build", action="store_true", help="keep each attempt's build folder (big)")
    p.add_argument("--allow-drive", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--baseline", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.variants = [s.strip() for s in a.variants.split(",") if s.strip()]
    return a


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    run = os.path.abspath(a.run)
    if a.worker:
        return worker_main(os.path.abspath(a.worker), run)
    if a.baseline:
        return baseline_main(run, a.compile_k)
    if a.prepare:
        return prepare_main(run)
    if not os.path.isdir(os.path.join(run, "attempts")):
        raise SystemExit(f"No attempts folder in {run}. Run stage2_generate.py first (and copy its folder here).")
    if a.summary_only:
        print(write_summary(run, a.variants))
        return 0
    if (drive_mounted() or "/content/drive" in run) and not a.allow_drive:
        raise SystemExit("Google Drive is mounted (or the run folder is on Drive). Generated code runs with full "
                         "file access, so evaluate a copy on /content with Drive unmounted:\n"
                         "  !rsync -a /content/drive/MyDrive/py2cuda_s2/ /content/s2/\n"
                         "  from google.colab import drive; drive.flush_and_unmount()")

    bjson = os.path.join(run, "baseline", "baselines.json")
    if a.redo_baseline or (read_json(bjson) or {}).get("eval_version") != EVAL_VERSION:
        print("=== Baselines: reference, hand-written kernel, torch.compile "
              f"({a.compile_k} steps/call). First compile can take several minutes. ===", flush=True)
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--baseline", "--run", run,
                             "--compile-k", str(a.compile_k)], env=child_env(), cwd=HERE).returncode
        if rc != 0 or not os.path.exists(bjson):
            raise SystemExit(f"Baseline step failed (exit code {rc}); see the output above.")
    base = read_json(bjson)
    rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--prepare", "--run", run],
                        env=child_env(), cwd=HERE).returncode
    sess = read_json(os.path.join(run, "baseline", "session.json")) or {}
    if rc != 0:
        raise SystemExit("The hand-written kernel failed to build or is wrong in this session; see above.")
    if sess.get("torch") != base.get("torch") or sess.get("gpu") != base.get("gpu"):
        print(f"WARNING: baselines were measured with torch {base.get('torch')} on {base.get('gpu')}, this session "
              f"has torch {sess.get('torch')} on {sess.get('gpu')}. Speed ratios to the hand kernel are still "
              f"measured fresh per attempt, but the torch.compile estimate uses the old ratio. "
              f"Add --redo-baseline to re-measure it.", flush=True)
    print(f"Baselines: hand {base['hand_ms']:.3f} ms, torch.compile ({base['compile_k']} steps/call) "
          f"{base['compile_ms']:.3f} ms, ratio {base['compile_over_hand']:.2f} "
          f"(per-round range {base['compile_over_hand_min']:.2f}-{base['compile_over_hand_max']:.2f})", flush=True)

    todo = [t for t in list_attempts(run, a.variants)
            if a.redo or (read_json(os.path.join(t[2], "result.json")) or {}).get("eval_version") != EVAL_VERSION]
    total = len(list_attempts(run, a.variants))
    print(f"{total} attempts found, {len(todo)} not evaluated yet (or evaluated by an older version of this script)"
          + (f"; doing {min(a.limit, len(todo))} now" if a.limit is not None else ""), flush=True)
    if a.limit is not None:
        todo = todo[:a.limit]
    t_all = time.monotonic()
    for i, (v, name, d) in enumerate(todo, 1):
        r = evaluate_attempt(run, v, name, d, a.compile_timeout, a.run_timeout, a.keep_build)
        extra = ""
        if r.get("timing"):
            extra = f"  {r['timing']['attempt_ms_median']:.3f} ms, speedup vs hand {r['timing']['speedup_vs_hand']:.2f}"
        elif r.get("main"):
            extra = f"  max err x {r['main']['max_abs_err_x']:.2e}, v {r['main']['max_abs_err_v']:.2e}"
        elif r.get("first_error_line"):
            extra = "  " + r["first_error_line"][:110]
        print(f"[{i}/{len(todo)}] {v}/{name}: {r['class']} / {r.get('subclass')}  ({r.get('seconds', 0)} s){extra}",
              flush=True)
    print(f"\nEvaluated {len(todo)} attempts in {time.monotonic() - t_all:.0f} s.\n", flush=True)
    print(write_summary(run, a.variants))
    return 0


if __name__ == "__main__":
    sys.exit(main())
