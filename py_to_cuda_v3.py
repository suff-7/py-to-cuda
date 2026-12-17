"""
Py-to-CUDA v3: same Van der Pol RK4 problem as v1/v2, with a fairer torch.compile baseline.

New in v3 (everything from v2 is kept):
  - torch.compile with mode="reduce-overhead" (CUDA graphs), next to the default mode
  - a sweep of steps per call: 20, 100, 500 for BOTH modes (plus 1 step/call as before)
  - safe handling of CUDA-graph output buffers: copy ("clone") the outputs after every call.
    (Run 1 also tried cudagraph_mark_step_begin() instead of copies. On Colab, PyTorch raised
    "accessing tensor output of CUDAGraphs that has been overwritten" for every such row,
    so that option was removed.)
  - GPU clock, temperature and power printed at each section, to spot clock drops (throttling)
  - a new "result survives the next call" check for every method
  - first-call time per method (this is where compiling and CUDA-graph recording happen)
  - min / median / max of 10 timed runs (v2: median of 5)
  - profiler also counts CUDA graph launches, so you can see that CUDA graphs were really used

Run on Google Colab (Runtime > Change runtime type > T4 GPU), in a cell:
    !python py_to_cuda_v3.py
If the 500-steps-per-call compile is too slow, skip it:
    !python py_to_cuda_v3.py --ks 20,100

Only quote numbers this script actually printed.
"""
import argparse
import platform
import sys
import time

import torch
import torch._dynamo
from torch.profiler import profile, ProfilerActivity

# ---------------- settings (same problem as v1/v2) ----------------
N, STEPS, DT = 200_000, 2000, 0.005
DEFAULT_KS = (20, 100, 500)   # steps per call for the torch.compile sweep
PROFILE_STEPS = 500           # profiler run length; must be divisible by every k (v2 used 100)
TOL = 1e-2                    # pass/fail tolerance, same as v1/v2
WARMUPS, REPS = 3, 10         # timing: 3 untimed runs, then 10 timed runs

# ---------------- hand-written CUDA kernel (unchanged from v2) ----------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ void f(float x, float v, float mu, float &dx, float &dv) {
    dx = v;
    dv = mu * (1.0f - x * x) * v - x;
}

// One thread = one oscillator. Load once, do all steps in registers, store once.
__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int n, int steps, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float m = mu[i], xi = x[i], vi = v[i];
    for (int s = 0; s < steps; ++s) {
        float k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;
        f(xi, vi, m, k1x, k1v);
        f(xi + 0.5f * dt * k1x, vi + 0.5f * dt * k1v, m, k2x, k2v);
        f(xi + 0.5f * dt * k2x, vi + 0.5f * dt * k2v, m, k3x, k3v);
        f(xi + dt * k3x, vi + dt * k3v, m, k4x, k4v);
        xi += dt / 6.0f * (k1x + 2.0f * k2x + 2.0f * k3x + k4x);
        vi += dt / 6.0f * (k1v + 2.0f * k2v + 2.0f * k3v + k4v);
    }
    x[i] = xi;
    v[i] = vi;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    TORCH_CHECK(mu.is_cuda() && x.is_cuda() && v.is_cuda(), "inputs must be on the GPU");
    TORCH_CHECK(mu.scalar_type() == torch::kFloat32 && x.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(mu.is_contiguous() && x.is_contiguous() && v.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(mu.numel() == x.numel() && v.numel() == x.numel(), "mu, x, v must have the same size");

    int n = x.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    vdp_rk4_kernel<<<blocks, threads, 0, stream>>>(mu.data_ptr<float>(), x.data_ptr<float>(),
                                                   v.data_ptr<float>(), n, (int)steps, (float)dt);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
CPP_SRC = "void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt);"


def build_ext():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="vdp_rk4_ext_v3", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                       functions=["vdp_rk4"], verbose=False)


# ---------------- PyTorch version (same math as v1/v2) ----------------
def rk4(mu: torch.Tensor, x: torch.Tensor, v: torch.Tensor, steps: int, dt: float):
    for _ in range(steps):
        k1x = v
        k1v = mu * (1 - x * x) * v - x
        x2 = x + 0.5 * dt * k1x
        v2 = v + 0.5 * dt * k1v
        k2x = v2
        k2v = mu * (1 - x2 * x2) * v2 - x2
        x3 = x + 0.5 * dt * k2x
        v3 = v + 0.5 * dt * k2v
        k3x = v3
        k3v = mu * (1 - x3 * x3) * v3 - x3
        x4 = x + dt * k3x
        v4 = v + dt * k3v
        k4x = v4
        k4v = mu * (1 - x4 * x4) * v4 - x4
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return x, v


def make_chunk_fn(k, tag):
    """Return a NEW Python function that does k RK4 steps.

    Why not one shared function: torch.compile keeps its cache on the function's code.
    With 8 compiled versions sharing one function, they would share one cache, which has a
    size limit (8 by default). Past it, PyTorch quietly falls back to slow uncompiled code.
    Building a separate small function per version keeps every cache separate.
    """
    name = f"chunk_{tag}_{k}"
    src = f"def {name}(mu, x, v):\n    return rk4(mu, x, v, {int(k)}, DT)\n"
    namespace = {"rk4": rk4, "DT": DT}
    exec(compile(src, __file__, "exec"), namespace)
    return namespace[name]


def run_chunks(fn, k, mu, x, v, steps, guard="none"):
    """Do `steps` RK4 steps by calling fn (which does k steps) steps/k times.

    guard says how to protect results when fn uses CUDA graphs:
      "none"  : default torch.compile. Outputs are ordinary tensors, nothing to protect.
      "clone" : CUDA graphs. A graph's outputs live in memory the graph owns, and its next replay
                writes over them. So copy the outputs after every call, before the next call.
                (Tested on Colab, run 1: marking a new step instead of copying makes PyTorch raise
                "accessing tensor output of CUDAGraphs that has been overwritten".)
    """
    if steps % k != 0:
        raise ValueError(f"{steps} steps is not divisible by {k} steps per call")
    for _ in range(steps // k):
        x, v = fn(mu, x, v)
        if guard == "clone":
            x, v = x.clone(), v.clone()
    return x, v


def check_ks(ks, steps=STEPS, profile_steps=PROFILE_STEPS):
    """Every steps-per-call value must divide both the full run and the profiler run."""
    bad = [k for k in ks if k <= 0 or steps % k or profile_steps % k]
    if bad:
        raise ValueError(f"steps per call {bad} must divide both {steps} and {profile_steps}")
    return list(ks)


def result_survives_next_call(run, steps, x0, v0, x_other, v_other):
    """Run once, keep the result, run again with a DIFFERENT start, check the kept result
    did not change. With CUDA graphs, a result left in graph-owned memory would be overwritten."""
    xa, va = run(steps, x0, v0)
    xa_copy, va_copy = xa.clone(), va.clone()
    run(steps, x_other, v_other)
    return bool(torch.equal(xa, xa_copy)) and bool(torch.equal(va, va_copy))


# ---------------- helpers ----------------
def gpu_state():
    """One line with the GPU's current SM clock, temperature, power and throttle flags (from nvidia-smi).
    A T4 can lower its clock when hot or at its power limit, which slows whatever runs at that time."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,"
             "clocks_throttle_reasons.active", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        return f"GPU now: SM clock, max SM clock, temp, power, throttle flags = {out}"
    except Exception as e:
        return f"GPU now: unavailable ({short_err(e)})"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_ms(fn, warmups=WARMUPS, reps=REPS):
    """Wall time in ms: returns (median, min, max). Warm-ups are not timed; they also cover
    torch.jit.script's 2 optimizing runs and CUDA-graph warm-up and recording."""
    for _ in range(warmups):
        fn()
    sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2], times[0], times[-1]


def gpu_kernel_stats(fn):
    """Run fn once under torch.profiler.
    Returns (GPU kernels, CUDA graph launches, GPU busy ms, top 3 kernels)."""
    from torch.autograd import DeviceType
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        sync()
    count, graphs, busy_us, rows = 0, 0, 0.0, []
    for e in prof.key_averages():
        if e.device_type != DeviceType.CUDA:
            if "cudaGraphLaunch" in e.key:      # CPU-side call that replays a whole CUDA graph
                graphs += e.count
            continue
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = e.self_cuda_time_total
        count += e.count
        busy_us += t
        rows.append((t, e.count, e.key))
    rows.sort(reverse=True)
    return count, graphs, busy_us / 1000, rows[:3]


def cudagraph_skips():
    """How many times inductor decided NOT to use CUDA graphs (None if this PyTorch doesn't count it)."""
    try:
        from torch._dynamo.utils import counters
        return counters["inductor"].get("cudagraph_skips", 0)
    except Exception:
        return None


def short_err(e):
    msg = str(e).strip().splitlines()
    return f"{type(e).__name__}: {msg[0][:160] if msg else ''}"


# ---------------- main ----------------
def main(ks, do_profile=True):
    assert torch.cuda.is_available(), "Needs a CUDA GPU (Colab: Runtime > Change runtime type > T4 GPU)"
    t_start = time.perf_counter()
    dev = "cuda"
    print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | Python {platform.python_version()} | "
          f"GPU {torch.cuda.get_device_name(0)}")
    print(f"steps per call swept: {ks}")

    torch.manual_seed(0)
    mu = (0.5 + 2.5 * torch.rand(N, device=dev)).float()
    x0 = (torch.rand(N, device=dev) * 2 - 1).float()
    v0 = torch.zeros(N, device=dev)
    x_other = (torch.rand(N, device=dev) * 2 - 1).float()     # second start, for the "survives" check
    v_other = (torch.rand(N, device=dev) * 2 - 1).float()

    # For CUDA graphs: mu never changes, so we tell PyTorch its memory address is fixed.
    # Otherwise every CUDA-graph call would copy mu (800 KB) into the graph's own input buffer.
    # x and v DO change every call, so they still get copied in; that cost is part of the result.
    mu_ro = mu.clone()
    try:
        torch._dynamo.mark_static_address(mu_ro)
        print("mu marked as a fixed-address input for the CUDA-graph versions")
    except Exception as e:
        print(f"note: could not mark mu as fixed-address ({short_err(e)}); CUDA-graph versions will copy it each call")

    # ---- build every method; first call = compile / CUDA-graph recording ----
    print("\n=== 0. Build and first call (first call includes compiling; slow is expected) ===", flush=True)
    print(gpu_state(), flush=True)
    ext = build_ext()
    rk4_jit = torch.jit.script(rk4)

    def run_cuda(steps, x_init, v_init):
        x, v = x_init.clone(), v_init.clone()   # kernel works in place, so copy inputs first (counted in timing)
        ext.vdp_rk4(mu, x, v, steps, DT)
        return x, v

    def compiled(k, guard, mu_in, fn):
        return lambda steps, x_init, v_init: run_chunks(fn, k, mu_in, x_init, v_init, steps, guard)

    methods = {
        "PyTorch eager": lambda s, x, v: rk4(mu, x, v, s, DT),
        "torch.jit.script": lambda s, x, v: rk4_jit(mu, x, v, s, DT),
    }
    # (name, k, mode, guard). Rows with the same (k, mode) share one compiled function.
    variants = [("compile default, 1 step/call", 1, "default", "none")]
    variants += [(f"compile default, {k} steps/call", k, "default", "none") for k in ks]
    variants += [(f"compile CUDA graphs, {k} steps/call, clone", k, "reduce-overhead", "clone") for k in ks]
    compiled_fns = {}
    for name, k, mode, guard in variants:
        key = (k, mode)
        if key not in compiled_fns:
            tag = "default" if mode == "default" else "ro"
            compiled_fns[key] = torch.compile(make_chunk_fn(k, tag), mode=mode, fullgraph=True, dynamic=False)
        methods[name] = compiled(k, guard, mu if mode == "default" else mu_ro, compiled_fns[key])
    methods["hand-written CUDA"] = run_cuda

    failed = {}
    print(f"{'method':<48}{'first call (s)':>16}")
    for name in list(methods):
        try:
            t0 = time.perf_counter()
            methods[name](STEPS, x0, v0)
            sync()
            print(f"{name:<48}{time.perf_counter() - t0:>16.1f}", flush=True)
        except Exception as e:
            failed[name] = short_err(e)
            del methods[name]
            print(f"{name:<48}{'FAILED':>16}   {failed[name]}", flush=True)
    print("(For rows sharing a compiled function, the compile time shows on the first of them.)")
    print(f"inductor cudagraph_skips counter: {cudagraph_skips()}  (0 = CUDA graphs were not skipped)")

    # ---- 1. correctness ----
    print("\n=== 1. Correctness (vs PyTorch eager, all steps) ===", flush=True)
    print(gpu_state(), flush=True)
    xe, ve = methods["PyTorch eager"](STEPS, x0, v0)
    all_ok = True
    print(f"{'method':<48}{'max|dx|':>10}{'max|dv|':>10}{'match':>7}{'survives next call':>20}")
    for name in list(methods):
        if name == "PyTorch eager":
            continue
        fn = methods[name]
        try:
            fn(STEPS, x0, v0)                   # extra call: lets jit / compile finish optimizing first
            xm, vm = fn(STEPS, x0, v0)
            ex = (xe - xm).abs().max().item()
            ev = (ve - vm).abs().max().item()
            ok = ex < TOL and ev < TOL
            survives = result_survives_next_call(fn, STEPS, x0, v0, x_other, v_other)
            all_ok &= ok and survives
            print(f"{name:<48}{ex:>10.2e}{ev:>10.2e}{'PASS' if ok else 'FAIL':>7}"
                  f"{'PASS' if survives else 'FAIL':>20}", flush=True)
        except Exception as e:
            all_ok = False
            failed[name] = short_err(e)
            del methods[name]
            print(f"{name:<48}FAILED   {failed[name]}", flush=True)

    # ---- 2. timing ----
    print(f"\n=== 2. Timing: {N} trajectories, {STEPS} steps, float32, wall time in ms, "
          f"{REPS} timed runs after {WARMUPS} warm-ups ===", flush=True)
    print(gpu_state(), flush=True)
    t = {}
    for name in list(methods):
        try:
            t[name] = time_ms(lambda fn=methods[name]: fn(STEPS, x0, v0))
        except Exception as e:
            failed[name] = short_err(e)
            print(f"{name:<48}FAILED   {failed[name]}", flush=True)
    if "hand-written CUDA" not in t:
        sys.exit("hand-written CUDA kernel failed, so there is nothing to compare against; see errors above")
    tc = t["hand-written CUDA"][0]
    print(f"{'method':<48}{'median':>10}{'min':>10}{'max':>10}{'CUDA x faster (median)':>25}")
    for name, (med, lo, hi) in t.items():
        print(f"{name:<48}{med:>10.3f}{lo:>10.3f}{hi:>10.3f}{med / tc:>24.2f}x")

    # ---- 3. profiler ----
    tops = {}
    if do_profile:
        print(f"\n=== 3. Profiler ({PROFILE_STEPS} steps per method) ===", flush=True)
        print(gpu_state(), flush=True)
        print(f"{'method':<48}{'GPU kernels':>12}{'kernels/step':>13}{'graph launches':>15}"
              f"{'GPU busy ms':>12}{'wall ms':>10}{'GPU busy %':>11}")
        for name in t:
            fn = methods[name]
            try:
                wall = time_ms(lambda fn=fn: fn(PROFILE_STEPS, x0, v0))[0]
                count, graphs, busy, top = gpu_kernel_stats(lambda fn=fn: fn(PROFILE_STEPS, x0, v0))
                tops[name] = top
                print(f"{name:<48}{count:>12d}{count / PROFILE_STEPS:>13.2f}{graphs:>15d}"
                      f"{busy:>12.3f}{wall:>10.3f}{100 * busy / wall:>10.0f}%", flush=True)
            except Exception as e:
                print(f"{name:<48}PROFILER FAILED   {short_err(e)}", flush=True)
        print("\nTop 3 GPU kernels per method (by GPU time):")
        for name, top in tops.items():
            print(f"  {name}")
            for us, cnt, key in top:
                print(f"     {us / 1000:8.3f} ms  x{cnt:<6d} {key[:70]}")
        print("\nHow to read section 3:")
        print("  kernels/step   : GPU kernels per time step (input copies included).")
        print("  graph launches : CUDA graph replays. 0 for non-graph methods. If a CUDA-graph row shows 0 here,")
        print("                   CUDA graphs were NOT actually used for it.")
        print("  GPU busy %     : share of wall time the GPU was running kernels. Low = waiting on the CPU.")

    # ---- summary (measured in this run) ----
    print("\n=== 4. Summary of this run (medians) ===")
    print(gpu_state(), flush=True)
    def best(prefix):
        rows = [(v[0], n) for n, v in t.items() if n.startswith(prefix)]
        return min(rows) if rows else None
    for label, prefix in [("best torch.compile default", "compile default"),
                          ("best torch.compile CUDA graphs", "compile CUDA graphs")]:
        b = best(prefix)
        if b:
            print(f"{label:<34}{b[0]:>9.3f} ms  ({b[1]})  -> hand-written CUDA is {b[0] / tc:.2f}x faster")
    print(f"{'hand-written CUDA':<34}{tc:>9.3f} ms")
    if failed:
        print("\nMethods that failed (not in the tables above):")
        for name, err in failed.items():
            print(f"  {name}: {err}")
    print(f"\nAll correctness checks passed: {all_ok and not failed}")
    print(f"Total script time: {time.perf_counter() - t_start:.0f} s")


# ---------------- optional: Nsight Compute mode (unchanged from v2) ----------------
# Usage in Colab (one method per run):
#   !/usr/local/cuda/bin/ncu --profile-from-start off \
#      --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed \
#      python py_to_cuda_v3.py --ncu cuda
# Replace the last word with: jit   or   compile   (compile = default mode, 20 steps/call)
def ncu_main(which):
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    mu = (0.5 + 2.5 * torch.rand(N, device="cuda")).float()
    x0 = (torch.rand(N, device="cuda") * 2 - 1).float()
    v0 = torch.zeros(N, device="cuda")
    k = 20
    if which == "cuda":
        ext = build_ext()
        steps = STEPS
        fn = lambda: ext.vdp_rk4(mu, x0.clone(), v0.clone(), steps, DT)
    elif which == "jit":
        rk4_jit = torch.jit.script(rk4)
        steps = k
        fn = lambda: rk4_jit(mu, x0, v0, steps, DT)
    else:
        compiled_k = torch.compile(make_chunk_fn(k, "ncu"), fullgraph=True, dynamic=False)
        steps = k
        fn = lambda: run_chunks(compiled_k, k, mu, x0, v0, steps)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print(f"ncu run done: method={which}, steps={steps}")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Py-to-CUDA v3 benchmark")
    p.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)),
                   help="comma-separated steps per call for the torch.compile sweep (default 20,100,500)")
    p.add_argument("--skip-profile", action="store_true", help="skip section 3 (profiler)")
    p.add_argument("--ncu", choices=["cuda", "jit", "compile"], help="Nsight Compute mode (see bottom of file)")
    a = p.parse_args(argv)
    a.ks = check_ks([int(s) for s in a.ks.split(",") if s.strip()])
    return a


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    if args.ncu:
        ncu_main(args.ncu)
    else:
        main(args.ks, do_profile=not args.skip_profile)
