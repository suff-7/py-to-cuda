"""
Py-to-CUDA, Stage 2, step 1 of 2: ask an open code model to write the CUDA kernel, many times.

What it does
  - Loads a code model on the Colab T4 (default: Qwen2.5-Coder-7B-Instruct, 4-bit).
  - For each prompt variant ("base", and "hint" = base + one sentence about keeping state in
    registers), it samples N independent answers and saves every one, untouched:
        <out>/attempts/<variant>/<NNN>/response.txt   the model's full answer
        <out>/attempts/<variant>/<NNN>/meta.json      model, sampling settings, seed, tokens, time
        <out>/prompts/<variant>.txt                   the exact prompt text
  - Resumable: attempts that already have response.txt are skipped. Run it again with a bigger
    --n to add more attempts. Nothing is ever overwritten.
  - It never compiles or runs the generated code. That is stage2_evaluate.py's job.

Run on Colab (T4), in cells:
    !pip install -q -U bitsandbytes accelerate
    !python stage2_generate.py --out /content/drive/MyDrive/py2cuda_s2 --n 4      # pilot: 4 per variant
    !python stage2_generate.py --out /content/drive/MyDrive/py2cuda_s2 --n 40     # full: adds 36 more each

If the 7B model does not fit or is too slow, use the 3B model without 4-bit:
    !python stage2_generate.py --out ... --n 4 --model Qwen/Qwen2.5-Coder-3B-Instruct --no-4bit
(Keep one model for the whole run. Mixing models in one folder makes the comparison meaningless.)
"""
import argparse
import json
import os
import platform
import sys
import time

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
VARIANTS = ("base", "hint", "fixed", "sig", "sigreg")

# Sampling settings. These are the values Qwen publishes as defaults for Qwen2.5-Coder-Instruct.
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05)

# The PyTorch reference, copied word for word from py_to_cuda_v3.py (a CPU test checks they match).
REFERENCE_RK4 = '''def rk4(mu: torch.Tensor, x: torch.Tensor, v: torch.Tensor, steps: int, dt: float):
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
    return x, v'''

PROMPT_HEAD = """Write a CUDA kernel for PyTorch that does the same computation as the PyTorch function below, and make it as fast as possible on an NVIDIA T4 GPU.

The problem: N independent Van der Pol oscillators. Each one has its own parameter mu and follows
dx/dt = v and dv/dt = mu * (1 - x*x) * v - x.
They are integrated with the classic 4th-order Runge-Kutta method (RK4), with a fixed time step dt, for a given number of steps. All tensors are float32 on the GPU. The test uses N = 200000, steps = 2000 and dt = 0.005, but the code must work for any N, steps and dt.

Reference PyTorch code (this is the exact math to reproduce):
```python
""" + REFERENCE_RK4 + """
```

Requirements:
1. Write one CUDA source file. It will be compiled with torch.utils.cpp_extension.load_inline(cuda_sources=...). It must define this host function, with exactly this signature:
   void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt);
   It must update x and v in place: after the call, x and v hold the state after `steps` RK4 steps. It must not change mu.
2. mu, x and v are contiguous float32 CUDA tensors with the same number of elements.
3. Include the headers you need (for example <torch/extension.h>). Do not write PYBIND11_MODULE and do not write a main() function: the Python binding is generated automatically.
4. Correctness comes first: results must match the reference within 1e-2. Then speed.
"""

HINT = ("\nPerformance hint: each oscillator is independent. Keep each oscillator's state (x, v and mu) "
        "in registers for all the steps, instead of reading and writing global memory at every step.\n")

# "fixed" = base + the two interface fixes found in the failure analysis of the first 80 attempts
# (no array length in the kernel, double dt in the kernel). It adds no performance hint.
FIX = ("\nImplementation notes: the kernel cannot see tensor sizes, so compute N = x.numel() in the host "
       "function, pass N to the kernel as an argument, and make every thread check its index against N "
       "before it reads or writes. Convert dt to float in the host function and do all the arithmetic in "
       "the kernel in float (use float literals such as 0.5f), because the T4 is much slower at double "
       "precision.\n")

# "sig" = fixed + the exact kernel signature. It tests whether the "fixed" failures (N passed in place
# of steps, steps undefined, no N at all) come from leaving the kernel's parameter list to the model.
SIG = ("\nUse exactly this kernel signature:\n"
       "   __global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, float dt);\n"
       "and launch it from vdp_rk4 with N = x.numel(), the given steps, and dt converted to float.\n")

PROMPT_TAIL = "\nReply with only the complete source file in one ```cuda code block, with no explanation."


def build_prompt(variant):
    if variant == "base":
        return PROMPT_HEAD + PROMPT_TAIL
    if variant == "hint":
        return PROMPT_HEAD + HINT + PROMPT_TAIL
    if variant == "fixed":
        return PROMPT_HEAD + FIX + PROMPT_TAIL
    if variant == "sig":
        return PROMPT_HEAD + FIX + SIG + PROMPT_TAIL
    if variant == "sigreg":
        # sig + the same register hint as "hint": tests whether register state closes the gap to the hand kernel
        return PROMPT_HEAD + FIX + SIG + HINT + PROMPT_TAIL
    raise ValueError(f"unknown variant {variant!r} (choose from {VARIANTS})")


def attempt_dir(out, variant, idx):
    return os.path.join(out, "attempts", variant, f"{idx:03d}")


def missing_indices(out, variant, n):
    """Attempt numbers 0..n-1 that have no saved response yet (this is what makes the script resumable)."""
    return [i for i in range(n) if not os.path.exists(os.path.join(attempt_dir(out, variant, i), "response.txt"))]


def write_atomic(path, text):
    """Write to a temporary file, then rename. A crash mid-write never leaves a half file behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def count_new_tokens(row, eos_ids, pad_id):
    """Tokens the model produced, up to and including its first end-of-answer token.
    Returns (count, finished). finished=False means it hit --max-new-tokens (answer cut off)."""
    for i, t in enumerate(row):
        if t in eos_ids:
            return i + 1, True
    n = len(row)
    while n > 0 and pad_id is not None and row[n - 1] == pad_id and pad_id not in eos_ids:
        n -= 1
    return n, False


def versions():
    out = {"python": platform.python_version()}
    try:
        from importlib.metadata import version
        for pkg in ("torch", "transformers", "bitsandbytes", "accelerate"):
            try:
                out[pkg] = version(pkg)
            except Exception:
                out[pkg] = None
    except Exception:
        pass
    return out


def _version_tuple(v):
    parts = []
    for p in str(v).split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def load_model(model_id, four_bit):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    # Newer transformers call the dtype argument `dtype`; older ones call it `torch_dtype`.
    dtype_key = "dtype" if _version_tuple(transformers.__version__) >= (4, 56) else "torch_dtype"
    kwargs = {dtype_key: torch.float16, "device_map": {"": 0}}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


def generate_batch(tok, model, prompt, batch, max_new_tokens, seed):
    """Sample `batch` independent answers to one prompt. Returns [(text, new_tokens, finished)]."""
    import torch
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    eos_ids.discard(None)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos_ids), None)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, num_return_sequences=batch,
                             pad_token_id=pad_id, **SAMPLING)
    prompt_len = inputs["input_ids"].shape[1]
    results = []
    for row in out[:, prompt_len:].tolist():
        n_new, finished = count_new_tokens(row, eos_ids, pad_id)
        results.append((tok.decode(row[:n_new], skip_special_tokens=True), n_new, finished))
    return results, prompt_len


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="run folder (put it on Google Drive so a Colab disconnect loses nothing)")
    p.add_argument("--n", type=int, default=40, help="attempts per variant, in total (default 40). Existing ones are kept.")
    p.add_argument("--variants", default="base,hint", help="comma list from: base, hint, fixed, sig, sigreg (default base,hint)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--no-4bit", dest="four_bit", action="store_false", help="load in float16 instead of 4-bit")
    p.add_argument("--batch", type=int, default=4, help="answers sampled together in one generate() call")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1234, help="base seed; each batch uses a different seed derived from it")
    a = p.parse_args(argv)
    a.variants = [s.strip() for s in a.variants.split(",") if s.strip()]
    for v in a.variants:
        if v not in VARIANTS:
            p.error(f"unknown variant {v!r}; choose from {', '.join(VARIANTS)}")
    if a.n < 1 or a.batch < 1:
        p.error("--n and --batch must be at least 1")
    return a


def check_run_settings(out, settings):
    """One folder = one model and one set of sampling settings. Refuse to mix them."""
    path = os.path.join(out, "run_settings.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        keys = ("model", "four_bit", "max_new_tokens", "sampling")
        diff = {k: (old.get(k), settings.get(k)) for k in keys if old.get(k) != settings.get(k)}
        if diff:
            raise SystemExit(f"This folder was started with different settings {diff}. "
                             f"Use a new --out folder, or the same settings as before.")
    else:
        write_atomic(path, json.dumps(settings, indent=2))


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    settings = {"model": a.model, "four_bit": a.four_bit, "max_new_tokens": a.max_new_tokens,
                "sampling": SAMPLING}
    os.makedirs(a.out, exist_ok=True)
    check_run_settings(a.out, settings)
    for v in a.variants:
        write_atomic(os.path.join(a.out, "prompts", f"{v}.txt"), build_prompt(v))

    todo = {v: missing_indices(a.out, v, a.n) for v in a.variants}
    for v in a.variants:
        print(f"{v}: {a.n - len(todo[v])} of {a.n} already saved, {len(todo[v])} to generate", flush=True)
    if not any(todo.values()):
        print("Nothing to do.")
        return 0

    t0 = time.perf_counter()
    import torch
    assert torch.cuda.is_available(), "Needs a GPU (Colab: Runtime > Change runtime type > T4 GPU)"
    print(f"GPU {torch.cuda.get_device_name(0)} | versions {versions()}", flush=True)
    print(f"loading {a.model} ({'4-bit' if a.four_bit else 'float16'}) ...", flush=True)
    tok, model = load_model(a.model, a.four_bit)
    print(f"model loaded in {time.perf_counter() - t0:.1f} s, "
          f"GPU memory allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)

    total_tokens, total_secs, done = 0, 0.0, 0
    # Alternate variants batch by batch, so a stop halfway leaves both variants with similar counts.
    while any(todo.values()):
        for v in a.variants:
            if not todo[v]:
                continue
            idxs, todo[v] = todo[v][:a.batch], todo[v][a.batch:]
            seed = a.seed + (VARIANTS.index(v) * 100_000) + idxs[0]
            tb = time.perf_counter()
            results, prompt_len = generate_batch(tok, model, build_prompt(v), len(idxs), a.max_new_tokens, seed)
            secs = time.perf_counter() - tb
            batch_tokens = sum(r[1] for r in results)
            total_tokens += batch_tokens
            total_secs += secs
            for idx, (text, n_new, finished) in zip(idxs, results):
                d = attempt_dir(a.out, v, idx)
                meta = {"variant": v, "index": idx, "model": a.model, "four_bit": a.four_bit,
                        "sampling": SAMPLING, "max_new_tokens": a.max_new_tokens, "batch_seed": seed,
                        "batch_indices": idxs, "prompt_tokens": prompt_len, "new_tokens": n_new,
                        "finished": finished, "batch_seconds": round(secs, 2), "versions": versions(),
                        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                write_atomic(os.path.join(d, "meta.json"), json.dumps(meta, indent=2))
                write_atomic(os.path.join(d, "response.txt"), text)   # written last = "attempt complete"
                done += 1
            cut = sum(1 for r in results if not r[2])
            print(f"{v} attempts {idxs[0]:03d}-{idxs[-1]:03d}: {secs:.1f} s, {batch_tokens} new tokens "
                  f"({batch_tokens / secs:.1f} tok/s), cut off at max tokens: {cut}", flush=True)
    print(f"\nGenerated {done} attempts in {total_secs:.1f} s of generation "
          f"({total_tokens / max(total_secs, 1e-9):.1f} tok/s overall). "
          f"Total time incl. loading {time.perf_counter() - t0:.1f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
