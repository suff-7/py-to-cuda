# Py-to-CUDA: a hand-written CUDA kernel for a PyTorch ODE solver, and how well an LLM can write one

I take a PyTorch ODE solver, rewrite it as a hand-written CUDA kernel, and measure how much faster it gets and why. Then I test whether an open code model can write the same kernel, and classify every way it fails.

**Results (NVIDIA Tesla T4, free Google Colab):**
- **Hand kernel vs the best `torch.compile` setting I found: 1.29x-1.35x faster** (3 runs, `py_to_cuda_v3.py`). Against `torch.jit.script` it is 5.43x-5.68x faster. My first version reported "about 3x vs torch.compile"; that was against a weak 20-steps-per-call setup, and tuning the baseline cut the gap to about 1.3x.
- **LLM-written kernels (Qwen2.5-Coder-7B-Instruct, 4-bit, 40 attempts per prompt, 4 prompts):** with the original prompts, 21 and 14 of 40 were correct and none reached `torch.compile` speed. Reading every kernel showed that most failures came from the interface, not the math: the kernel was never told the array length, and `double dt` silently forced double-precision math (the T4 runs double at a small fraction of float speed). Fixing those two made 17 of 40 kernels run on par with `torch.compile` but left correctness at 18 of 40, because the model then dropped the step count. **Giving the exact kernel signature raised correct kernels to 35 of 40, all on par with `torch.compile`**, and one of them tied my hand kernel.

## Problem

N independent Van der Pol oscillators, each with its own damping `mu`:

```
x' = v
v' = mu * (1 - x^2) * v - x
```

Fixed-step 4th-order Runge-Kutta (RK4). With `mu` in [0.5, 3] the problem is non-stiff.

| Setting | Value |
|---|---|
| Trajectories (N) | 200,000 |
| Steps | 2,000 |
| dt | 0.005 |
| Precision | float32 |
| `mu` | uniform in [0.5, 3] |
| `x0` | uniform in [-1, 1] |
| `v0` | 0 |

## Part 1: hand kernel vs PyTorch baselines (`py_to_cuda_v3.py`)

### Implementations
1. **PyTorch eager**: a Python loop over 2,000 steps, about 46 small GPU operations per step.
2. **`torch.jit.script`**: the same math fused into one kernel per step.
3. **`torch.compile`, default mode**, with 1, 20, 100 or 500 RK4 steps compiled into one call.
4. **`torch.compile`, `mode="reduce-overhead"`** (CUDA graphs), with 20, 100 or 500 steps per call. Outputs are cloned, because a CUDA graph reuses its output buffers on the next call.
5. **Hand-written CUDA kernel** (`load_inline`): one thread per trajectory, 256 threads per block. Each thread reads `x`, `v`, `mu` once, runs all 2,000 steps in registers, and writes back once.

### Timing (median of 10 timed runs after 3 warm-ups, ms; Tesla T4, 3 separate runs)

| Method | Run 1 | Run 2 | Run 3 | Hand kernel faster by |
|---|---|---|---|---|
| PyTorch eager | 961.856 | 910.255 | 922.987 | 245x-248x |
| `torch.jit.script` | 21.120 | 20.212 | 21.184 | 5.43x-5.68x |
| compile default, 20 steps/call | 11.343 | 10.961 | 14.541 | 2.92x-3.90x |
| compile default, 100 steps/call | 8.779 | 8.396 | 8.828 | 2.26x-2.37x |
| compile default, 500 steps/call | 5.048 | 4.782 | 5.094 | 1.29x-1.37x |
| compile CUDA graphs, 20 steps/call | 26.688 | 24.814 | 32.074 | 6.68x-8.60x |
| compile CUDA graphs, 100 steps/call | 5.723 | 5.223 | 5.300 | 1.41x-1.47x |
| compile CUDA graphs, 500 steps/call | 5.323 | 4.919 | 5.052 | 1.32x-1.37x |
| **Hand-written CUDA** | **3.888** | **3.716** | **3.728** | 1.00x |

Best `torch.compile` per run: default 500 (1.30x), default 500 (1.29x), CUDA graphs 500 (1.35x). The 1-step-per-call rows were too noisy to report (184-287 ms).

The Part 2 sessions timed the hand kernel against `torch.compile` (default, 500 steps/call) again with alternating paired runs and got 1.20x and 1.23x. So the hand kernel's lead is about 1.2x-1.35x depending on the Colab session.

### Correctness
All methods match eager within 1e-2. Max |dx| / |dv| after 2,000 steps: `torch.jit.script` 4.11e-05 / 1.88e-04, all `torch.compile` 4.12e-05 / 1.85e-04, hand kernel 6.38e-05 / 2.41e-04. The differences come from float32 rounding in a different order.

### Profiling (`torch.profiler`, 500 steps)
| Method | GPU kernels per 500 steps | GPU busy % (3 runs) |
|---|---|---|
| PyTorch eager | 23,000 | |
| `torch.jit.script` | 500 | |
| compile default, 500 steps/call | 56 | 90 / 87 / 86 |
| compile CUDA graphs, 20 steps/call | 150 (25 graph launches) | 32 / 28 / 25 |
| compile CUDA graphs, 500 steps/call | 59 (1 graph launch) | |
| Hand-written CUDA | 3 (1 kernel + 2 input copies) | 95 / 95 / 93 |

### Memory traffic (Nsight Compute, from the earlier v2 runs; the kernel is unchanged)
| | `torch.jit.script`, per step | Hand kernel, whole run |
|---|---|---|
| L2 traffic | 4.05 MB | 4.37 MB |
| SM throughput | ~70% | 97.5% |

The hand kernel moves about as much data in the whole run as `torch.jit.script` moves in one step, roughly the cost of reading `mu`, `x`, `v` once and writing `x`, `v` once. At 97.5% SM throughput it is limited by arithmetic, not memory.

### What Part 1 shows
**Measured:**
- Compiling more steps into one call is what closes the gap: `torch.compile` goes from 2.9x-3.9x slower at 20 steps/call to 1.3x slower at 500.
- CUDA graphs were slower than default mode at 20 steps/call (25-32 ms vs 11-15 ms) and about the same at 500.

**Interpretation:**
- At 500 steps per call, `torch.compile` launches about one fused kernel per 9 steps and keeps the GPU 86-90% busy, so launch overhead is mostly gone. The remaining 1.3x is mostly the work itself: the compiled code still writes `x` and `v` to GPU memory between kernels, while the hand kernel keeps them in registers for all 2,000 steps.
- At 20 steps per call, the CUDA-graph version also pays for cloning the outputs on each of the 100 calls, which likely explains why it lost to default mode there.

## Part 2: can an open code model write this kernel? (`Stage_2/`)

### Setup
- **Model:** Qwen2.5-Coder-7B-Instruct, 4-bit (nf4), on the same Colab T4. Sampling: temperature 0.7, top-p 0.8, top-k 20, max 2,048 new tokens. 40 attempts per prompt, fixed seeds.
- **Task given to the model:** the PyTorch reference step and a required host function, `void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt)`.
- **Prompts:**
  - **base**: the task as above.
  - **hint**: base plus "keep each oscillator's state in registers".
  - **fixed**: base plus two notes written after reading the base and hint failures: compute N in the host function and pass it to the kernel with a bounds check, and do the kernel's math in float.
  - **sig**: fixed plus the exact kernel signature, `__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, float dt)`, written after reading the fixed failures.
- **Harness, per attempt:** a separate process with a timeout. It compiles the kernel, checks the output against PyTorch on the full problem and on a small odd size (N=1003), and surrounds the arrays with guard zones to catch out-of-bounds writes. Correct kernels are timed against the hand kernel in alternating rounds; the speed relative to `torch.compile` is estimated with that session's hand/compile ratio. Every response, log and result is saved.

### Results (measured)

| Outcome (out of 40) | base | hint | fixed | sig |
|---|---|---|---|---|
| Compile error | 9 | 10 | 17 | 2 |
| Wrong numbers | 6 | 0 | 5 | 3 |
| Out-of-bounds write | 1 | 13 | 0 | 0 |
| Crash (illegal memory access or segfault) | 3 | 3 | 0 | 0 |
| **Correct on all checks** | **21** | **14** | **18** | **35** |
| Correct and at least `torch.compile` speed (estimated) | 0 | 0 | 17 | 35 |

- Speed of correct kernels relative to the hand kernel: base 18 at 0.03x, 2 at 0.06x, 1 (base/001) at 0.82x (estimated 0.99x of `torch.compile`); hint all 14 at 0.03x; fixed 17 at 0.83x-0.87x (estimated 1.02x-1.07x of `torch.compile`) and 1 at 0.14x; sig 34 at 0.83x-0.88x (estimated 1.02x-1.08x) and 1 (sig/000) at 1.00x (3.334 ms vs 3.341 ms for the hand kernel, round range 0.99x-1.00x).
- No LLM kernel was faster than the hand kernel; sig/000 tied it. The fixed and sig kernels' estimated lead over `torch.compile` is within the noise of the estimate, so I call it "on par", not faster.
- Two-sided Fisher exact tests: out-of-bounds writes, base 1 vs hint 13, p = 0.0007; correct, base 21 vs fixed 18, p = 0.65; correct, fixed 18 vs sig 35, p = 0.0001; compile errors, fixed 17 vs sig 2, p = 0.0001; at least `torch.compile` speed, base 0 vs fixed 17, p < 0.0001.

### Failure analysis (from reading all 160 kernels)
1. **The array length.** The required host function has no length argument, so the kernel has to be given N. All 35 base and hint kernels that used raw pointers without N failed: 15 called `.size(0)` or `.numel()` on a raw pointer and did not compile, 14 dropped the bounds check and wrote past the end (200,000 is not a multiple of 256), and the rest used the wrong count or walked off the array.
2. **Double precision.** 32 of the 35 correct base and hint kernels took `dt` as `double` inside the kernel, copied from the host signature. That makes every multiply with `dt` run in double, and they ran at 0.03x of the hand kernel.
3. **Wrong RK4 math** (base only, 6): one variable reused for all four slopes, a slope in the wrong stage, or stage positions fed in place of slopes.
4. **No kernel at all** (3): a CPU loop over GPU pointers, which segfaults.
5. **Fixed prompt: the step count went missing.** Asked to pass N to the kernel, the model often swapped it in place of `steps` instead of adding it. 13 of 40 fixed kernels took N but not `steps`: 9 still used `steps` inside the kernel and did not compile, 3 dropped the step loop and ran only one RK4 step (wrong numbers), and 1 moved the loop to the host, launching 2,000 kernels (correct but 0.14x). Another 8 ignored the note, passed no N, and again tried to read the array size from a raw pointer inside the kernel (compile errors). The other 2 wrong kernels used stage positions in place of slopes and blew up to NaN. Of the 19 kernels that took both `steps` and N, 17 were correct and on par with `torch.compile`.
6. **Sig prompt: what is left.** With the signature given, all 40 kernels used it. The 5 failures: 2 called sync functions that do not exist (`torch::cuda::current_stream`, `torch::cuda::Synchronize`), and 3 got the RK4 combination wrong (stage positions in place of slopes, or slopes mixed up), two of them blowing up to NaN.
7. **Why one kernel tied the hand kernel.** sig/000 is the only one of the 40 sig kernels that loads `x` and `v` into local variables once, runs all steps on them, and writes back once. The other 34 correct ones read and write `x[idx]` and `v[idx]` in GPU memory at every step, and all ran at 0.83x-0.88x.

### Double-precision check (measured)
To confirm finding 2, I edited two correct base kernels and re-ran them:

| Kernel | Change | Speed vs hand kernel |
|---|---|---|
| base/000 | none (double dt) | 0.03x |
| base/000 | `double dt` -> `float dt` in the kernel signature only | 0.86x |
| base/026 | none (float dt, literal `0.5`) | 0.06x |
| base/026 | `0.5` -> `0.5f` in the kernel only | 0.84x |

One word changed the kernel from about 30x slower to about the speed of `torch.compile`.

### What Part 2 shows
**Measured:** with the original interface, about half of the attempts were correct but none was fast. The fixed prompt moved 17 kernels to `torch.compile` speed without changing how many were correct: it removed double precision (0 of 40) and out-of-bounds writes (0 of 40), but created a new failure, the missing step count. The sig prompt removed that too: 35 of 40 correct, all on par with `torch.compile`.

**Interpretation:**
- The hint made the model keep state in registers, as asked, but its answers dropped the bounds check far more often.
- Each new prompt gives the model the answers to its previous failures, and sig spells out everything except the loop body. So the results show that a clear interface matters a lot for both correctness and speed, not that the model got better at CUDA. Put the other way: with the interface given, a 7B model gets the RK4 math right in most attempts, and most of its earlier failures were interface failures.
- sig/000 suggests that keeping the state in registers is what separates `torch.compile` speed from hand-kernel speed here, which matches the Part 1 explanation. It is one kernel, so this is a lead, not a measured result.
- A correctness check alone would have scored most of these kernels as successes, even though they were 30x slower than the baseline. A kernel benchmark needs the speed check and the out-of-bounds check as much as the correctness check.

## Caveats
- One GPU (T4), one problem size, float32, one non-stiff ODE.
- One model (7B, 4-bit), 40 samples per prompt, one problem. The host signature I chose drives the biggest failure modes, so the results depend on that design. The fixed and sig prompts were written after seeing the failures, and sig was tested on the same problem it was written for.
- Colab timings vary between sessions (the same hand kernel took 2.72-2.81 ms in v2 runs and 3.72-3.89 ms in v3 runs), so I only compare methods within the same run.
- Speeds relative to `torch.compile` in Part 2 are estimates (paired timing against the hand kernel, scaled by the session's hand/compile ratio).
- `torch.jit.script` is deprecated in current PyTorch; it is kept as a reference point.

## How to run
Free Google Colab works: Runtime > Change runtime type > T4 GPU.

```bash
python py_to_cuda_v3.py
```

The first run compiles the CUDA extension and the `torch.compile` versions (about 15 minutes cold, under 2 minutes with a warm cache). Part 2's scripts are in `Stage_2/`: `stage2_generate.py` samples the kernels, `stage2_evaluate.py` compiles, checks and times them, `stage2_dtcheck.py` runs the double-precision check, and `stage2_bundle.py` collects results. Each script's header shows its usage. Every attempt's kernel, model response, log and result is in `Stage_2/attempts/<prompt>/<NNN>/`, the prompts are in `Stage_2/prompts/`, and `Stage_2/summary.md` summarises the final (sig) run.

## Next steps
1. Other models and a second, different kernel, to see whether the interface failures generalise.
2. A stiff or coupled ODE, and larger N.
3. Later: use this harness as the reward for RL training of a kernel-writing model.
