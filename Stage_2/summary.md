# Stage 2 summary: LLM-written CUDA kernels

Model: Qwen/Qwen2.5-Coder-7B-Instruct (4-bit), sampling {'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.05}, max new tokens 2048.
Baselines on Tesla T4, torch 2.14.1+cu130: hand-written kernel 4.081 ms, torch.compile (500 steps/call) 5.019 ms, ratio 1.23 (range over 7 rounds 1.21-1.26; 2000 steps, 200000 oscillators).
Counts only. Classes come from fixed rules on logs and checks; read the code before explaining any class. With a few dozen attempts per variant, small differences between variants can be chance.

## Funnel

| step | sig |
|---|---|
| code found in answer | 40/40 (100%) |
| compiled and loaded | 38/40 (95%) |
| ran without error/crash/timeout | 38/40 (95%) |
| correct on main test | 35/40 (88%) |
| correct on all checks | 35/40 (88%) |
| correct and faster than torch.compile (est.) | 35/40 (88%) |
| correct and at least as fast as hand kernel (within 5%) | 1/40 (2%) |

## Classes (each attempt counted once)

| class | subclass | sig |
|---|---|---|
| compile_error | undeclared_identifier | 2 |
| wrong_result | mismatch_main | 1 |
| wrong_result | nan_or_inf | 2 |
| correct | about_same_as_hand | 1 |
| correct | between_compile_and_hand | 34 |

## Failure groups (project plan's 4 groups)

| group | sig |
|---|---|
| no usable code | 0 |
| compile error | 2 |
| out-of-bounds / crash | 0 |
| wrong math | 3 |
| correct but slow | 0 |

## Speed of correct kernels

speedup vs hand = hand-kernel ms / attempt ms, measured in the same process (above 1 = attempt faster). vs torch.compile is an estimate: baseline compile/hand ratio x this attempt's ratio to the hand kernel.

- sig: 35 timed; speedup vs hand min 0.83, median 0.86, max 1.00
- best: sig/000: 3.334 ms vs hand 3.341 ms (speedup 1.00, vs torch.compile est. 1.22)

## Code features vs outcome (all variants; regex heuristics, not proof)

| feature | attempts with it | of those correct | attempts without | of those correct |
|---|---|---|---|---|
| step_loop_in_kernel | 40 | 35 | 0 | 0 |
| launch_in_host_loop | 0 | 0 | 40 | 35 |
| uses_shared_memory | 0 | 0 | 40 | 35 |
| uses_double_in_device | 0 | 0 | 40 | 35 |
| grid_stride_loop | 0 | 0 | 40 | 35 |
| bounds_check | 40 | 35 | 0 | 0 |
| uses_current_stream | 0 | 0 | 40 | 35 |
| has_pybind_module | 0 | 0 | 40 | 35 |
| signature_ok | 40 | 35 | 0 | 0 |

## Every attempt

| attempt | class | subclass | compile s | max err x / v | speedup vs hand (round range) | first error |
|---|---|---|---|---|---|---|
| sig/000 | correct | about_same_as_hand | 83.1 | 6.4e-05 / 2.4e-04 | 1.00 (0.99-1.00) |  |
| sig/001 | correct | between_compile_and_hand | 85.1 | 6.4e-05 / 2.4e-04 | 0.87 (0.82-0.89) |  |
| sig/002 | wrong_result | nan_or_inf | 83.6 | nan / nan |  |  |
| sig/003 | correct | between_compile_and_hand | 82.8 | 6.4e-05 / 2.4e-04 | 0.88 (0.81-0.89) |  |
| sig/004 | correct | between_compile_and_hand | 83.9 | 6.4e-05 / 2.4e-04 | 0.88 (0.86-0.92) |  |
| sig/005 | correct | between_compile_and_hand | 82.7 | 6.4e-05 / 2.4e-04 | 0.87 (0.82-0.88) |  |
| sig/006 | correct | between_compile_and_hand | 81.6 | 6.4e-05 / 2.4e-04 | 0.87 (0.84-0.89) |  |
| sig/007 | correct | between_compile_and_hand | 81.5 | 6.4e-05 / 2.4e-04 | 0.87 (0.82-0.89) |  |
| sig/008 | wrong_result | mismatch_main | 81.6 | 1.2e+01 / 5.1e+00 |  |  |
| sig/009 | correct | between_compile_and_hand | 81.4 | 6.4e-05 / 2.4e-04 | 0.85 (0.84-0.88) |  |
| sig/010 | correct | between_compile_and_hand | 83.7 | 6.4e-05 / 2.4e-04 | 0.86 (0.83-0.91) |  |
| sig/011 | correct | between_compile_and_hand | 84.2 | 6.4e-05 / 2.4e-04 | 0.87 (0.82-0.88) |  |
| sig/012 | correct | between_compile_and_hand | 83.0 | 6.4e-05 / 2.4e-04 | 0.87 (0.85-0.93) |  |
| sig/013 | correct | between_compile_and_hand | 82.1 | 6.4e-05 / 2.4e-04 | 0.86 (0.82-0.88) |  |
| sig/014 | correct | between_compile_and_hand | 82.0 | 6.4e-05 / 2.4e-04 | 0.88 (0.84-0.91) |  |
| sig/015 | correct | between_compile_and_hand | 82.2 | 6.4e-05 / 2.4e-04 | 0.85 (0.83-0.90) |  |
| sig/016 | correct | between_compile_and_hand | 83.5 | 6.4e-05 / 2.4e-04 | 0.86 (0.85-0.88) |  |
| sig/017 | correct | between_compile_and_hand | 85.7 | 6.4e-05 / 2.4e-04 | 0.88 (0.83-0.88) |  |
| sig/018 | correct | between_compile_and_hand | 84.5 | 6.4e-05 / 2.4e-04 | 0.86 (0.81-0.89) |  |
| sig/019 | compile_error | undeclared_identifier | 35.5 |  |  | cuda.cu(35): error: namespace "torch::cuda" has no member "current_stream" |
| sig/020 | correct | between_compile_and_hand | 79.5 | 6.4e-05 / 2.4e-04 | 0.86 (0.81-0.90) |  |
| sig/021 | correct | between_compile_and_hand | 81.9 | 6.4e-05 / 2.4e-04 | 0.85 (0.82-0.88) |  |
| sig/022 | correct | between_compile_and_hand | 80.9 | 6.4e-05 / 2.4e-04 | 0.86 (0.83-0.88) |  |
| sig/023 | correct | between_compile_and_hand | 81.5 | 6.4e-05 / 2.4e-04 | 0.84 (0.81-0.88) |  |
| sig/024 | correct | between_compile_and_hand | 79.7 | 6.4e-05 / 2.4e-04 | 0.83 (0.81-0.88) |  |
| sig/025 | correct | between_compile_and_hand | 78.5 | 6.4e-05 / 2.4e-04 | 0.85 (0.82-0.86) |  |
| sig/026 | correct | between_compile_and_hand | 79.5 | 6.4e-05 / 2.4e-04 | 0.85 (0.81-0.89) |  |
| sig/027 | correct | between_compile_and_hand | 78.9 | 6.4e-05 / 2.4e-04 | 0.85 (0.82-0.88) |  |
| sig/028 | correct | between_compile_and_hand | 80.1 | 6.4e-05 / 2.4e-04 | 0.85 (0.79-0.88) |  |
| sig/029 | compile_error | undeclared_identifier | 34.5 |  |  | cuda.cu(34): error: namespace "torch::cuda" has no member "Synchronize" |
| sig/030 | correct | between_compile_and_hand | 82.2 | 6.4e-05 / 2.4e-04 | 0.86 (0.81-0.88) |  |
| sig/031 | correct | between_compile_and_hand | 81.4 | 6.4e-05 / 2.4e-04 | 0.84 (0.81-0.87) |  |
| sig/032 | wrong_result | nan_or_inf | 81.5 | nan / nan |  |  |
| sig/033 | correct | between_compile_and_hand | 81.0 | 6.4e-05 / 2.4e-04 | 0.83 (0.83-0.85) |  |
| sig/034 | correct | between_compile_and_hand | 80.2 | 6.4e-05 / 2.4e-04 | 0.84 (0.81-0.87) |  |
| sig/035 | correct | between_compile_and_hand | 80.5 | 6.4e-05 / 2.4e-04 | 0.85 (0.81-0.85) |  |
| sig/036 | correct | between_compile_and_hand | 81.6 | 6.4e-05 / 2.4e-04 | 0.85 (0.84-0.87) |  |
| sig/037 | correct | between_compile_and_hand | 84.3 | 6.4e-05 / 2.4e-04 | 0.85 (0.83-0.86) |  |
| sig/038 | correct | between_compile_and_hand | 80.0 | 6.4e-05 / 2.4e-04 | 0.83 (0.82-0.85) |  |
| sig/039 | correct | between_compile_and_hand | 83.3 | 6.4e-05 / 2.4e-04 | 0.86 (0.84-0.87) |  |
