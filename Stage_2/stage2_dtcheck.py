"""Stage 2 add-on: does double precision explain the slow correct kernels?

Makes a small extra "variant" called dtcheck in the run folder, with 4 attempts that the normal
evaluator then compiles, checks and times exactly like the others:
  dtcheck/000  base/000 unchanged             (takes dt as double in the kernel; measured ~96 ms)
  dtcheck/001  base/000 with `double dt` -> `float dt` in the kernel signature only
  dtcheck/002  base/026 unchanged             (float dt, but double literals 0.5; measured ~48 ms)
  dtcheck/003  base/026 with `0.5 *` -> `0.5f *` in the kernel only
Nothing else in the code changes, so any speed difference comes from that one edit.

Usage:  python stage2_dtcheck.py --run /content/s2
then:   python stage2_evaluate.py --run /content/s2 --variants dtcheck
No torch needed for this script (it only edits text).
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_evaluate import extract_code  # same extraction rule as the evaluator


def split_kernel_host(code):
    """Return (kernel_part, host_part): everything before the host function vs the rest."""
    i = code.find("void vdp_rk4(")
    if i < 0:
        raise ValueError("host function vdp_rk4 not found")
    return code[:i], code[i:]


def edit_double_dt(code):
    """Change `double dt` to `float dt` in the __global__ kernel's parameter list only."""
    k, h = split_kernel_host(code)
    m = re.search(r"__global__[^{]*?\(([^)]*)\)", k)
    if not m:
        raise ValueError("no __global__ kernel found")
    params = m.group(1)
    new_params, n = re.subn(r"\bdouble(\s+dt)\b", r"float\1", params)
    if n != 1:
        raise ValueError(f"expected exactly one `double dt` kernel parameter, found {n}")
    k = k[:m.start(1)] + new_params + k[m.end(1):]
    return k + h


def edit_double_literals(code, expected=4):
    """Change `0.5 *` to `0.5f *` in the kernel part only (not in the host function)."""
    k, h = split_kernel_host(code)
    k2, n = re.subn(r"(?<![\w.])0\.5(\s*\*)", r"0.5f\1", k)
    if n != expected:
        raise ValueError(f"expected {expected} `0.5 *` literals in the kernel, found {n}")
    return k2 + h


def load_code(run, variant, idx):
    d = os.path.join(run, "attempts", variant, idx)
    with open(os.path.join(d, "response.txt"), encoding="utf-8") as f:
        code, how = extract_code(f.read())
    if code is None:
        raise ValueError(f"{variant}/{idx}: no code ({how})")
    return code


def write_attempt(run, idx, code, note):
    d = os.path.join(run, "attempts", "dtcheck", f"{idx:03d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"variant": "dtcheck", "index": idx, "note": note, "finished": True}, f, indent=2)
    with open(os.path.join(d, "response.txt"), "w", encoding="utf-8") as f:
        f.write("```cuda\n" + code + "\n```\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    a = p.parse_args(argv)
    b0 = load_code(a.run, "base", "000")
    b26 = load_code(a.run, "base", "026")
    items = [(b0, "base/000 unchanged"),
             (edit_double_dt(b0), "base/000 with double dt -> float dt in the kernel"),
             (b26, "base/026 unchanged"),
             (edit_double_literals(b26), "base/026 with 0.5 -> 0.5f in the kernel")]
    for i, (code, note) in enumerate(items):
        write_attempt(a.run, i, code, note)
        print(f"dtcheck/{i:03d}: {note}")
    print("Now run: python stage2_evaluate.py --run", a.run, "--variants dtcheck")
    return 0


if __name__ == "__main__":
    sys.exit(main())
