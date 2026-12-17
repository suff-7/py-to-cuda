"""Write one text file per variant with every attempt's result.json, kernel.cu and the last 30 log lines.

The app can't take zip files, so this makes plain .md files to upload instead.
Usage:  python stage2_bundle.py --run /content/s2 --variants sig
Writes  <run>/s2_<variant>.md
"""
import argparse, os


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return "(missing)"


def bundle(run, variant):
    base = os.path.join(run, "attempts", variant)
    names = sorted(n for n in os.listdir(base) if os.path.isdir(os.path.join(base, n)))
    out = [f"# Stage 2 bundle: {variant}", ""]
    for n in names:
        d = os.path.join(base, n)
        log = read(os.path.join(d, "log.txt")).splitlines()[-30:]
        out += [f"## {variant}/{n}",
                "### result.json", "```", read(os.path.join(d, "result.json")).rstrip(), "```",
                "### kernel.cu", "```cuda", read(os.path.join(d, "kernel.cu")).rstrip(), "```",
                "### log.txt (last 30 lines)", "```", "\n".join(line[:300] for line in log), "```", ""]
    path = os.path.join(run, f"s2_{variant}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return path, len(names)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--variants", default="sig")
    a = p.parse_args(argv)
    for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
        path, n = bundle(a.run, v)
        print(f"{v}: {n} attempts -> {path}")


if __name__ == "__main__":
    main()
