import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import reproduce as original

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ENV = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONPATH=str(HERE), MPLBACKEND="Agg")
ENV.setdefault("MKL_CBWR", "COMPATIBLE")
ENV.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib-cache"))
FIGURES = [*(f"fig{i}" for i in range(1, 9)), *(f"figS{i}" for i in range(1, 8))]


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, env=ENV, check=True)


def directory_hash(folder, separator="/"):
    digest = hashlib.sha256()
    key = lambda p: p.relative_to(folder).as_posix().replace("/", separator)
    files = sorted((p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".lock")), key=key)
    for file in files:
        digest.update(key(file).encode("utf-8"))
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def verify():
    manifest = RESULTS / "MANIFEST.sha256"
    if not manifest.is_file():
        raise SystemExit("Missing code/results/MANIFEST.sha256. Extract raw_results.tar.gz from the package root first.")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            checksum, name = line.split(None, 1)
            expected[name.strip()] = checksum.lower()
    actual = {p.name for p in RESULTS.iterdir() if p.is_dir() and p.name not in {"tables", "tables_rev"}}
    if actual != set(expected):
        raise SystemExit(f"Result directory mismatch. Missing: {sorted(set(expected) - actual)}; extra: {sorted(actual - set(expected))}")
    for name, checksum in sorted(expected.items()):
        folder = RESULTS / name
        if directory_hash(folder) != checksum and directory_hash(folder, "\\") != checksum:
            raise SystemExit(f"SHA-256 mismatch in results/{name}")
        print("OK", name, flush=True)
    print(f"Verified {len(expected)} result directories.")


def figures():
    run("figs_rev.py", *FIGURES)


def quick():
    verify()
    for args in original.QUICK[:-3]:
        run(*args)
    figures()
    run("tests/test_core.py")
    run("tests/test_rev_core.py")


def pool(script, extra, workers, mode_first=False):
    processes = []
    for worker in range(workers):
        args = extra + [str(worker), str(workers)] if mode_first else [str(worker), str(workers)] + extra
        command = [sys.executable, script, *args]
        print(">>", " ".join(command[1:]), flush=True)
        processes.append(subprocess.Popen(command, cwd=HERE, env=ENV))
    errors = [p.wait() for p in processes]
    if any(errors):
        raise RuntimeError(f"Worker failure in {script}: exit codes {errors}")


def full(workers):
    if RESULTS.exists() and any(RESULTS.iterdir()):
        raise SystemExit("Full rerun requires an empty code/results directory. Preserve the supplied results in a separate copy first; see README.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    original.clean_locks()
    for script, extra in original.EXPERIMENTS_R1:
        pool(script, extra, workers)
    for args in original.SINGLE[:5]:
        run(*args)
    run("make_numbers.py")
    run("make_numbers_rev.py")
    for script, extra in original.EXPERIMENTS:
        pool(script, extra, workers)
    for args in original.SINGLE[5:]:
        run(*args)
    for script, extra, mode_first in original.PARALLEL_MODE:
        pool(script, extra, workers, mode_first)
    folders = sorted((p for p in RESULTS.iterdir() if p.is_dir() and p.name not in {"tables", "tables_rev"}), key=str)
    (RESULTS / "MANIFEST.sha256").write_text("".join(f"{directory_hash(p)}  {p.name}\n" for p in folders), encoding="utf-8")
    for args in original.QUICK[:-3]:
        run(*args)
    figures()
    run("tests/test_core.py")
    run("tests/test_rev_core.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "figures", "quick", "full"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    os.chdir(HERE)
    if args.mode == "verify": verify()
    elif args.mode == "figures": figures()
    elif args.mode == "quick": quick()
    else: full(args.workers)


if __name__ == "__main__":
    main()
