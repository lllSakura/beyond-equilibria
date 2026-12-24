import os, sys, glob, time, hashlib, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONPATH=HERE)
PY = sys.executable
EXPERIMENTS_R1 = [
    ("exp_gate.py", []), ("exp_gate_v2.py", ["raw"]), ("exp_webs.py", []), ("exp_webs2.py", []), ("exp_hetero.py", []),
    ("exp_fluct.py", [])]
EXPERIMENTS = [
    ("exp_rev_bubble.py", []), ("exp_rev_upo.py", []), ("exp_rev_msfconv.py", []),
    ("run_rev_webs_all.py", []), ("exp_rev_hetero.py", []), ("exp_rev_basin.py", []), ("exp_rev_fss.py", []),
    ("exp_rev_mean.py", []), ("exp_rev_basin_chaos.py", [])]
SINGLE = [["exp_hetcheck.py"], ["exp_bif.py", "1"], ["exp_bif.py", "2"], ["exp_bif.py", "3"], ["make_msf.py"],
          ["exp_rev_misc.py", "flip"], ["exp_rev_misc.py", "cont"], ["exp_rev_misc.py", "cont2"]]
PARALLEL_MODE = [("exp_rev_misc.py", ["mismatch"], True), ("exp_rev_gate_extra.py", ["rawwebs"], True), ("exp_rev_gate_extra.py", ["xq"], True)]
QUICK = [["make_numbers.py"], ["make_numbers_rev.py"], ["make_numbers_rev_B.py"], ["make_numbers_rev_C.py"],
         ["make_numbers_rev_D.py"], ["make_numbers_rev_E.py"], ["make_counterexamples.py"], ["figs_rev.py"], ["ms_rev/build_rev.py"], ["ms_rev/make_sm_rev.py"]]


def run(args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY] + args, cwd=HERE, env=ENV, check=True)


def clean_locks():
    for f in glob.glob(os.path.join(HERE, "results", "**", "*.lock"), recursive=True):
        if time.time() - os.path.getmtime(f) > 3600:
            os.remove(f)


def pool(script, extra, n, mode_first=False):
    procs = []
    for w in range(n):
        a = [script] + (extra + [str(w), str(n)] if mode_first else [str(w), str(n)] + extra)
        procs.append(subprocess.Popen([PY] + a, cwd=HERE, env=ENV))
    for p in procs:
        p.wait()


def hashes(write):
    lines = []
    for d in sorted(glob.glob(os.path.join(HERE, "results", "*"))):
        if not os.path.isdir(d) or d.endswith("tables") or d.endswith("tables_rev"):
            continue
        h = hashlib.sha256()
        for f in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if os.path.isfile(f) and not f.endswith(".lock"):
                h.update(os.path.relpath(f, d).replace("\\\\", "/").encode())
                h.update(open(f, "rb").read())
        lines.append(f"{h.hexdigest()}  {os.path.basename(d)}")
    fn = os.path.join(HERE, "results", "MANIFEST.sha256")
    if write:
        open(fn, "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
    else:
        ref = open(fn).read().split("\n")
        bad = [l for l in lines if l not in ref]
        print("hashes OK" if not bad else "MISMATCH:\n" + "\n".join(bad))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
    if mode == "hashes":
        hashes(write=not os.path.exists(os.path.join(HERE, "results", "MANIFEST.sha256")))
        sys.exit()
    if mode == "full":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() - 2)
        clean_locks()
        for s, extra in EXPERIMENTS_R1:
            pool(s, extra, n)
        for a in SINGLE[:5]:
            run(a)
        run(["make_numbers.py"])
        run(["make_numbers_rev.py"])
        for s, extra in EXPERIMENTS:
            pool(s, extra, n)
        for a in SINGLE[5:]:
            run(a)
        for s, extra, mf in PARALLEL_MODE:
            pool(s, extra, n, mode_first=mf)
        hashes(write=True)
    else:
        hashes(write=False)
    for a in QUICK:
        run(a)
    run(["tests/test_core.py"])
    run(["tests/test_rev_core.py"])
