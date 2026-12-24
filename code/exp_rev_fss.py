import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_fluct as EF
OUT = os.path.join(HERE, "results", "rev_fss")
os.makedirs(OUT, exist_ok=True)


def main(wid, nw):
    jobs = [(fam, N, s, m, a, g) for N in (200, 400, 800, 1600, 3200, 6400) for fam in ("ER", "SF2.5")
            for s in range(1, 11) for (m, a) in (("ricker", 3.6), ("glv", 2.7))
            for g in (-0.02, -0.05, -0.1, -0.2, -0.5, -1.0)]
    jobs = [j for j in jobs if not (j[1] == 6400 and j[2] > 5)]
    for j, (fam, N, s, m, a, g) in enumerate(jobs):
        fn = os.path.join(OUT, f"{fam}__{N}__{s}__{m}__{g:+.2f}.json")
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(fn + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        r = EF.task_scale(fam, N, 100 + s, m, g, a, "deg")
        json.dump(r, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
        os.remove(fn + ".lock")
        print(wid, fam, N, s, m, g, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
