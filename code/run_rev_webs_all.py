import sys, os, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_rev_webs as E
w, n = int(sys.argv[1]), int(sys.argv[2])
for var in ["base", "xq4", "xq8", "wtd", "cap6", "cap10", "Tlong", "ahet"]:
    E.main(w, n, var)
while len(glob.glob(os.path.join(E.HERE, "results", "rev_webs", "base", "*.json"))) < 200:
    time.sleep(20)
E.main(w, n, "ic")
