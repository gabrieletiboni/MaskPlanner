"""Summarise predictions per category: chamfer to the expert paths (mm), path-count agreement."""
import sys, os, glob, pickle, json
import numpy as np
from scipy.spatial import cKDTree
S = 776.1721217165386
WORK = os.environ.get("MASKPLANNER_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
PRED = os.environ.get("MASKPLANNER_PRED", "pred")
for cat in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(os.path.join(WORK, PRED, cat, "*.pkl"))):
        d = pickle.load(open(f, "rb"))
        p, g = d["path"][:, :3], d["gt"][:, :3]
        cd = (cKDTree(g).query(p)[0].mean() + cKDTree(p).query(g)[0].mean()) / 2 * S
        rows.append(dict(name=d["name"], cd=float(cd), n=int(len(np.unique(d["path_ids"]))), n_gt=int(len(np.unique(d["gt_ids"]))),
                         ms=float(d["ms"]), ext=[float(x) for x in (d["pc"].max(0) - d["pc"].min(0)) * S]))
    cds = np.array([r["cd"] for r in rows])
    print(cat, len(rows), "chamfer mm: median %.1f p25 %.1f p75 %.1f p90 %.1f" % (np.median(cds), *np.percentile(cds, [25, 75, 90])),
          "| path count exact: %.0f%%" % (100 * np.mean([r["n"] == r["n_gt"] for r in rows])), "| ms median %.0f" % np.median([r["ms"] for r in rows]))
    json.dump(rows, open(os.path.join(WORK, PRED, f"{cat}_stats.json"), "w"))
