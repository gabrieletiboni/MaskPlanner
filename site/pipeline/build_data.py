"""Pick a diverse set of unseen test objects per category, export them and write the manifest.

Selection is automatic: among the 80% of test objects with the lowest chamfer distance to the
expert paths, take the ones whose bounding boxes are most different from one another
(farthest-point sampling). usage: uv run python build_data.py
"""
import os, json, glob, shutil
import numpy as np
from export import export, OUT, PHD, PRED_DIR, WORK
PER_CAT = 8
STORY = ("windows-v2", "774_wr1fr_1")   # object used by the guided walkthrough: the window of the paper's qualitative figures
# always shown first: the paper's qualitative window and the window painted on the real robot
PINNED = {"windows-v2": ["774_wr1fr_1", "101_wr1fr_1"]}
CATS = [
    ("cuboids-v2", "Cuboids", "Boxes with raster-like paths on every face.", 1000),
    ("windows-v2", "Windows", "Frames with a varying number of shorter paths.", 1000),
    ("shelves-v2", "Shelves", "Convex and concave surfaces in one object.", 1000),
    ("containers-v2", "Containers", "Real industrial parts with high shape diversity.", 88),
]

def pick(rows, k):
    rows = sorted(rows, key=lambda r: r["cd"])[: max(k, int(len(rows) * 0.8))]
    X = np.array([sorted(r["ext"]) for r in rows]); X = X / X.std(0).clip(1e-6)
    chosen = [len(rows) // 2]
    while len(chosen) < min(k, len(rows)):
        d = np.min(np.linalg.norm(X[:, None] - X[chosen][None], axis=2), axis=1)
        chosen.append(int(np.argmax(d)))
    return [rows[i]["name"] for i in chosen]

if __name__ == "__main__":
    manifest = {"categories": []}
    for cat, label, blurb, count in CATS:
        if cat == "containers-v2":
            import trimesh
            from scipy.spatial import cKDTree
            rows = []
            for f in sorted(glob.glob(os.path.join(PHD, "containers-v2_PRED_TNE34-S42_normals_postprocess", "*.txt"))):
                n = os.path.basename(f)[:-4]
                a = np.loadtxt(f, delimiter=";", skiprows=1)[:, :3]
                g = np.loadtxt(os.path.join(PHD, "containers-v2_GT_TNE34-S42_normals_postprocess_Lambda4", n + ".txt"), delimiter=";", skiprows=1)[:, :3]
                cd = (cKDTree(g).query(a)[0].mean() + cKDTree(a).query(g)[0].mean()) / 2
                rows.append(dict(name=n, cd=float(cd), ext=[float(x) for x in g.max(0) - g.min(0)]))
        else:
            rows = json.load(open(os.path.join(WORK, PRED_DIR.get(cat, "pred"), f"{cat}_stats.json")))
        pinned = PINNED.get(cat, [])
        names = pinned + [n for n in pick([r for r in rows if r["name"] not in pinned], PER_CAT) if n not in pinned][: PER_CAT - len(pinned)]
        shutil.rmtree(os.path.join(OUT, cat), ignore_errors=True)
        samples = []
        for n in names:
            m = export(cat, n); samples.append(m); print(cat, n, m["chamfer_mm"], m["n_paths"], m["n_paths_gt"], m["bytes"], flush=True)
        manifest["categories"].append(dict(id=cat, label=label, blurb=blurb, count=count, samples=samples))
    names = {c["id"]: [x["name"] for x in c["samples"]] for c in manifest["categories"]}
    cat, name = STORY
    manifest["story"] = {"category": cat, "name": name if name in names[cat] else names[cat][0]}
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
