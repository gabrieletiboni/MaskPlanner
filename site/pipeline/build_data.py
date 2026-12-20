"""Pick a diverse set of unseen test objects per category, export them and write the manifest.

Selection is automatic: among the 80% of test objects with the lowest chamfer distance to the
expert paths, take the ones whose bounding boxes are most different from one another
(farthest-point sampling). usage: uv run python build_data.py
"""
import os, json, glob, shutil
import numpy as np
from export import export, OUT, PRED_DIR, WORK
PER_CAT = 8
STORY = ("windows-v2", "101_wr1fr_1")   # object of the guided walkthrough: the window painted on the real robot
# always shown first: the objects of the paper's qualitative figure, then the ones painted on the real robot
FIGURE = {"cuboids-v2": "2493_cube_1000_1423_899", "windows-v2": "774_wr1fr_1",
          "shelves-v2": "box_h670_w500_d380.0_sh1.0_sv2.0", "containers-v2": "tiberinacl7ngi"}
REAL = {"cuboids-v2": "232_cube_1000_719_1396", "windows-v2": "101_wr1fr_1"}
# test objects where the official models visibly fail, for the limitations section
LIMITS = [
    ("containers-v2", "glomaxvdr002", "Paths wander across both compartments instead of sweeping each one in a regular raster."),
    ("containers-v2", "spspanopt2", "The expert sweeps every wall in a regular raster. The predicted paths are irregular and far fewer."),
    ("windows-v2", "267_wr1fr_1", "The outer frame is right. Inside the two slots the paths tangle, and three extra ones appear."),
    ("windows-v2", "85_wr1fr_1", "Six panes. Some paths run straight across neighbouring panes, and three extra ones appear."),
]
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
        rows = json.load(open(os.path.join(WORK, PRED_DIR, f"{cat}_stats.json")))
        pinned = [n for n in (FIGURE.get(cat), REAL.get(cat)) if n]
        limits = [n for c, n, _ in LIMITS if c == cat]
        names = pinned + [n for n in pick([r for r in rows if r["name"] not in pinned + limits], PER_CAT) if n not in pinned][: PER_CAT - len(pinned)]
        shutil.rmtree(os.path.join(OUT, cat), ignore_errors=True)
        samples = []
        for n in names:
            m = export(cat, n)
            if n == FIGURE.get(cat): m["tag"] = "figure"
            if n == REAL.get(cat): m["tag"] = "robot"
            samples.append(m); print(cat, n, m["model"], m["chamfer_mm"], m["n_paths"], m["n_paths_gt"], m["bytes"], flush=True)
        manifest["categories"].append(dict(id=cat, label=label, blurb=blurb, count=count, samples=samples))
    manifest["limits"] = []
    for cat, n, note in LIMITS:
        m = export(cat, n); m["note"] = note; manifest["limits"].append(m)
        print("limit", cat, n, m["chamfer_mm"], m["n_paths"], m["n_paths_gt"], flush=True)
    names = {c["id"]: [x["name"] for x in c["samples"]] for c in manifest["categories"]}
    cat, name = STORY
    manifest["story"] = {"category": cat, "name": name if name in names[cat] else names[cat][0]}
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
