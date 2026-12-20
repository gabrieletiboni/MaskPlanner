"""Extract only the test-split files needed from a downloaded category zip, then the zip can be deleted."""
import sys, json, zipfile, os
cat = sys.argv[1]; out = os.path.join(os.environ.get("MASKPLANNER_WORK", "work"), "zenodo")
NPZ = "preprocessed_orientnorm_weightOrient0.25_pcPoints5120_normalizationper-dataset776.17_pcOnlineSubFalse_TrajSamplingV20.05.npz"
with zipfile.ZipFile(f"{out}/{cat}.zip") as z:
    names = set(z.namelist())
    for s in ("test_split.json", "train_split.json"): z.extract(f"{cat}/{s}", out)
    test = json.load(open(f"{out}/{cat}/test_split.json"))
    n = 0
    for s in test:
        for f in (f"{cat}/{s}/paintnet_preprocessed_sample/{NPZ}", f"{cat}/{s}/{s}.obj", f"{cat}/{s}/trajectory.txt"):
            if f in names: z.extract(f, out); n += 1
            else: print("missing", f)
    print(cat, "test samples", len(test), "files", n)
