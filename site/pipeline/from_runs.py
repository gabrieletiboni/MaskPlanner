"""Build per-sample outputs from the raw test predictions saved by the training runs of the paper
(last_test_batch*.npy in each run folder).

For MaskPlanner the saved network outputs (segments, masks, confidences) are postprocessed again with the
run's own config. For the four baselines of the paper's qualitative figure the saved outputs are converted
to paths or points. Positions go from each run's normalisation to the one of the public dataset files.

usage: uv run python from_runs.py [category ...]
"""
import sys, os, glob, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.abspath(os.environ.get("MASKPLANNER_WORK", os.path.join(HERE, "work")))   # holds code/, zenodo/, runs/
sys.path.insert(0, os.path.join(HERE, "stubs")); sys.path.insert(0, os.path.join(WORK, "code"))
RUNS = os.path.abspath(os.environ.get("MASKPLANNER_RUNS", os.path.join(WORK, "runs")))   # one folder per training run
DATA = WORK
os.chdir(os.path.join(WORK, "code"))
import numpy as np, torch
from scipy.spatial import cKDTree
from utils.config import load_config
from utils.postprocessing import process_pred_stroke_masks_to_stroke_ids, process_stroke_segments

PUBLIC_SCALE = 776.1721217165386   # mm per unit in the public preprocessed files
# mm per unit of each single-category run (utils/disk.py), and the runs of the paper's qualitative figure
CATS = {
    "cuboids-v2": dict(scale=889.6556509728579, maskplanner="O5OQ1-S80",
                       baselines=dict(segwise="WZLHU-S29", pointwise="QQGMV-S82", autoreg="H2WKL-S46", pathwise="LB1W4-S42")),
    "windows-v2": dict(scale=1014.656040950315, maskplanner="WM4RT-S82",
                       baselines=dict(segwise="X2O41-S81", pointwise="C8ERQ-S27", autoreg="VY9HX-S47", pathwise="U5W6W-S42")),
    "shelves-v2": dict(scale=424.2046732264433, maskplanner="BKO0J-S83",
                       baselines=dict(segwise="V8C85-S28", pointwise="OWMWG-S24", autoreg="YAI8W-S46", pathwise="GHFT8-S42")),
    "containers-v2": dict(scale=884.1423249856435, maskplanner="U1MIP-S82",
                          baselines=dict(segwise="BVDZ5-S29", pointwise="73ECH-S81", autoreg="ADMJF-S46", pathwise="RW21Y-S42")),
}
# objects painted on the real robot use the model that was executed there
OVERRIDE = {("windows-v2", "101_wr1fr_1"): "GZ9WH-S52", ("cuboids-v2", "232_cube_1000_719_1396"): "JJ486-S52"}
NPZ = "preprocessed_orientnorm_weightOrient0.25_pcPoints5120_normalizationper-dataset776.17_pcOnlineSubFalse_TrajSamplingV20.05.npz"
DEFAULTS = dict(n_pred_traj_points=None, traj_with_equally_spaced_points=None, per_segment_confidence=False,
                smooth_target_stroke_masks=False, out_prototypes=None, equal_in_3d_space=False, out_bboxes=None)


def load_run(run):
    config = load_config(os.path.join(RUNS, run, "config.yaml"))
    for k, v in DEFAULTS.items():
        if k not in config: config[k] = v
    samples = {}
    for f in sorted(glob.glob(os.path.join(RUNS, run, "last_test_batch*.npy"))):
        d = np.load(f, allow_pickle=True).item()
        for k, n in enumerate(d["dirnames"]):
            samples[n] = {key: d[key][k] for key in ("traj_pred", "pred_stroke_masks", "stroke_masks_scores", "traj_as_pc") if key in d and d[key] is not None}
    return config, samples


def quiet(fn, *a, **kw):
    out = sys.stdout; sys.stdout = open(os.devnull, "w")
    try: return fn(*a, **kw)
    finally: sys.stdout = out


def masked(config, s):
    """runs that predict a set plus path masks: MaskPlanner, its ablation, and the point-wise baseline"""
    traj, masks, scores = s["traj_pred"][None], s["pred_stroke_masks"][None], s["stroke_masks_scores"][None]
    ids = process_pred_stroke_masks_to_stroke_ids(masks, confidence_scores=scores, confidence_threshold=0.5)
    return traj, masks, scores, ids


def per_path(s):
    """runs that output one padded sequence of poses per path: autoregressive and path-wise baselines"""
    tp = np.asarray(s["traj_pred"]); p = tp.reshape(tp.shape[0], -1, 6)
    valid = (np.abs(p) < 50).all(2)
    return p[valid], np.repeat(np.arange(len(p)), valid.sum(1))


def cd_mm(a, b):
    return float((cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2 * PUBLIC_SCALE)


for cat in (sys.argv[1:] or list(CATS)):
    spec = CATS[cat]; r = spec["scale"] / PUBLIC_SCALE
    def sc(a):
        a = np.array(a, dtype=np.float32).reshape(-1, 6).copy(); a[:, :3] *= r; return a
    root = glob.glob(os.path.join(DATA, "zenodo", "**", cat), recursive=True)[0]
    out_dir = os.path.join(DATA, "pred_official", cat); os.makedirs(out_dir, exist_ok=True)
    timing_dir = os.path.join(DATA, "pred_rerun_timing", cat)
    runs = {run: load_run(run) for run in {spec["maskplanner"], *spec["baselines"].values(), *[v for (c, _), v in OVERRIDE.items() if c == cat]}}
    rows, gt_check = [], []
    for n in runs[spec["maskplanner"]][1]:
        src = os.path.join(root, n, "paintnet_preprocessed_sample", NPZ)
        if not os.path.exists(src): continue
        npz = np.load(src)
        run = OVERRIDE.get((cat, n), spec["maskplanner"])
        config, samples = runs[run]
        s = samples[n]
        traj, masks, scores, ids = masked(config, s)
        probs = torch.tensor(masks).sigmoid().numpy()[0]; conf = torch.tensor(scores).sigmoid().numpy()[0]
        p2 = probs.copy(); p2[conf < 0.5] = 0; mask_idx = np.argmax(p2, axis=0)
        _, f_ids = quiet(process_stroke_segments, traj=traj, stroke_ids=ids, config=config, segments_filtering_only=True)
        p_traj, p_ids = quiet(process_stroke_segments, traj=traj, stroke_ids=ids, config=config)
        gt = np.asarray(npz["traj"], dtype=np.float32).reshape(-1, 6)
        run_gt = sc(s["traj_as_pc"]); run_gt = run_gt[(np.abs(run_gt) < 50).all(1)]
        gt_check.append(np.median(cKDTree(gt[:, :3]).query(run_gt[:, :3])[0]) * PUBLIC_SCALE)

        methods = {}
        for key, brun in spec["baselines"].items():
            bconfig, bsamples = runs[brun]
            if n not in bsamples: continue
            b = bsamples[n]
            if key == "segwise":
                bt, _, _, bi = masked(bconfig, b)
                pt, pi = quiet(process_stroke_segments, traj=bt, stroke_ids=bi, config=bconfig)
                pts, pid, ordered = sc(pt[0]), np.asarray(pi[0]), True
            elif key == "pointwise":
                bt, _, _, bi = masked(bconfig, b)
                keep = np.asarray(bi[0]) >= 0
                pts, pid, ordered = sc(bt[0])[keep], np.asarray(bi[0])[keep], False
            else:
                pts, pid = per_path(b); pts, ordered = sc(pts), True
            if len(pts) < 2: continue
            methods[key] = dict(run=brun, path=pts, ids=pid.astype(np.int64), ordered=ordered, cd=cd_mm(pts[:, :3], gt[:, :3]))

        ms = None
        t = os.path.join(timing_dir, n + ".pkl")
        if os.path.exists(t): ms = pickle.load(open(t, "rb"))["ms"]
        path = sc(p_traj[0])
        pickle.dump(dict(name=n, pc=npz["point_cloud"], gt=npz["traj"], gt_ids=npz["stroke_ids"], lam=int(config["lambda_points"]),
                         segments=sc(traj[0]).reshape(traj.shape[1], -1), mask_probs=probs, mask_conf=conf,
                         mask_idx=mask_idx, seg_ids=ids[0], kept=(f_ids[0] != -1), path=path, path_ids=p_ids[0],
                         ms=ms, run=run, methods=methods), open(os.path.join(out_dir, n + ".pkl"), "wb"))
        rows.append(dict(name=n, run=run, cd=cd_mm(path[:, :3], gt[:, :3]), n=int(len(np.unique(p_ids[0]))),
                         n_gt=int(len(np.unique(npz["stroke_ids"]))), ms=ms,
                         ext=[float(x) for x in (npz["point_cloud"].max(0) - npz["point_cloud"].min(0)) * PUBLIC_SCALE],
                         methods={k: dict(cd=m["cd"], n=int(len(np.unique(m["ids"])))) for k, m in methods.items()}))
    json.dump(rows, open(os.path.join(DATA, "pred_official", cat + "_stats.json"), "w"))
    cds = np.array([x["cd"] for x in rows])
    print(f"{cat}: {len(rows)} samples | expert paths of the run vs public files: median {np.median(gt_check):.2f} mm (max {np.max(gt_check):.2f})")
    print(f"   maskplanner  chamfer median {np.median(cds):6.1f} mm | path count exact {100 * np.mean([x['n'] == x['n_gt'] for x in rows]):3.0f}%")
    for key in spec["baselines"]:
        have = [x for x in rows if key in x["methods"]]
        if have:
            print(f"   {key:12s} chamfer median {np.median([x['methods'][key]['cd'] for x in have]):6.1f} mm | path count exact "
                  f"{100 * np.mean([x['methods'][key]['n'] == x['n_gt'] for x in have]):3.0f}% | {len(have)} samples")
