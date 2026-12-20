"""Build per-sample outputs from the raw test predictions a training run saved (last_test_batch*.npy).

These are the network outputs behind the paper's figures. Only the postprocessing is run again here, with the
run's own config. Positions are converted from the run's normalisation to the one used by the public dataset files.

usage: uv run python from_run.py <run_dir> <category> <mm_per_unit_of_the_run> [out_subdir]
"""
import sys, os, glob, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("MASKPLANNER_WORK", os.path.join(HERE, "work"))   # holds code/, zenodo/, pred/, runs/
sys.path.insert(0, os.path.join(HERE, "stubs")); sys.path.insert(0, os.path.join(WORK, "code"))
os.chdir(os.path.join(WORK, "code"))
import numpy as np, torch
from utils.config import load_config
from utils.postprocessing import process_pred_stroke_masks_to_stroke_ids, process_stroke_segments

run, cat, run_scale = os.path.abspath(os.path.join(HERE, sys.argv[1])) if not os.path.isabs(sys.argv[1]) else sys.argv[1], sys.argv[2], float(sys.argv[3])
out_sub = sys.argv[4] if len(sys.argv) > 4 else "pred_official"
PUBLIC_SCALE = 776.1721217165386
r = run_scale / PUBLIC_SCALE
config = load_config(os.path.join(run, "config.yaml"))
for k, v in dict(n_pred_traj_points=None, traj_with_equally_spaced_points=None, per_segment_confidence=False,
                 smooth_target_stroke_masks=False, out_prototypes=None, equal_in_3d_space=False, out_bboxes=None).items():
    if k not in config: config[k] = v

root = glob.glob(os.path.join(WORK, "zenodo", "**", cat), recursive=True)[0]
NPZ = "preprocessed_orientnorm_weightOrient0.25_pcPoints5120_normalizationper-dataset776.17_pcOnlineSubFalse_TrajSamplingV20.05.npz"
out_dir = os.path.join(WORK, out_sub, cat); os.makedirs(out_dir, exist_ok=True)
timing_dir = os.path.join(WORK, "pred_rerun_timing", cat)

def scale(a):
    a = np.array(a, dtype=np.float32).reshape(-1, 6).copy(); a[:, :3] *= r; return a

n_done = 0
for f in sorted(glob.glob(os.path.join(run, "last_test_batch*.npy"))):
    d = np.load(f, allow_pickle=True).item()
    for k, n in enumerate(d["dirnames"]):
        src = os.path.join(root, n, "paintnet_preprocessed_sample", NPZ)
        if not os.path.exists(src): continue
        s = np.load(src)
        traj_pred, masks, scores = d["traj_pred"][k][None], d["pred_stroke_masks"][k][None], d["stroke_masks_scores"][k][None]
        ids = process_pred_stroke_masks_to_stroke_ids(masks, confidence_scores=scores, confidence_threshold=0.5)
        probs = torch.tensor(masks).sigmoid().numpy()[0]; conf = torch.tensor(scores).sigmoid().numpy()[0]
        p2 = probs.copy(); p2[conf < 0.5] = 0; mask_idx = np.argmax(p2, axis=0)
        _stdout = sys.stdout; sys.stdout = open(os.devnull, "w")
        try:
            f_traj, f_ids = process_stroke_segments(traj=traj_pred, stroke_ids=ids, config=config, segments_filtering_only=True)
            p_traj, p_ids = process_stroke_segments(traj=traj_pred, stroke_ids=ids, config=config)
        finally:
            sys.stdout = _stdout
        ms = None
        t = os.path.join(timing_dir, n + ".pkl")
        if os.path.exists(t): ms = pickle.load(open(t, "rb"))["ms"]
        pickle.dump(dict(name=n, pc=s["point_cloud"], gt=s["traj"], gt_ids=s["stroke_ids"],
                         segments=scale(traj_pred[0]).reshape(traj_pred.shape[1], -1), mask_probs=probs, mask_conf=conf,
                         mask_idx=mask_idx, seg_ids=ids[0], kept=(f_ids[0] != -1), path=scale(p_traj[0]), path_ids=p_ids[0],
                         ms=ms, run=os.path.basename(run)), open(os.path.join(out_dir, n + ".pkl"), "wb"))
        n_done += 1
print(cat, os.path.basename(run), "samples:", n_done)
