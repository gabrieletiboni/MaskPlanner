"""Run a MaskPlanner checkpoint on preprocessed PaintNet samples and store its outputs and timing.

The website takes the network outputs from the files saved by the paper's training runs (from_runs.py).
This script is only used to time the forward pass of those checkpoints:

usage: MASKPLANNER_RUN=<run folder> MASKPLANNER_PRED=pred_rerun_timing uv run python infer.py <category> [max_samples]
"""
import sys, os, glob, json, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("MASKPLANNER_WORK", os.path.join(HERE, "work"))   # holds code/, zenodo/, pred/, runs/
sys.path.insert(0, os.path.join(HERE, "stubs")); sys.path.insert(0, os.path.join(WORK, "code"))
os.chdir(os.path.join(WORK, "code"))
import numpy as np, torch, functools
torch.load = functools.partial(torch.load, weights_only=False)  # trusted local checkpoints
from models import get_model
from utils.config import load_config
from utils.postprocessing import process_pred_stroke_masks_to_stroke_ids, process_stroke_segments

cat = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
RUN = os.environ.get("MASKPLANNER_RUN", "pretrained_models/EBW7Q-S42")   # run folder: config.yaml + last_checkpoint.pth
config = load_config(os.path.join(RUN, "config.yaml"))
for k, v in dict(n_pred_traj_points=None, traj_with_equally_spaced_points=None, per_segment_confidence=False,
                 smooth_target_stroke_masks=False, out_prototypes=None, equal_in_3d_space=False).items():
    if k not in config: config[k] = v
for k, v in dict(out_bboxes=None, weight_scheduler_factor=0.1, weight_scheduler_freq=1600).items():
    if k not in config: config[k] = v
if config.task_name == "PaintNet2_v2": config.task_name = "MaskPlanner"   # the method's name at training time
device = "cpu"
ckpt = torch.load(os.path.join(RUN, "last_checkpoint.pth"), map_location=device)
try:
    model = get_model(config=config, which=config.model.backbone, io_type=config.task_name, device=device)
    model.load_state_dict(ckpt["model"], strict=True)
except Exception as e:
    print("retrocompatible backbone:", str(e)[:200])
    model = get_model(config=config, which=config.model.backbone + "_retrocompatible", io_type=config.task_name, device=device)
    model.load_state_dict(ckpt["model"], strict=True)
model.eval()
print("params:", sum(p.numel() for p in model.parameters()))

root = glob.glob(os.path.join(WORK, "zenodo", "**", cat), recursive=True)[0]
NPZ = "preprocessed_orientnorm_weightOrient0.25_pcPoints5120_normalizationper-dataset776.17_pcOnlineSubFalse_TrajSamplingV20.05.npz"
test = json.load(open(os.path.join(root, "test_split.json")))
names = [n for n in test if os.path.exists(os.path.join(root, n, "paintnet_preprocessed_sample", NPZ))]
if limit: names = names[:limit]
print(cat, "samples:", len(names), "of", len(test))
out_dir = os.path.join(WORK, os.environ.get("MASKPLANNER_PRED", "pred"), cat); os.makedirs(out_dir, exist_ok=True)

for i, n in enumerate(names):
    dst = os.path.join(out_dir, n + ".pkl")
    if os.path.exists(dst): continue
    s = np.load(os.path.join(root, n, "paintnet_preprocessed_sample", NPZ))
    pc = torch.tensor(s["point_cloud"], dtype=torch.float)[None].permute(0, 2, 1)
    with torch.no_grad():
        t0 = time.time(); traj_pred, masks, scores, _ = model(pc); ms = (time.time() - t0) * 1000
    traj_pred, masks, scores = traj_pred.numpy(), masks.numpy(), scores.numpy()
    ids = process_pred_stroke_masks_to_stroke_ids(masks, confidence_scores=scores, confidence_threshold=0.5)
    # which original mask index each contiguous id corresponds to
    probs = torch.tensor(masks).sigmoid().numpy()[0]; conf = torch.tensor(scores).sigmoid().numpy()[0]
    p2 = probs.copy(); p2[conf < 0.5] = 0; mask_idx = np.argmax(p2, axis=0)
    _stdout = sys.stdout; sys.stdout = open(os.devnull, "w")
    try:
        f_traj, f_ids = process_stroke_segments(traj=traj_pred, stroke_ids=ids, config=config, segments_filtering_only=True)
        p_traj, p_ids = process_stroke_segments(traj=traj_pred, stroke_ids=ids, config=config)
    finally:
        sys.stdout = _stdout
    pickle.dump(dict(name=n, pc=s["point_cloud"], gt=s["traj"], gt_ids=s["stroke_ids"],
                     segments=traj_pred[0], mask_probs=probs, mask_conf=conf, mask_idx=mask_idx,
                     seg_ids=ids[0], kept=(f_ids[0] != -1), path=p_traj[0], path_ids=p_ids[0], ms=ms),
                open(dst, "wb"))
    print(i, n, "segments", traj_pred.shape, "masks", masks.shape, "paths", len(np.unique(p_ids[0])), "gt", len(np.unique(s["stroke_ids"])), f"{ms:.0f}ms", flush=True)
