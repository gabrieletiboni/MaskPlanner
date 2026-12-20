"""Export samples to compact binaries for the website.

usage: uv run python export.py <category> <name> [<name> ...]
Writes ../public/data/<category>/<name>.bin
"""
import sys, os, json, pickle, glob
import numpy as np, trimesh, fast_simplification
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("MASKPLANNER_WORK", os.path.join(HERE, "work"))   # holds code/, zenodo/, runs/, pred_official/
OUT = os.path.join(HERE, "..", "public", "data")
PRED_DIR = "pred_official"   # outputs of the per-category runs used in the paper (see from_runs.py)
S = 776.1721217165386     # mm per normalised unit in the exported files
Q = 8000.0                # int16 quantisation: value = int / Q
W_ORIENT = 0.25
LAMBDA = 4
PAINT_EDGE_MM = 44.0
PAINT_RADIUS_MM = 110.0
TARGET_FACES = {"cuboids-v2": 3000, "windows-v2": 6000, "shelves-v2": 6000, "containers-v2": 30000}


def q16(a):
    a = np.asarray(a, dtype=np.float64)
    assert np.abs(a).max() < 32767 / Q, np.abs(a).max()
    return np.round(a * Q).astype("<i2")


def unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def pose6(a):
    """(…,6) network-space poses -> xyz + unit normal"""
    a = np.asarray(a, dtype=np.float64).copy()
    a[..., 3:] = unit(a[..., 3:] / W_ORIENT)
    return a


def relabel(ids):
    """contiguous ids ordered as they first appear"""
    out = np.full(len(ids), -1, dtype=np.int64); m = {}
    for i, v in enumerate(ids):
        if v < 0: continue
        if v not in m: m[v] = len(m)
        out[i] = m[v]
    return out


def simplify(mesh, target):
    v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces)
    m = trimesh.Trimesh(v, f, process=True)   # merge duplicate vertices
    v, f = m.vertices, m.faces
    if len(f) > target:
        v, f = fast_simplification.simplify(v.astype(np.float32), f, target_count=target, agg=7)
    m = trimesh.Trimesh(v, f, process=True)
    return np.asarray(m.vertices), np.asarray(m.faces)


def path_length(p, ids):
    tot = 0.0
    for i in np.unique(ids):
        q = p[ids == i, :3]
        tot += np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    return tot


def path_u(p, ids):
    """normalised progress of every waypoint: cumulative arc length, paths played in id order"""
    u = np.zeros(len(p)); tot = 0.0
    for i in range(int(ids.max()) + 1):
        idx = np.where(ids == i)[0]
        if len(idx) == 0: continue
        d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p[idx, :3], axis=0), axis=1))])
        u[idx] = tot + d; tot += d[-1]
    return u / max(tot, 1e-9)


def paint_times(pts, nrm, p, u, radius):
    """Illustrative deposition: a surface point is reached when a waypoint passes within `radius`
    of it while the gun faces that side of the surface. Returns per-point time in [0,1], inf if never."""
    tree = cKDTree(pts)
    def run(signed):
        t = np.full(len(pts), np.inf)
        for w in np.argsort(u):
            near = tree.query_ball_point(p[w, :3], radius)
            if not near: continue
            near = np.asarray(near)
            d = nrm[near] @ p[w, 3:6]
            ok = near[(d < -0.2) if signed else (np.abs(d) > 0.2)]
            t[ok] = np.minimum(t[ok], u[w])
        return t
    ts, ta = run(True), run(False)
    return ts if np.isfinite(ts).sum() >= 0.9 * np.isfinite(ta).sum() else ta


# categories with paths inside the object: elevations (degrees) to try for the starting camera direction
BEST_VIEW = {"containers-v2": [22, 42, 62, -22, -42, -62], "shelves-v2": [20]}
DEFAULT_VIEW = np.array([0.74, -0.58, 0.34])


def best_view(mv, mf, poses, elevations, n=400):
    """Camera direction from which most waypoints are not hidden by the object, if clearly better than the default."""
    rng = np.random.default_rng(0)
    p = poses[rng.choice(len(poses), min(n, len(poses)), replace=False)]
    start = p[:, :3] - p[:, 3:6] * 0.034
    hit = trimesh.ray.ray_triangle.RayMeshIntersector(trimesh.Trimesh(mv, mf, process=False))
    def seen(d):
        d = d / np.linalg.norm(d)
        return 1 - hit.intersects_any(start + d * 1e-3, np.tile(d, (len(start), 1))).mean()
    cands = [DEFAULT_VIEW] + [np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
                              for e in np.radians(elevations) for a in np.radians(np.arange(-38, 322, 45))]
    scores = [seen(c) for c in cands]
    i = int(np.argmax(scores))
    return [round(float(x), 3) for x in cands[i]] if scores[i] > scores[0] + 0.08 else None


def qt(t):
    out = np.full(len(t), 65535, dtype="<u2"); m = np.isfinite(t)
    out[m] = np.round(np.clip(t[m], 0, 1) * 65534).astype("<u2")
    return out


def export(cat, name):
    root = glob.glob(os.path.join(WORK, "zenodo", "**", cat), recursive=True)[0]
    mesh = trimesh.load(os.path.join(root, name, name + ".obj"), process=False, force="mesh")
    centroid = np.asarray(mesh.vertices).mean(0)
    mv, mf = simplify(mesh, TARGET_FACES[cat])
    mv = (mv - centroid) / S

    arrays = {}
    meta = {"name": name, "category": cat, "scale_mm": S, "q": Q}

    d = pickle.load(open(os.path.join(WORK, PRED_DIR, cat, name + ".pkl"), "rb"))
    lam = int(d.get("lam", LAMBDA))
    seg = pose6(d["segments"].reshape(-1, lam, 6))
    arrays["pc"] = q16(d["pc"])
    arrays["seg"] = q16(seg)                                   # K x lambda x 6
    arrays["seg_mask"] = d["mask_idx"].astype("u1")             # K  (argmax mask index, among confident masks)
    arrays["seg_kept"] = d["kept"].astype("u1")                 # K
    arrays["mask_prob"] = np.round(d["mask_probs"] * 255).astype("u1")   # N x K
    arrays["mask_conf"] = np.round(d["mask_conf"] * 255).astype("u1")    # N
    path, path_ids = pose6(d["path"]), relabel(d["path_ids"])
    gt, gt_ids = pose6(d["gt"]), relabel(d["gt_ids"])
    meta.update(model=d["run"], stages=True)
    if d.get("ms") is not None: meta["inference_ms"] = round(float(d["ms"]), 1)

    # the other methods of the paper's comparison: final output only
    meta["methods"] = {}
    for key, m in d.get("methods", {}).items():
        mp, mi = pose6(m["path"]), relabel(m["ids"])
        o = np.argsort(mi, kind="stable"); mp, mi = mp[o], mi[o]
        arrays["m_" + key] = q16(mp); arrays["m_" + key + "_id"] = mi.astype("u1")
        info = dict(model=m["run"], ordered=bool(m["ordered"]), n_paths=int(mi.max() + 1), n_waypoints=int(len(mp)),
                    chamfer_mm=round(float(m["cd"]), 1))
        if m["ordered"]: info["length_m"] = round(path_length(mp, mi) * S / 1000, 2)
        meta["methods"][key] = info

    if cat in BEST_VIEW:
        v = best_view(mv, mf, np.concatenate([path, gt]), BEST_VIEW[cat])
        if v is not None: meta["view"] = v

    o = np.argsort(path_ids, kind="stable"); path, path_ids = path[o], path_ids[o]
    o = np.argsort(gt_ids, kind="stable"); gt, gt_ids = gt[o], gt_ids[o]
    # paint is shown per vertex, so the surface is subdivided until its edges are short enough
    edge = PAINT_EDGE_MM / S
    while True:
        sv, sf = trimesh.remesh.subdivide_to_size(mv, mf, edge)
        tm = trimesh.Trimesh(sv, sf, process=True)
        if len(tm.vertices) <= 45000: break
        edge *= 1.25
    mv, mf = np.asarray(tm.vertices), np.asarray(tm.faces)
    pn = np.asarray(tm.vertex_normals)
    arrays["mesh_pos"] = q16(mv); arrays["mesh_idx"] = mf.astype("<u4" if len(mv) > 65535 else "<u2")
    u_p, u_g = path_u(path, path_ids), path_u(gt, gt_ids)
    arrays["path_u"] = qt(u_p); arrays["gt_u"] = qt(u_g)
    t_pred = paint_times(mv, pn, path, u_p, PAINT_RADIUS_MM / S)
    arrays["paint_t"] = qt(t_pred)
    arrays["paint_t_gt"] = qt(paint_times(mv, pn, gt, u_g, PAINT_RADIUS_MM / S))
    meta["paint_reach"] = round(float(np.isfinite(t_pred).mean()), 3)
    arrays["path"] = q16(path); arrays["path_id"] = path_ids.astype("u1")
    arrays["gt"] = q16(gt); arrays["gt_id"] = gt_ids.astype("u1")

    # stats
    t_gt, t_pr = cKDTree(gt[:, :3]), cKDTree(path[:, :3])
    cd = (np.mean(t_gt.query(path[:, :3])[0]) + np.mean(t_pr.query(gt[:, :3])[0])) / 2 * S
    meta.update(n_paths=int(path_ids.max() + 1), n_paths_gt=int(gt_ids.max() + 1),
                n_waypoints=int(len(path)), length_m=round(path_length(path, path_ids) * S / 1000, 2),
                length_gt_m=round(path_length(gt, gt_ids) * S / 1000, 2), chamfer_mm=round(float(cd), 1),
                bbox_mm=[round(float(x)) for x in (mv.max(0) - mv.min(0)) * S],
                n_tris=int(len(mf)))
    if "seg" in arrays:
        meta.update(K=int(arrays["seg"].shape[0]), lam=lam, N=int(arrays["mask_prob"].shape[0]),
                    n_kept=int(arrays["seg_kept"].sum()), n_masks_conf=int((d["mask_conf"] >= 0.5).sum()))

    # pack: [u32 header length][header json][pad to 4][buffers, each 4-aligned]
    header = {"meta": meta, "arrays": {}}
    blobs, off = [], 0
    for k, a in arrays.items():
        b = np.ascontiguousarray(a).tobytes()
        header["arrays"][k] = {"dtype": a.dtype.str.lstrip("<|"), "shape": list(a.shape), "offset": off, "length": len(b)}
        pad = (-len(b)) % 4
        blobs.append(b + b"\0" * pad); off += len(b) + pad
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((-len(hj)) % 4)
    os.makedirs(os.path.join(OUT, cat), exist_ok=True)
    dst = os.path.join(OUT, cat, name + ".bin")
    with open(dst, "wb") as f:
        f.write(np.uint32(len(hj)).tobytes()); f.write(hj)
        for b in blobs: f.write(b)
    meta["bytes"] = os.path.getsize(dst)
    return meta


if __name__ == "__main__":
    cat = sys.argv[1]
    for n in sys.argv[2:]:
        m = export(cat, n)
        print(json.dumps(m))
