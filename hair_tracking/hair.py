import os
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from sklearn.neighbors import KDTree
except Exception:
    KDTree = None

# PriorNet checkpoint path — pass via --priornet_checkpoint at runtime.
# Leave empty to force explicit specification (no silent fallback).
DEFAULT_PRIORNET_CKPT = ""

_PRIORNET_CACHE: Dict[Tuple[str, str, int], nn.Module] = {}



# -----------------------------
# Configs
# -----------------------------
@dataclass
class InferCfg:
    img_h: int = 960             # must match training resolution
    img_w: int = 1280            # must match training resolution


# -----------------------------
# Utils
# -----------------------------
def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

def _normalize2(v: np.ndarray, eps=1e-6) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.array([1.0, 0.0], np.float32)
    return (v / n).astype(np.float32)

def _bilinear_weights(x: float, y: float):
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    wx = x - x0
    wy = y - y0
    return x0, y0, x1, y1, wx, wy

def _sample_scalar(im: np.ndarray, x: float, y: float) -> float:
    # im: (H,W)
    H, W = im.shape[:2]
    x = _clamp(x, 0.0, W - 1.001)
    y = _clamp(y, 0.0, H - 1.001)
    x0, y0, x1, y1, wx, wy = _bilinear_weights(x, y)
    x0 = max(0, min(W - 1, x0)); x1 = max(0, min(W - 1, x1))
    y0 = max(0, min(H - 1, y0)); y1 = max(0, min(H - 1, y1))
    v00 = float(im[y0, x0]); v10 = float(im[y0, x1])
    v01 = float(im[y1, x0]); v11 = float(im[y1, x1])
    v0 = v00 * (1 - wx) + v10 * wx
    v1 = v01 * (1 - wx) + v11 * wx
    return v0 * (1 - wy) + v1 * wy

def _sample_vec2(im: np.ndarray, x: float, y: float) -> np.ndarray:
    # im: (H,W,2)
    vx = _sample_scalar(im[..., 0], x, y)
    vy = _sample_scalar(im[..., 1], x, y)
    return np.array([vx, vy], np.float32)

def _polyline_length(path: np.ndarray) -> float:
    if path is None or len(path) < 2:
        return 0.0
    return float(np.linalg.norm(path[1:] - path[:-1], axis=1).sum())

def _resample_polyline_by_step(path_xy: np.ndarray, step: float) -> np.ndarray:
    """
    path_xy: (N,2) in FULL coords
    step: arc-length step in pixels (FULL coords)
    returns: (M,2)
    """
    if path_xy is None or len(path_xy) < 2:
        return path_xy.copy() if path_xy is not None else np.zeros((0, 2), np.float32)
    step = float(max(step, 1e-6))

    d = np.linalg.norm(path_xy[1:] - path_xy[:-1], axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total < step:
        return path_xy[[0, -1]].copy()

    targets = np.arange(0.0, total + 1e-6, step, dtype=np.float32)
    out = []
    j = 0
    for t in targets:
        while j + 1 < len(s) and s[j + 1] < t:
            j += 1
        if j + 1 >= len(s):
            out.append(path_xy[-1])
            break
        s0, s1 = float(s[j]), float(s[j + 1])
        p0, p1 = path_xy[j], path_xy[j + 1]
        if s1 <= s0 + 1e-9:
            out.append(p0)
        else:
            a = (t - s0) / (s1 - s0)
            out.append((1 - a) * p0 + a * p1)
    return np.stack(out, axis=0).astype(np.float32)

def _nearest_index(path_xy: np.ndarray, pt_xy: Tuple[float, float]) -> int:
    if path_xy is None or len(path_xy) == 0:
        return 0
    p = np.array([float(pt_xy[0]), float(pt_xy[1])], np.float32)
    d2 = ((path_xy - p) ** 2).sum(axis=1)
    return int(np.argmin(d2))

def _truncate_path_forward_from_seed(path_full: np.ndarray, seed_full: Tuple[float, float], max_len: float) -> np.ndarray:
    """
    Find the point in path_full nearest to seed_full, then keep only the
    forward prefix whose cumulative arc-length <= max_len.
    """
    if path_full is None or len(path_full) < 2:
        return path_full

    max_len = float(max(5.0, max_len))
    k0 = _nearest_index(path_full, seed_full)

    p = path_full[k0:].copy()
    if len(p) < 2:
        return p

    acc = 0.0
    keep = [0]
    for i in range(1, len(p)):
        acc += float(np.linalg.norm(p[i] - p[i - 1]))
        if acc <= max_len:
            keep.append(i)
        else:
            break
    if len(keep) < 2:
        # keep at least two points to avoid degenerate path
        keep = [0, min(1, len(p) - 1)]
    return p[keep].astype(np.float32)

# -----------------------------
# Trajectory dedup/trim
# -----------------------------
def _path_full_from_result(res: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    res["path_ds_global"] stores (x/ds, y/ds). Recover FULL xy by * ds.
    """
    if res is None:
        return None
    path_g = res.get("path_ds_global", None)
    ds = float(res.get("ds", 1.0))
    if path_g is None or len(path_g) < 2:
        return None
    p = np.asarray(path_g, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 2:
        return None
    return (p * ds).astype(np.float32)


def _traj_len_full(path_full: Optional[np.ndarray]) -> float:
    if path_full is None or len(path_full) < 2:
        return 0.0
    return float(np.linalg.norm(path_full[1:] - path_full[:-1], axis=1).sum())


def _compute_tangents(path_xy: np.ndarray) -> np.ndarray:
    """
    path_xy: (N,2) in xy
    return:  (N,2) unit tangents (approx)
    """
    n = len(path_xy)
    if n == 0:
        return np.zeros((0, 2), np.float32)
    if n == 1:
        return np.array([[1.0, 0.0]], np.float32)

    t = np.zeros((n, 2), np.float32)
    for i in range(n):
        if i == 0:
            v = path_xy[1] - path_xy[0]
        elif i == n - 1:
            v = path_xy[-1] - path_xy[-2]
        else:
            v = path_xy[i + 1] - path_xy[i - 1]
        t[i] = _normalize2(v)
    return t


def _build_kdtree(points_xy: np.ndarray):
    if KDTree is None:
        return None
    if points_xy is None or len(points_xy) == 0:
        return None
    return KDTree(points_xy.astype(np.float32))


def _overlap_mask_tube(
    A_xy: np.ndarray,
    A_tan: np.ndarray,
    B_xy: np.ndarray,
    B_tan: np.ndarray,
    tube_r: float,
    dir_cos_thr: float,
    kdtree_B=None,
    brute_chunk: int = 2048,
) -> np.ndarray:
    """
    For each A point, mark True if within tube_r of B AND tangent alignment passes.
    Uses abs(dot) alignment to be sign-invariant (trace direction can be reversed).
    """
    if A_xy is None or len(A_xy) == 0 or B_xy is None or len(B_xy) == 0:
        return np.zeros((0,), dtype=bool)

    A_xy = A_xy.astype(np.float32)
    B_xy = B_xy.astype(np.float32)
    A_tan = A_tan.astype(np.float32)
    B_tan = B_tan.astype(np.float32)

    out = np.zeros((len(A_xy),), dtype=bool)
    r = float(max(1e-6, tube_r))

    # KDTree fast path
    if kdtree_B is not None:
        inds_list = kdtree_B.query_radius(A_xy, r=r)
        for i, inds in enumerate(inds_list):
            if inds is None or len(inds) == 0:
                continue
            ai = A_tan[i]
            # any neighbor aligned?
            ok = False
            for j in inds:
                if abs(float(ai @ B_tan[int(j)])) >= dir_cos_thr:
                    ok = True
                    break
            out[i] = ok
        return out

    # brute force fallback (chunked)
    Bt = B_tan
    for i0 in range(0, len(A_xy), brute_chunk):
        a = A_xy[i0:i0 + brute_chunk]  # (C,2)
        at = A_tan[i0:i0 + brute_chunk]
        # squared distances (C,M)
        # (C,1,2) - (1,M,2) -> (C,M,2)
        d2 = ((a[:, None, :] - B_xy[None, :, :]) ** 2).sum(axis=2)
        close = d2 <= (r * r)
        for ii in range(close.shape[0]):
            js = np.where(close[ii])[0]
            if js.size == 0:
                continue
            ai = at[ii]
            # alignment check
            dots = np.abs((Bt[js] @ ai).astype(np.float32))
            out[i0 + ii] = bool(np.any(dots >= dir_cos_thr))
    return out


def _trim_path_by_overlap_runs(
    path_full: np.ndarray,
    tube_mask_on_samples: np.ndarray,
    sample_step: float,
    min_run_len: float,
    prefer_prefix_keep: bool = True,
) -> Optional[np.ndarray]:
    """
    path_full: resampled path at sample_step (xy)
    tube_mask_on_samples: bool mask aligned with path_full
    Strategy:
      - only remove overlap-runs whose run_len >= min_run_len
      - keep a single continuous remaining segment:
         * prefer the earliest segment (prefix) if prefer_prefix_keep
         * otherwise keep the longest
    """
    if path_full is None or len(path_full) < 2:
        return None
    if tube_mask_on_samples is None or len(tube_mask_on_samples) != len(path_full):
        return path_full

    step = float(max(1e-6, sample_step))
    min_run = float(max(0.0, min_run_len))

    # decide which overlap runs to actually remove
    remove = np.zeros((len(path_full),), dtype=bool)
    i = 0
    n = len(path_full)
    while i < n:
        if not tube_mask_on_samples[i]:
            i += 1
            continue
        j = i
        while j < n and tube_mask_on_samples[j]:
            j += 1
        run_len = float((j - i) * step)
        if run_len >= min_run:
            remove[i:j] = True
        i = j

    keep = ~remove
    if int(np.sum(keep)) < 2:
        return None

    # find keep segments
    segs = []
    i = 0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j < n and keep[j]:
            j += 1
        segs.append((i, j))  # [i, j)
        i = j

    if len(segs) == 0:
        return None

    # choose segment
    if prefer_prefix_keep:
        # first segment
        s0, e0 = segs[0]
        chosen = (s0, e0)
    else:
        # longest
        lengths = [e - s for (s, e) in segs]
        k = int(np.argmax(lengths))
        chosen = segs[k]

    s, e = chosen
    if e - s < 2:
        return None
    return path_full[s:e].astype(np.float32)


def dedup_and_trim_trajectories(
    results: List[Optional[Dict[str, Any]]],
    seeds_full: List[Tuple[float, float]],
    scores: Optional[List[float]],
    cfg: InferCfg,
    n_pos: int,
    W0: int,
    H0: int,
    *,
    enable: bool = True,
    tube_r_full: float = 10.0,
    sample_step_full: float = 2.0,
    dir_gate_deg: float = 25.0,
    overlap_ratio_thr: float = 0.70,
    overlap_len_thr_full: float = 80.0,
    trim_min_run_full: float = 30.0,
    prefer_prefix_keep: bool = True,
) -> List[Optional[Dict[str, Any]]]:
    """
    Dedup policy (candidate vs accepted-high-score):
      - Compute overlap length using tube + direction gate.
      - If overlap_len >= overlap_len_thr AND overlap_len / min(len_i,len_j) >= overlap_ratio_thr:
            suppress candidate (keep only accepted)
        else:
            trim candidate by removing long overlap runs (>= trim_min_run_full)
            and keep one remaining segment (prefix or longest).

    NOTE:
      - This runs AFTER stage-1 trajectories exist and BEFORE negative points generation.
      - It modifies results in-place and returns it.
    """
    if (not enable) or results is None or len(results) == 0:
        return results

    # build per-trajectory data
    traj = []
    for i, res in enumerate(results):
        if res is None:
            continue
        if bool(res.get("short_only", False)):
            continue
        path_full = _path_full_from_result(res)
        if path_full is None or len(path_full) < 2:
            continue

        L = _traj_len_full(path_full)
        if L <= 1e-3:
            continue

        seed_score = 1.0
        if scores is not None and i < len(scores) and scores[i] is not None:
            seed_score = float(scores[i])

        sc = float(seed_score * math.log1p(max(0.0, L)))

        mn = np.min(path_full, axis=0)
        mx = np.max(path_full, axis=0)
        bbox = (float(mn[0] - tube_r_full), float(mn[1] - tube_r_full),
                float(mx[0] + tube_r_full), float(mx[1] + tube_r_full))

        traj.append({
            "i": i,
            "score": sc,
            "len": L,
            "bbox": bbox,
        })
        res["traj_score"] = sc
        res["traj_len_full"] = L

    if len(traj) <= 1:
        return results

    traj.sort(key=lambda d: (-d["score"], -d["len"], d["i"]))
    accepted: List[int] = []

    cos_thr = float(math.cos(math.radians(float(dir_gate_deg))))
    tube_r = float(tube_r_full)
    step = float(sample_step_full)

    # cache sampled + tangents + kdtree for accepted
    cache = {}

    def _get_cached(i: int):
        if i in cache:
            return cache[i]
        res = results[i]
        if res is None:
            cache[i] = None
            return None
        path_full0 = _path_full_from_result(res)
        if path_full0 is None or len(path_full0) < 2:
            cache[i] = None
            return None

        # dense sample for overlap evaluation (smaller step)
        samp = _resample_polyline_by_step(path_full0, step)
        if samp is None or len(samp) < 2:
            cache[i] = None
            return None
        tan = _compute_tangents(samp)
        tree = _build_kdtree(samp)
        cache[i] = (samp, tan, tree)
        return cache[i]

    def _bbox_intersect(b1, b2) -> bool:
        x1a, y1a, x2a, y2a = b1
        x1b, y1b, x2b, y2b = b2
        if x2a < x1b or x2b < x1a:
            return False
        if y2a < y1b or y2b < y1a:
            return False
        return True

    for item in traj:
        i = int(item["i"])
        if results[i] is None:
            continue

        # compare to accepted (higher score)
        killed = False
        for j in accepted:
            if results[i] is None:
                killed = True
                break
            if results[j] is None:
                continue

            # quick bbox reject
            b1 = item["bbox"]
            b2 = traj[[t["i"] for t in traj].index(j)]["bbox"] if False else None
            # cheaper: compute bbox from results[j] on the fly
            pj = _path_full_from_result(results[j])
            if pj is None or len(pj) < 2:
                continue
            mn = np.min(pj, axis=0); mx = np.max(pj, axis=0)
            b2 = (float(mn[0] - tube_r), float(mn[1] - tube_r),
                  float(mx[0] + tube_r), float(mx[1] + tube_r))

            if not _bbox_intersect(b1, b2):
                continue

            ci = _get_cached(i)
            cj = _get_cached(j)
            if ci is None or cj is None:
                continue

            A_xy, A_tan, _ = ci
            B_xy, B_tan, treeB = cj

            # overlap mask on candidate i
            mask_i = _overlap_mask_tube(
                A_xy, A_tan, B_xy, B_tan,
                tube_r=tube_r, dir_cos_thr=cos_thr, kdtree_B=treeB
            )
            if mask_i is None or len(mask_i) == 0:
                continue

            overlap_len = float(np.sum(mask_i) * step)
            len_i = float(_traj_len_full(_path_full_from_result(results[i])))
            len_j = float(_traj_len_full(pj))
            len_min = float(max(1e-6, min(len_i, len_j)))
            overlap_ratio = float(overlap_len / len_min)

            # decide duplicate
            is_dup = (overlap_len >= float(overlap_len_thr_full)) and (overlap_ratio >= float(overlap_ratio_thr))

            if is_dup:
                # suppress candidate i (accepted j kept)
                results[i] = None
                killed = True
                break

            # else: trim candidate i by removing long overlap runs
            path_i_full = _path_full_from_result(results[i])
            if path_i_full is None or len(path_i_full) < 2:
                results[i] = None
                killed = True
                break

            # operate on the same sampled path A_xy (already at sample_step_full)
            trimmed = _trim_path_by_overlap_runs(
                path_full=A_xy,  # sampled path
                tube_mask_on_samples=mask_i,
                sample_step=step,
                min_run_len=float(trim_min_run_full),
                prefer_prefix_keep=bool(prefer_prefix_keep),
            )
            if trimmed is None or _traj_len_full(trimmed) < float(cfg.min_path_len_px):
                seed_f = seeds_full[i]
                results[i]["pos_points"] = [[float(seed_f[0]), float(seed_f[1])]]
                results[i]["path_ds_global"] = []
                results[i]["neg_points"] = []
                results[i]["short_only"] = True
                cache.pop(i, None)
                killed = False
                break

            # rebuild prompts from trimmed path (FULL)
            path_ds_full = _resample_polyline_by_step(trimmed, float(cfg.ds_full))
            seed_f = seeds_full[i]
            pos_points = _select_pos_points(seed_f, path_ds_full, int(n_pos))
            pos_points = [
                [float(_clamp(x, 0.0, W0 - 1.0)), float(_clamp(y, 0.0, H0 - 1.0))]
                for x, y in pos_points
            ]
            ds = float(cfg.ds_full)
            path_ds_global = [[float(p[0] / ds), float(p[1] / ds)] for p in path_ds_full]

            results[i]["pos_points"] = pos_points
            results[i]["path_ds_global"] = path_ds_global
            results[i]["ds"] = ds

            # refresh cache for i
            cache.pop(i, None)

        if (not killed) and results[i] is not None and (not bool(results[i].get("short_only", False))):
            accepted.append(i)

    return results

# -----------------------------
# Heatmap renderer (fast patch)
# -----------------------------
class GaussianHeatmap:
    def __init__(self, sigma: float):
        self.sigma = float(sigma)
        k = int(round(6.0 * self.sigma))
        k = max(k, 3)
        if k % 2 == 0:
            k += 1
        self.ksize = k
        r = k // 2
        xs, ys = np.meshgrid(np.arange(-r, r + 1, dtype=np.float32),
                             np.arange(-r, r + 1, dtype=np.float32))
        d2 = xs * xs + ys * ys
        self.kernel = np.exp(-0.5 * d2 / (self.sigma ** 2)).astype(np.float32)

    def render(self, H: int, W: int, x: float, y: float) -> np.ndarray:
        hm = np.zeros((H, W), np.float32)
        cx = int(round(x))
        cy = int(round(y))
        r = self.ksize // 2

        x0 = cx - r; x1 = cx + r + 1
        y0 = cy - r; y1 = cy + r + 1

        kx0 = 0; ky0 = 0
        kx1 = self.ksize; ky1 = self.ksize

        if x0 < 0:
            kx0 = -x0; x0 = 0
        if y0 < 0:
            ky0 = -y0; y0 = 0
        if x1 > W:
            kx1 = self.ksize - (x1 - W); x1 = W
        if y1 > H:
            ky1 = self.ksize - (y1 - H); y1 = H

        if x0 >= x1 or y0 >= y1:
            return hm

        hm[y0:y1, x0:x1] = self.kernel[ky0:ky1, kx0:kx1]
        return hm


# -----------------------------
# Model loader
# -----------------------------
def _get_priornet(ckpt_path: str, device: str, base: int = 32) -> nn.Module:
    key = (ckpt_path, device, int(base))
    if key in _PRIORNET_CACHE:
        return _PRIORNET_CACHE[key]

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"[PriorNet] ckpt not found: {ckpt_path}")

    dev = torch.device(device)
    model = PriorUNet(in_ch=4, base=int(base), out_ch=5).to(dev)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    _PRIORNET_CACHE[key] = model
    return model


# -----------------------------
# Field prediction (batched)
# -----------------------------
@torch.no_grad()
def _predict_batch_fields(
    model: nn.Module,
    rgb_net_f01: np.ndarray,            # (Hnet,Wnet,3) float32 [0,1], RGB
    seeds_net: List[Tuple[float, float]],
    cfg: InferCfg,
    device: str,
) -> List[Dict[str, np.ndarray]]:
    """
    Return list aligned with seeds_net:
      {"P":(H,W), "t":(H,W,2), "c":(H,W)}
    """
    Ht, Wt = cfg.img_h, cfg.img_w
    dev = torch.device(device)

    # image tensor once
    img_t = torch.from_numpy(rgb_net_f01).permute(2, 0, 1).contiguous().to(dev)  # (3,H,W)

    hm_render = GaussianHeatmap(cfg.hm_sigma)
    outs: List[Dict[str, np.ndarray]] = []

    BMAX = 16
    for i0 in range(0, len(seeds_net), BMAX):
        chunk = seeds_net[i0:i0 + BMAX]
        bsz = len(chunk)

        hms = []
        for (x, y) in chunk:
            hm = hm_render.render(Ht, Wt, x, y) * float(cfg.hm_gain)
            hms.append(hm)
        hm_t = torch.from_numpy(np.stack(hms, 0)).to(dev).unsqueeze(1)  # (B,1,H,W)

        img_bt = img_t.unsqueeze(0).repeat(bsz, 1, 1, 1)               # (B,3,H,W)
        inp = torch.cat([img_bt, hm_t], dim=1)                         # (B,4,H,W)

        pred = model(inp).detach().cpu().numpy()                       # (B,5,H,W)
        for b in range(bsz):
            out = pred[b]
            P = 1.0 / (1.0 + np.exp(-out[0]))
            t = out[2:4].transpose(1, 2, 0).astype(np.float32)
            t = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-6)
            c = 1.0 / (1.0 + np.exp(-out[4]))
            outs.append({"P": P.astype(np.float32), "t": t, "c": c.astype(np.float32)})

    return outs


def _compute_crop_wh(W0: int, H0: int, cfg: InferCfg, scale: float) -> Tuple[int, int]:
    """
    Compute crop size (cw,ch) in FULL coords, keeping net aspect ratio.
    """
    scale = float(_clamp(scale, 0.2, 1.0))
    ratio = float(cfg.img_w) / float(cfg.img_h)  # e.g. 768/576=1.333...

    bw = int(round(W0 * scale))
    bh = int(round(H0 * scale))

    cw = min(bw, int(round(bh * ratio)))
    ch = int(round(cw / ratio))

    cw = int(_clamp(cw, 64, W0))
    ch = int(_clamp(ch, 64, H0))

    if ch > H0:
        ch = H0
        cw = int(_clamp(int(round(ch * ratio)), 64, W0))
    if cw > W0:
        cw = W0
        ch = int(_clamp(int(round(cw / ratio)), 64, H0))

    return cw, ch


def _make_seed_patch_rgb_net(
    rgb_full: np.ndarray,              # (H0,W0,3) uint8 RGB
    seed_full: Tuple[float, float],    # (x,y) in FULL
    cfg: InferCfg,
    crop_scale: float,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int, int, int], Tuple[float, float]]:
    """
    Returns:
      rgb_net_f01: (cfg.img_h,cfg.img_w,3) float32 [0,1]
      seed_net:    (x,y) in NET coords
      crop_box:    (x0,y0,cw,ch) in FULL coords
      net_scale:   (sx,sy) where x_net=(x_full-x0)*sx ; sx=cfg.img_w/cw
    """
    H0, W0 = rgb_full.shape[:2]
    xf, yf = float(seed_full[0]), float(seed_full[1])

    cw, ch = _compute_crop_wh(W0, H0, cfg, crop_scale)

    x0 = int(round(xf - 0.5 * cw))
    y0 = int(round(yf - 0.5 * ch))
    x0 = int(_clamp(x0, 0, W0 - cw))
    y0 = int(_clamp(y0, 0, H0 - ch))

    patch = rgb_full[y0:y0 + ch, x0:x0 + cw, :]
    rgb_net = cv2.resize(patch, (cfg.img_w, cfg.img_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

    sx = float(cfg.img_w) / float(cw)
    sy = float(cfg.img_h) / float(ch)

    seed_net = ((xf - float(x0)) * sx, (yf - float(y0)) * sy)
    return rgb_net, seed_net, (x0, y0, cw, ch), (sx, sy)


@torch.no_grad()
def _predict_fields_for_patches(
    model: nn.Module,
    rgb_net_list_f01: List[np.ndarray],                 # list of (H,W,3) float32[0,1]
    seeds_net: List[Tuple[float, float]],
    cfg: InferCfg,
    device: str,
) -> List[Dict[str, np.ndarray]]:
    """
    Like _predict_batch_fields but each item has its own rgb.
    """
    assert len(rgb_net_list_f01) == len(seeds_net)
    if len(seeds_net) == 0:
        return []

    dev = torch.device(device)
    Ht, Wt = cfg.img_h, cfg.img_w
    hm_render = GaussianHeatmap(cfg.hm_sigma)

    outs: List[Dict[str, np.ndarray]] = []
    BMAX = 16

    for i0 in range(0, len(seeds_net), BMAX):
        chunk_rgb = rgb_net_list_f01[i0:i0 + BMAX]
        chunk_seed = seeds_net[i0:i0 + BMAX]
        bsz = len(chunk_seed)

        imgs = np.stack(chunk_rgb, axis=0)  # (B,H,W,3)
        img_bt = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(dev)

        hms = []
        for (x, y) in chunk_seed:
            hm = hm_render.render(Ht, Wt, float(x), float(y)) * float(cfg.hm_gain)
            hms.append(hm)
        hm_t = torch.from_numpy(np.stack(hms, 0)).to(dev).unsqueeze(1)  # (B,1,H,W)

        inp = torch.cat([img_bt, hm_t], dim=1)  # (B,4,H,W)
        pred = model(inp).detach().cpu().numpy()

        for b in range(bsz):
            out = pred[b]
            P = 1.0 / (1.0 + np.exp(-out[0]))
            t = out[2:4].transpose(1, 2, 0).astype(np.float32)
            t = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-6)
            c = 1.0 / (1.0 + np.exp(-out[4]))
            outs.append({"P": P.astype(np.float32), "t": t, "c": c.astype(np.float32)})

    return outs


def _score_path_candidate(P: np.ndarray, c: np.ndarray, path_net: np.ndarray, sx: float, sy: float) -> float:
    """
    Score a traced path candidate. Higher is better.
    sx/sy are NET-per-FULL scales for this crop (sx=net_w/cw).
    """
    if path_net is None or len(path_net) < 2:
        return -1e9

    acc = 0.0
    for p in path_net:
        acc += _sample_scalar(P, float(p[0]), float(p[1])) * _sample_scalar(c, float(p[0]), float(p[1]))
    mean_pc = acc / float(len(path_net))

    path_full = np.stack([path_net[:, 0] / float(sx), path_net[:, 1] / float(sy)], axis=1).astype(np.float32)
    length_full = _polyline_length(path_full)

    return float(mean_pc * math.log1p(max(0.0, length_full)))


# -----------------------------
# Tracing
# -----------------------------
def _snap_to_peak(P: np.ndarray, x: float, y: float, r: int, use_pc: bool, c: Optional[np.ndarray]) -> Tuple[float, float]:
    H, W = P.shape
    xi = int(round(x)); yi = int(round(y))
    bestx, besty = float(x), float(y)
    bestv = -1e9
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            xx = xi + dx; yy = yi + dy
            if 0 <= xx < W and 0 <= yy < H:
                v = float(P[yy, xx])
                if use_pc and c is not None:
                    v *= float(c[yy, xx])
                if v > bestv:
                    bestv = v
                    bestx, besty = float(xx), float(yy)
    return bestx, besty


def _recenter(P: np.ndarray, t: np.ndarray, c: np.ndarray,
              p1: np.ndarray, d_prev: np.ndarray,
              rn: int, cfg: InferCfg, step_idx: int) -> np.ndarray:
    n = np.array([-d_prev[1], d_prev[0]], np.float32)

    sigma_u = float(cfg.recenter_sigma_u)
    best = None
    bestv = -1e9

    for u in range(-rn, rn + 1):
        q = p1 + float(u) * n
        qx, qy = float(q[0]), float(q[1])

        vP = _sample_scalar(P, qx, qy)
        vC = _sample_scalar(c, qx, qy)

        tq = _normalize2(_sample_vec2(t, qx, qy))
        dot = float(tq @ d_prev)
        if bool(cfg.directed_t):
            align = max(0.0, dot)              # directed alignment
        else:
            align = abs(dot)                   # sign-invariant

        wu = math.exp(-0.5 * (float(u) / (sigma_u + 1e-6)) ** 2)

        score = (vP * vC) * (0.25 + 0.75 * align) * wu
        if score > bestv:
            bestv = score
            best = q

    return best if best is not None else p1


def _trace_one_direction(P: np.ndarray, t: np.ndarray, c: np.ndarray,
                         p0: Tuple[float, float],
                         dir0: np.ndarray,
                         cfg: InferCfg) -> np.ndarray:
    H, W = P.shape
    path = [np.array([p0[0], p0[1]], np.float32)]
    d_prev = _normalize2(dir0)

    cos_min = math.cos(math.radians(float(cfg.max_turn_deg)))

    for step_idx in range(int(cfg.max_steps)):
        p = path[-1]
        x, y = float(p[0]), float(p[1])
        if not (1.0 <= x < W - 2.0 and 1.0 <= y < H - 2.0):
            break

        pval = _sample_scalar(P, x, y)
        cval = _sample_scalar(c, x, y)
        if pval < float(cfg.tauP) or cval < float(cfg.tauC):
            break

        d_local = _normalize2(_sample_vec2(t, x, y))

        # local sign fix: keep consistent with current direction
        if float(d_local @ d_prev) < 0.0:
            d_local = -d_local

        beta = float(cfg.dir_inertia)
        d = _normalize2(beta * d_prev + (1.0 - beta) * d_local)

        # turning constraint
        turn_dot = float(d @ d_prev)
        if bool(cfg.directed_t):
            if turn_dot < cos_min:
                break
        else:
            if abs(turn_dot) < cos_min:
                break

        d_prev = d

        # adaptive rn: decay with steps; also shrink when c is low (cross/junction tends to lower c)
        rn_eff = int(round(cfg.rn_net - (cfg.rn_net - cfg.rn_min) * min(1.0, step_idx / float(cfg.rn_decay_steps))))
        rn_eff = max(int(cfg.rn_min), rn_eff)
        rn_eff = max(int(cfg.rn_min), int(round(rn_eff * (0.5 + 0.5 * float(cval)))))  # cval in [0,1]

        p1 = p + float(cfg.step_net) * d
        p2 = _recenter(P, t, c, p1, d_prev, rn_eff, cfg, step_idx)

        # segment continuity check: p -> p2
        m = int(cfg.seg_score_samples)
        acc = 0.0
        for s in range(1, m + 1):
            a = s / float(m + 1)
            qq = (1 - a) * p + a * p2
            qx, qy = float(qq[0]), float(qq[1])
            vP = _sample_scalar(P, qx, qy)
            vC = _sample_scalar(c, qx, qy)

            tq = _normalize2(_sample_vec2(t, qx, qy))
            dot = float(tq @ d_prev)
            if bool(cfg.directed_t):
                align = max(0.0, dot)
            else:
                align = abs(dot)

            acc += (vP * vC) * (0.25 + 0.75 * align)

        mean_score = acc / float(m)
        if mean_score < float(cfg.seg_score_tau):
            break

        path.append(p2)

    return np.stack(path, axis=0).astype(np.float32)


def _trace_select_one_direction(P: np.ndarray, t: np.ndarray, c: np.ndarray,
                                seed_net: Tuple[float, float],
                                cfg: InferCfg) -> np.ndarray:
    """
    Trace both directions from seed but do NOT stitch; return the higher-scoring
    half-path only. More stable at crossings/junctions.
    """
    p0 = _snap_to_peak(P, seed_net[0], seed_net[1], int(cfg.snap_r_net),
                       use_pc=bool(cfg.use_pc_score), c=c)

    d0 = _normalize2(_sample_vec2(t, p0[0], p0[1]))

    path1 = _trace_one_direction(P, t, c, p0, d0, cfg)
    path2 = _trace_one_direction(P, t, c, p0, -d0, cfg)

    def _score_local(path_net: np.ndarray) -> float:
        if path_net is None or len(path_net) < 2:
            return -1e18
        acc = 0.0
        for p in path_net:
            acc += _sample_scalar(P, float(p[0]), float(p[1])) * _sample_scalar(c, float(p[0]), float(p[1]))
        mean_pc = acc / float(len(path_net))
        length = float(_polyline_length(path_net))
        return float(mean_pc * math.log1p(max(0.0, length)))

    s1 = _score_local(path1)
    s2 = _score_local(path2)

    # prefer higher score; tie-break with longer length
    if s2 > s1:
        return path2.astype(np.float32)
    return path1.astype(np.float32)


def _trace_bidirectional(P: np.ndarray, t: np.ndarray, c: np.ndarray,
                         seed_net: Tuple[float, float],
                         cfg: InferCfg) -> np.ndarray:
    """
    Bidirectional trace (fallback). Not used when cfg.select_one_direction=True.
    """
    p0 = _snap_to_peak(P, seed_net[0], seed_net[1], int(cfg.snap_r_net),
                       use_pc=bool(cfg.use_pc_score), c=c)

    d0 = _normalize2(_sample_vec2(t, p0[0], p0[1]))
    fwd = _trace_one_direction(P, t, c, p0, d0, cfg)
    bwd = _trace_one_direction(P, t, c, p0, -d0, cfg)

    if len(bwd) > 1:
        bwd_rev = bwd[::-1].copy()[:-1]
    else:
        bwd_rev = bwd
    path = np.concatenate([bwd_rev, fwd], axis=0)

    if len(path) >= 2:
        keep = [0]
        for i in range(1, len(path)):
            if np.linalg.norm(path[i] - path[keep[-1]]) > 0.25:
                keep.append(i)
        path = path[keep]
    return path.astype(np.float32)


# -----------------------------
# Pos/Neg point selection
# -----------------------------
def _select_pos_points(seed_full: Tuple[float, float], path_ds_full: np.ndarray, n_pos: int) -> List[List[float]]:
    """
    Return n_pos points in FULL coords. Always include seed first.
    """
    pts: List[List[float]] = [[float(seed_full[0]), float(seed_full[1])]]
    if path_ds_full is None or len(path_ds_full) == 0 or n_pos <= 1:
        return pts

    k = max(0, int(n_pos) - 1)
    if k == 0:
        return pts

    if len(path_ds_full) == 1:
        for _ in range(k):
            pts.append([float(path_ds_full[0, 0]), float(path_ds_full[0, 1])])
        return pts

    idxs = np.linspace(0, len(path_ds_full) - 1, num=k, dtype=np.int32)
    for idx in idxs:
        p = path_ds_full[int(idx)]
        pts.append([float(p[0]), float(p[1])])

    return pts[:int(n_pos)]


def _gen_neg_points_from_other_trajectories(
    all_prompts_results: List[Optional[Dict[str, Any]]],
    current_idx: int,
    current_seed: Tuple[float, float],
    neg_radius_full: float,
    max_neg: int = 32,
) -> List[List[float]]:
    """
    Generate negative points for the current trajectory from other trajectories' pos points.
    """
    negs: List[List[float]] = []
    cx, cy = float(current_seed[0]), float(current_seed[1])

    for i, other_result in enumerate(all_prompts_results):
        if i == current_idx or other_result is None:
            continue
        if bool(other_result.get("short_only", False)):
            continue
        other_pos_points = other_result.get('pos_points', [])
        if len(other_pos_points) == 0:
            continue

        is_nearby = False
        for (ox, oy) in other_pos_points:
            dist = math.sqrt((ox - cx)**2 + (oy - cy)**2)
            if dist < neg_radius_full:
                is_nearby = True
                break

        if is_nearby:
            for (ox, oy) in other_pos_points:
                dist = math.sqrt((ox - cx)**2 + (oy - cy)**2)
                if dist > 5.0:
                    negs.append([float(ox), float(oy)])
                    if len(negs) >= max_neg:
                        return negs

    return negs


# ============================================================
# Public API: generate_prompts
# ============================================================
def generate_prompts(
    image_bgr: np.ndarray,
    seeds_full: List[Tuple[float, float]],
    scores: Optional[List[float]] = None,
    n_pos: int = 5,
    neg_radius_full: float = 150,
    *,
    ckpt_path: str = DEFAULT_PRIORNET_CKPT,
    device: str = "cuda:0",
    base: int = 32,
    ds_full: float = 12.0,
    tauP: Optional[float] = None,
    tauC: Optional[float] = None,
    use_seed_crop: bool = True,
    crop_scales: Tuple[float, ...] = (0.60, 0.90),
    dedup_enable: bool = True,
    dedup_tube_r_full: float = 17.0,
    dedup_sample_step_full: float = 2.0,
    dedup_dir_gate_deg: float = 22.0,
    dedup_overlap_ratio_thr: float = 0.63,
    dedup_overlap_len_thr_full: float = 105.0,
    dedup_trim_min_run_full: float = 33.0,
    dedup_prefer_prefix_keep: bool = True,

) -> List[Optional[Dict[str, Any]]]:

    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise ValueError("image_bgr must be a numpy array")
    if not ckpt_path:
        raise ValueError(
            "PriorNet checkpoint path is required. "
            "Pass it via the 'ckpt_path' argument or --priornet_checkpoint."
        )
    if seeds_full is None:
        seeds_full = []
    H0, W0 = image_bgr.shape[:2]
    if len(seeds_full) == 0:
        return []

    cfg = InferCfg(ds_full=float(ds_full))
    if tauP is not None:
        cfg.tauP = float(tauP)
    if tauC is not None:
        cfg.tauC = float(tauC)

    model = _get_priornet(ckpt_path, device=device, base=int(base))
    rgb_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    seeds_full_clamped: List[Tuple[float, float]] = []
    for (xf, yf) in seeds_full:
        xf = float(_clamp(float(xf), 0.0, W0 - 1.0))
        yf = float(_clamp(float(yf), 0.0, H0 - 1.0))
        seeds_full_clamped.append((xf, yf))

    results: List[Optional[Dict[str, Any]]] = [None] * len(seeds_full_clamped)

    # -----------------------------
    # Stage 1: trace all trajectories (pos points only, no neg points yet)
    # -----------------------------
    if bool(use_seed_crop):
        scales = tuple(float(s) for s in crop_scales) if (crop_scales is not None and len(crop_scales) > 0) else (0.75,)
        scales = tuple(_clamp(s, 0.25, 1.0) for s in scales)

        for i, seed_f in enumerate(seeds_full_clamped):
            rgb_net_list: List[np.ndarray] = []
            seeds_net_list: List[Tuple[float, float]] = []
            meta_list: List[Tuple[int, int, int, int, float, float]] = []

            for sc in scales:
                rgb_net, seed_net, (x0, y0, cw, ch), (sx, sy) = _make_seed_patch_rgb_net(
                    rgb_full, seed_f, cfg, sc
                )
                rgb_net_list.append(rgb_net)
                seeds_net_list.append(seed_net)
                meta_list.append((x0, y0, cw, ch, sx, sy))

            fields_list = _predict_fields_for_patches(model, rgb_net_list, seeds_net_list, cfg, device=device)

            best_score = -1e18
            best_pack = None

            for (fields, seed_n, meta) in zip(fields_list, seeds_net_list, meta_list):
                P = fields["P"]
                t = fields["t"]
                c = fields["c"]
                x0, y0, cw, ch, sx, sy = meta

                if bool(cfg.select_one_direction):
                    path_net = _trace_select_one_direction(P, t, c, seed_n, cfg)
                else:
                    path_net = _trace_bidirectional(P, t, c, seed_n, cfg)

                path_full = np.stack([
                    path_net[:, 0] / sx + float(x0),
                    path_net[:, 1] / sy + float(y0)
                ], axis=1).astype(np.float32)

                path_full = _truncate_path_forward_from_seed(path_full, seed_f, float(cfg.pos_max_len_full))

                if _polyline_length(path_full) < float(cfg.min_path_len_px):  # if path too short => return None
                    results[i] = {
                    "seed": [float(seed_f[0]), float(seed_f[1])],
                    "pos_points": [[float(seed_f[0]), float(seed_f[1])]],
                    "neg_points": [],
                    "path_ds_global": [],
                    "ds": float(cfg.ds_full),
                    "short_only": True,
                }
                    continue

                sc_score = _score_path_candidate(P, c, path_net, sx, sy)
                sc_score = sc_score * math.log1p(_polyline_length(path_full))

                if sc_score > best_score:
                    best_score = sc_score
                    best_pack = (P, t, c, path_full, (x0, y0, cw, ch, sx, sy))

            if best_pack is None:
                results[i] = {
                    "seed": [float(seed_f[0]), float(seed_f[1])],
                    "pos_points": [[float(seed_f[0]), float(seed_f[1])]],
                    "neg_points": [],
                    "path_ds_global": [],
                    "ds": float(cfg.ds_full),
                    "short_only": True,
                }
                continue

            P, t, c, path_full, meta = best_pack

            path_ds_full = _resample_polyline_by_step(path_full, float(cfg.ds_full))

            pos_points = _select_pos_points(seed_f, path_ds_full, int(n_pos))
            pos_points = [
                [float(_clamp(x, 0.0, W0 - 1.0)), float(_clamp(y, 0.0, H0 - 1.0))]
                for x, y in pos_points
            ]

            ds = float(cfg.ds_full)
            path_ds_global = [[float(p[0] / ds), float(p[1] / ds)] for p in path_ds_full]

            results[i] = {
                "seed": [float(seed_f[0]), float(seed_f[1])],
                "pos_points": pos_points,
                "neg_points": [],
                "path_ds_global": path_ds_global,
                "ds": ds,
            }

    else:
        rgb_net = cv2.resize(rgb_full, (cfg.img_w, cfg.img_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        sx = cfg.img_w / float(W0)
        sy = cfg.img_h / float(H0)

        seeds_net: List[Tuple[float, float]] = [(xf * sx, yf * sy) for (xf, yf) in seeds_full_clamped]
        fields_list = _predict_batch_fields(model, rgb_net, seeds_net, cfg, device=device)

        for i, (seed_f, seed_n, fields) in enumerate(zip(seeds_full_clamped, seeds_net, fields_list)):
            P = fields["P"]
            t = fields["t"]
            c = fields["c"]

            if bool(cfg.select_one_direction):
                path_net = _trace_select_one_direction(P, t, c, seed_n, cfg)
            else:
                path_net = _trace_bidirectional(P, t, c, seed_n, cfg)

            path_full = np.stack([path_net[:, 0] / sx, path_net[:, 1] / sy], axis=1).astype(np.float32)

            path_full = _truncate_path_forward_from_seed(path_full, seed_f, float(cfg.pos_max_len_full))

            if _polyline_length(path_full) < float(cfg.min_path_len_px):
                results[i] = {
                    "seed": [float(seed_f[0]), float(seed_f[1])],
                    "pos_points": [[float(seed_f[0]), float(seed_f[1])]],
                    "neg_points": [],
                    "path_ds_global": [],
                    "ds": float(cfg.ds_full),
                    "short_only": True,
                    }
                continue

            path_ds_full = _resample_polyline_by_step(path_full, float(cfg.ds_full))

            pos_points = _select_pos_points(seed_f, path_ds_full, int(n_pos))
            pos_points = [
                [float(_clamp(x, 0.0, W0 - 1.0)), float(_clamp(y, 0.0, H0 - 1.0))]
                for x, y in pos_points
            ]

            ds = float(cfg.ds_full)
            path_ds_global = [[float(p[0] / ds), float(p[1] / ds)] for p in path_ds_full]

            results[i] = {
                "seed": [float(seed_f[0]), float(seed_f[1])],
                "pos_points": pos_points,
                "neg_points": [],
                "path_ds_global": path_ds_global,
                "ds": ds,
            }

    # -----------------------------
    # Dedup/trim trajectories before generating neg points
    # -----------------------------
    results = dedup_and_trim_trajectories(
        results=results,
        seeds_full=seeds_full_clamped,
        scores=scores,
        cfg=cfg,
        n_pos=int(n_pos),
        W0=int(W0),
        H0=int(H0),
        enable=bool(dedup_enable),
        tube_r_full=float(dedup_tube_r_full),
        sample_step_full=float(dedup_sample_step_full),
        dir_gate_deg=float(dedup_dir_gate_deg),
        overlap_ratio_thr=float(dedup_overlap_ratio_thr),
        overlap_len_thr_full=float(dedup_overlap_len_thr_full),
        trim_min_run_full=float(dedup_trim_min_run_full),
        prefer_prefix_keep=bool(dedup_prefer_prefix_keep),
    )

    # -----------------------------
    # Stage 2: generate neg points from other trajectories' pos points
    # -----------------------------
    for i, seed_f in enumerate(seeds_full_clamped):
        if results[i] is None:
            continue
        if bool(results[i].get("short_only", False)):
            results[i]["neg_points"] = []
            continue
        neg_points = _gen_neg_points_from_other_trajectories(
            all_prompts_results=results,
            current_idx=i,
            current_seed=seed_f,
            neg_radius_full=float(neg_radius_full),
            max_neg=int(cfg.max_neg),
        )

        results[i]["neg_points"] = neg_points

    return results
