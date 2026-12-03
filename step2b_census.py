"""Step 2b: diagnostic + census-cost block matching (robust to brightness differences).

Needs NO edits to the other files.  Usage:
    python step2b_census.py --scene data/Adirondack --scale 0.25
"""
import argparse, os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stereo
from stereo import block_matching, sgbm, evaluate_disparity
from io_utils import load_scene

_orig_cost_volume = stereo.cost_volume
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)   # popcount lookup table


def census_signature(gray, r=2):
    """Census transform: for each pixel, a bit per neighbour in a (2r+1)^2 window telling whether
    the neighbour is darker than the centre pixel. Only the ORDER of intensities matters, so the
    signature is unchanged by gain/offset (brightness/contrast) differences between the images."""
    g = cv2.GaussianBlur(gray, (3, 3), 0.8).astype(np.int16)
    h, w = g.shape
    p = np.pad(g, r, mode="edge")
    sig = np.zeros((h, w), np.uint32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            nb = p[r + dy:r + dy + h, r + dx:r + dx + w]
            sig = (sig << np.uint32(1)) | (nb < g).astype(np.uint32)
    return sig


def census_cost_volume(left, right, max_disp, win=9):
    """vol[d, y, x] = Hamming distance of census signatures (left x vs right x-d), box-aggregated."""
    SL, SR = census_signature(left), census_signature(right)
    h, w = SL.shape
    vol = np.full((max_disp, h, w), 1e9, np.float32)
    for d in range(max_disp):
        x = SL[:, d:] ^ SR[:, :w - d]
        ham = (_POP16[x & 0xFFFF] + _POP16[x >> 16]).astype(np.float32)
        vol[d, :, d:] = cv2.boxFilter(ham, -1, (win, win), normalize=False)
    return vol


def patched_cost_volume(left, right, max_disp, win=9, cost="SAD"):
    if cost == "CENSUS":
        return census_cost_volume(left, right, max_disp, win)
    return _orig_cost_volume(left, right, max_disp, win, cost)


stereo.cost_volume = patched_cost_volume      # block_matching(..., cost="CENSUS") now works


def diagnostics(g0, g1, gt):
    """Are the two images photometrically consistent, and is the ground truth aligned with them?"""
    h, w = g0.shape
    print("\n--- diagnostics ---")
    print(f"mean intensity  left {g0.mean():.1f}   right {g1.mean():.1f}   |  std  left {g0.std():.1f}   right {g1.std():.1f}")
    valid = np.isfinite(gt) & (gt > 0)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    warped = cv2.remap(g1, xs - np.nan_to_num(gt), ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = np.abs(g0.astype(np.float32) - warped.astype(np.float32))[valid]
    print(f"at GROUND-TRUTH correspondences: mean |I_left - I_right| = {diff.mean():.1f} gray levels, "
          f"median {np.median(diff):.1f}, pixels differing by >20: {100 * (diff > 20).mean():.1f}%")
    # best global shift of the GT (would reveal a GT/image misalignment)
    best = []
    for s in (-3, -2, -1, 0, 1, 2, 3):
        wp = cv2.remap(g1, xs - np.nan_to_num(gt) + s, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        best.append((float(np.abs(g0.astype(np.float32) - wp.astype(np.float32))[valid].mean()), s))
    print("mean abs diff if GT disparity is shifted by s px:", {s: round(v, 1) for v, s in best},
          "-> best shift:", min(best)[1])


def main(scene, scale, out):
    os.makedirs(out, exist_ok=True)
    s = load_scene(scene, scale)
    g0, g1, gt = s["g0"], s["g1"], s["disp0"]
    max_disp = int(np.ceil(np.nanmax(gt[np.isfinite(gt)]) / 16.0) * 16) + 16
    diagnostics(g0, g1, gt)

    configs = [
        ("BM SAD 9x9 (baseline)",      lambda: block_matching(g0, g1, max_disp, 9)),
        ("BM CENSUS 9x9",              lambda: block_matching(g0, g1, max_disp, 9, "CENSUS")),
        ("BM CENSUS 15x15",            lambda: block_matching(g0, g1, max_disp, 15, "CENSUS")),
        ("BM CENSUS 9x9 +LR",          lambda: block_matching(g0, g1, max_disp, 9, "CENSUS", True)),
        ("BM CENSUS 9x9 +LR+uniq",     lambda: block_matching(g0, g1, max_disp, 9, "CENSUS", True, False, 0.05)),
        ("BM CENSUS 15x15 +LR+uniq",   lambda: block_matching(g0, g1, max_disp, 15, "CENSUS", True, False, 0.05)),
        ("SGBM (OpenCV)",              lambda: sgbm(g0, g1, max_disp)),
    ]
    print(f"\n{'method':28s} {'cover%':>7s} {'bad1 all%':>10s} {'bad2 all%':>10s} {'bad1 prod%':>11s} {'RMSE':>6s} {'time s':>7s}")
    maps = {}
    for name, fn in configs:
        t = time.time(); d = fn(); sec = time.time() - t
        m = evaluate_disparity(d, gt); maps[name] = d
        print(f"{name:28s} {m['coverage']:7.1f} {m['bad1_all']:10.1f} {m['bad2_all']:10.1f} {m['bad1_prod']:11.1f} {m['rmse']:6.2f} {sec:7.2f}")

    fig, ax = plt.subplots(3, 3, figsize=(16, 12))
    for a in ax.ravel():
        a.axis("off")
    panels = [("Left image", cv2.cvtColor(s["im0"], cv2.COLOR_BGR2RGB), None), ("Ground truth", gt, "jet")] + \
             [(n, maps[n], "jet") for n, _ in configs]
    for a, (title, img, cmap) in zip(ax.ravel(), panels):
        a.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=max_disp if cmap else None); a.set_title(title)
    plt.tight_layout(); plt.savefig(os.path.join(out, "census_maps.png"), dpi=120); plt.close()
    print("saved", os.path.join(out, "census_maps.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.scene, a.scale, os.path.join(a.out, os.path.basename(os.path.normpath(a.scene))))