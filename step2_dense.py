"""Step 2: dense stereo experiments + evaluation + 3D point cloud.

Usage:  python step2_dense.py --scene data/Adirondack --scale 0.25
"""
import argparse, os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io_utils import load_scene
from stereo import block_matching, sgbm, evaluate_disparity, disparity_to_points, write_ply


def run(scene_dir, scale, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    s = load_scene(scene_dir, scale)
    g0, g1, gt = s["g0"], s["g1"], s["disp0"]
    if gt is None:
        raise SystemExit("disp0.pfm needed for evaluation")
    max_disp = int(np.ceil(np.nanmax(gt[np.isfinite(gt)]) / 16.0) * 16) + 16
    print(f"Scene {os.path.basename(scene_dir)}  size {g0.shape[::-1]}  max_disp {max_disp}")

    configs = [
        ("BM SAD 3x3",                lambda: block_matching(g0, g1, max_disp, 3)),
        ("BM SAD 9x9",                lambda: block_matching(g0, g1, max_disp, 9)),
        ("BM SAD 15x15",              lambda: block_matching(g0, g1, max_disp, 15)),
        ("BM SSD 9x9",                lambda: block_matching(g0, g1, max_disp, 9, "SSD")),
        ("BM SAD 9x9 +LR +subpix",    lambda: block_matching(g0, g1, max_disp, 9, "SAD", True, True)),
        ("BM SAD 9x9 +LR+uniq+sub",   lambda: block_matching(g0, g1, max_disp, 9, "SAD", True, True, 0.05)),
        ("BM SAD 15x15 +LR+uniq+sub", lambda: block_matching(g0, g1, max_disp, 15, "SAD", True, True, 0.05)),
        ("SGBM (OpenCV)",             lambda: sgbm(g0, g1, max_disp)),
    ]
    maps, rows = {}, []
    print(f"\n{'method':28s} {'cover%':>7s} {'bad1 all%':>10s} {'bad2 all%':>10s} "
          f"{'bad1 prod%':>11s} {'RMSE':>6s} {'time s':>7s}")
    for name, fn in configs:
        t = time.time(); d = fn(); sec = time.time() - t
        m = evaluate_disparity(d, gt)
        maps[name] = d; rows.append((name, m, sec))
        print(f"{name:28s} {m['coverage']:7.1f} {m['bad1_all']:10.1f} {m['bad2_all']:10.1f} "
              f"{m['bad1_prod']:11.1f} {m['rmse']:6.2f} {sec:7.2f}")

    # ---- figure 1: disparity maps ----
    vmax = max_disp
    fig, ax = plt.subplots(3, 4, figsize=(20, 12))
    panels = [("Left image", cv2.cvtColor(s["im0"], cv2.COLOR_BGR2RGB), None), ("Ground truth", gt, "jet")] + \
             [(n, maps[n], "jet") for n, _ in configs]
    for a in ax.ravel():
        a.axis("off")
    for a, (title, img, cmap) in zip(ax.ravel(), panels):
        a.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=vmax if cmap else None)
        a.set_title(title)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "disparity_maps.png"), dpi=130); plt.close()

    # ---- figure 2: error maps (|pred - gt|, white = no output / no GT) ----
    fig, ax = plt.subplots(2, 4, figsize=(20, 8))
    for a in ax.ravel():
        a.axis("off")
    for a, (name, _) in zip(ax.ravel(), configs):
        e = np.abs(maps[name] - gt)
        e[~(np.isfinite(gt) & (gt > 0))] = np.nan
        a.imshow(e, cmap="hot_r", vmin=0, vmax=4); a.set_title(name + "  (abs error, px)")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "error_maps.png"), dpi=130); plt.close()

    # ---- figure 3: window size trade-off ----
    wins = [3, 5, 7, 9, 11, 15, 21]
    bads = [evaluate_disparity(block_matching(g0, g1, max_disp, w), gt)["bad1_all"] for w in wins]
    plt.figure(figsize=(6, 4)); plt.plot(wins, bads, "o-")
    plt.xlabel("window size (px)"); plt.ylabel("bad-pixel rate >1px (%)"); plt.grid(alpha=.3)
    plt.title("Block matching: window-size trade-off"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "window_tradeoff.png"), dpi=130); plt.close()
    print("\nwindow-size sweep (bad1 %):", dict(zip(wins, [round(float(b), 1) for b in bads])))

    # ---- 3D point cloud from the SGBM disparity (and from the ground truth, for comparison) ----
    for tag, disp in (("sgbm", maps["SGBM (OpenCV)"]), ("gt", gt)):
        pts, cols = disparity_to_points(disp, s["K0"], s["baseline"], s["doffs"], s["im0"], step=2)
        write_ply(os.path.join(out_dir, f"cloud_{tag}.ply"), pts, cols)
    pts, cols = disparity_to_points(maps["SGBM (OpenCV)"], s["K0"], s["baseline"], s["doffs"], s["im0"], step=4)
    keep = pts[:, 2] < np.percentile(pts[:, 2], 99)
    fig = plt.figure(figsize=(14, 6))
    for k, (elev, azim) in enumerate([(-80, -90), (-60, -60)]):
        a = fig.add_subplot(1, 2, k + 1, projection="3d")
        a.scatter(pts[keep, 0], pts[keep, 2], -pts[keep, 1], c=cols[keep] / 255.0, s=1)
        a.view_init(elev=15, azim=-70 + 40 * k); a.set_xlabel("X"); a.set_ylabel("Z (depth)"); a.set_zlabel("-Y")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "pointcloud_preview.png"), dpi=130); plt.close()
    print(f"saved figures and cloud_*.ply to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.scene, a.scale, os.path.join(a.out, os.path.basename(os.path.normpath(a.scene))))