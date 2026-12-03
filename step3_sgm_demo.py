"""Step 3: semi-global matching from scratch + metric depth analysis + interactive 3D demo.

Usage:  python step3_sgm_demo.py --scene data/Adirondack --scale 0.25
Output (in results/<scene>/):  comparison_maps.png, depth_error.png, demo_viewer.html
Open demo_viewer.html in Chrome / Edge / Firefox.
"""
import argparse, os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io_utils import load_scene
from stereo import block_matching, sgbm, evaluate_disparity
from sgm import sgm, census_cost
from viewer import cloud_from_disparity, write_viewer


def census_bm(g0, g1, max_disp, win=15):
    """Census cost + box aggregation + winner-take-all (no smoothness prior): the baseline for SGM."""
    C = census_cost(g0, g1, max_disp)
    for d in range(max_disp):
        C[:, :, d] = cv2.boxFilter(C[:, :, d], -1, (win, win))
    return np.argmin(C, axis=2).astype(np.float32)


def depth_report(name, disp, gt, K, baseline, doffs):
    """Metric depth Z = f * B / (d + doffs) in millimetres, compared with the ground-truth depth."""
    f = K[0, 0]
    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(disp) & (disp > 0.5)
    Zg = f * baseline / (gt[valid] + doffs)
    Ze = f * baseline / (disp[valid] + doffs)
    rel = np.abs(Ze - Zg) / Zg
    print(f"{name:34s} median depth error {100 * np.median(rel):5.2f}%   mean abs error {np.mean(np.abs(Ze - Zg)):7.1f} mm"
          f"   within 2%: {100 * np.mean(rel < 0.02):5.1f}%   (on {valid.sum()} px)")
    return Zg, Ze


def main(scene, scale, out):
    os.makedirs(out, exist_ok=True)
    s = load_scene(scene, scale)
    g0, g1, gt, K, B, doffs = s["g0"], s["g1"], s["disp0"], s["K0"], s["baseline"], s["doffs"]
    max_disp = int(np.ceil(np.nanmax(gt[np.isfinite(gt)]) / 16.0) * 16) + 16
    print(f"Scene {os.path.basename(scene)}  size {g0.shape[::-1]}  max_disp {max_disp}  baseline {B} mm  focal {K[0,0]:.1f}px")

    # ---------- 1. SGM smoothness parameters (a small sweep; uses the ground truth, so say so in the report) ----------
    print("\nSGM parameter sweep (hole-filled output):")
    best, best_bad = None, 1e9
    for P1, P2 in [(4, 16), (8, 32), (8, 64), (16, 64), (16, 128)]:
        t = time.time(); d, _ = sgm(g0, g1, max_disp, P1, P2, fill=True); sec = time.time() - t
        m = evaluate_disparity(d, gt)
        print(f"  P1={P1:2d} P2={P2:3d}   bad>1px {m['bad1_all']:5.1f}%   bad>2px {m['bad2_all']:5.1f}%   RMSE {m['rmse']:5.2f}   ({sec:.1f}s)")
        if m["bad1_all"] < best_bad:
            best, best_bad = (P1, P2), m["bad1_all"]
    P1, P2 = best
    print(f"  -> using P1={P1}, P2={P2}")

    # ---------- 2. final comparison ----------
    methods = {}
    t = time.time(); methods["SAD block matching 9x9"] = (block_matching(g0, g1, max_disp, 9), time.time() - t)
    t = time.time(); methods["Census block matching 15x15"] = (census_bm(g0, g1, max_disp), time.time() - t)
    t = time.time(); methods["SGBM (OpenCV)"] = (sgbm(g0, g1, max_disp), time.time() - t)
    t = time.time(); d_raw, _ = sgm(g0, g1, max_disp, P1, P2, fill=False); methods["SGM ours, rejected px left empty"] = (d_raw, time.time() - t)
    t = time.time(); d_fill, _ = sgm(g0, g1, max_disp, P1, P2, fill=True); methods["SGM ours, holes filled"] = (d_fill, time.time() - t)

    print(f"\n{'method':34s} {'cover%':>7s} {'bad1 all%':>10s} {'bad2 all%':>10s} {'bad1 prod%':>11s} {'RMSE':>6s} {'time s':>7s}")
    for name, (d, sec) in methods.items():
        m = evaluate_disparity(d, gt)
        print(f"{name:34s} {m['coverage']:7.1f} {m['bad1_all']:10.1f} {m['bad2_all']:10.1f} {m['bad1_prod']:11.1f} {m['rmse']:6.2f} {sec:7.2f}")

    # ---------- 3. metric depth ----------
    print("\nMetric depth error (millimetres):")
    zs = {}
    for name, (d, _) in methods.items():
        zs[name] = depth_report(name, d, gt, K, B, doffs)

    # depth error vs distance, with the theoretical stereo error curve  dZ = Z^2 / (f B) * dd
    Zg, Ze = zs["SGM ours, holes filled"]
    edges = np.quantile(Zg, np.linspace(0, 1, 9))
    mid, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        mk = (Zg >= a) & (Zg <= b)
        mid.append(np.median(Zg[mk])); med.append(np.median(np.abs(Ze[mk] - Zg[mk])))
    zz = np.linspace(min(mid), max(mid), 50)
    plt.figure(figsize=(7, 4.5))
    plt.plot(np.array(mid) / 10, med, "o-", label="our SGM (median |error|)")
    plt.plot(zz / 10, zz ** 2 / (K[0, 0] * B) * 1.0, "--", label="theory: 1 px disparity error")
    plt.plot(zz / 10, zz ** 2 / (K[0, 0] * B) * 0.25, ":", label="theory: 0.25 px disparity error")
    plt.xlabel("true depth (cm)"); plt.ylabel("depth error (mm)"); plt.grid(alpha=.3); plt.legend()
    plt.title("Depth error vs. distance (theory: error grows with Z squared)"); plt.tight_layout()
    plt.savefig(os.path.join(out, "depth_error.png"), dpi=130); plt.close()

    # ---------- 4. figures ----------
    fig, ax = plt.subplots(3, 3, figsize=(17, 12))
    for a in ax.ravel():
        a.axis("off")
    panels = [("Left image", cv2.cvtColor(s["im0"], cv2.COLOR_BGR2RGB), None), ("Ground truth", gt, "jet")] + \
             [(n, d, "jet") for n, (d, _) in methods.items()]
    for a, (title, img, cmap) in zip(ax.ravel(), panels):
        a.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=max_disp if cmap else None); a.set_title(title, fontsize=10)
    e = np.abs(d_fill - gt); e[~(np.isfinite(gt) & (gt > 0))] = np.nan
    cm = plt.get_cmap("inferno").copy(); cm.set_bad("lightgray")
    im = ax.ravel()[7].imshow(e, cmap=cm, vmin=0, vmax=4); fig.colorbar(im, ax=ax.ravel()[7], fraction=0.046)
    ax.ravel()[7].set_title("SGM (filled): abs error, px (gray = no ground truth)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(out, "comparison_maps.png"), dpi=120); plt.close()

    # ---------- 5. interactive demo ----------
    clouds = []
    for name, disp in (("SGM (ours, rejected pixels left empty)", d_raw), ("SGM + hole filling (ours)", d_fill),
                      ("SGBM (OpenCV)", methods["SGBM (OpenCV)"][0]), ("Ground truth", gt)):
        pts, cols, pix = cloud_from_disparity(disp, K, B, doffs, s["im0"], step=2)
        clouds.append((name, pts, cols, pix))
    path = os.path.join(out, "demo_viewer.html")
    write_viewer(path, clouds, K[0, 0], s["im0"].shape[1], "Stereo 3D reconstruction")
    print(f"\nSaved comparison_maps.png, depth_error.png and demo_viewer.html in {out}")
    print("Open demo_viewer.html in your browser (rotate with the mouse, click two points to measure).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.scene, a.scale, os.path.join(a.out, os.path.basename(os.path.normpath(a.scene))))