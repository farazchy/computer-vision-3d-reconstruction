"""Run the whole evaluation on every Middlebury scene in data/ and summarise.

    python run_all.py                       # all scenes found in data/ (scale 0.25)
    python run_all.py --scenes data/Adirondack data/Cable

SGM parameters are FIXED (P1=16, P2=64: the values selected on Adirondack in step 3), so every other
scene is a genuine held-out test of the method.
Output in results/: summary_dense.csv, summary_geometry.csv, summary_*.png and, per scene,
results/<scene>/demo_viewer.html
"""
import argparse, csv, glob, os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io_utils import load_scene
from features import detect_and_match
from epipolar import ransac_fundamental, epipolar_distance, essential_from_fundamental
from triangulate import recover_pose
from stereo import block_matching, sgbm, evaluate_disparity
from sgm import sgm, census_cost, fill_holes
from step1_main import gt_correspondences, match_precision
from viewer import cloud_from_disparity, write_viewer

P1, P2 = 16.0, 64.0


def census_bm(g0, g1, max_disp, win=15):
    C = census_cost(g0, g1, max_disp)
    for d in range(max_disp):
        C[:, :, d] = cv2.boxFilter(C[:, :, d], -1, (win, win))
    return np.argmin(C, axis=2).astype(np.float32)


def score(disp, gt, K, B, doffs):
    m = evaluate_disparity(disp, gt)
    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(disp) & (disp > 0.5)
    Zg = K[0, 0] * B / (gt[valid] + doffs)
    Ze = K[0, 0] * B / (disp[valid] + doffs)
    rel = np.abs(Ze - Zg) / Zg
    return dict(coverage=m["coverage"], bad1_all=m["bad1_all"], bad2_all=m["bad2_all"], bad1_prod=m["bad1_prod"],
                rmse=m["rmse"], depth_med_pct=100 * np.median(rel), depth_mean_mm=float(np.mean(np.abs(Ze - Zg))),
                within2=100 * np.mean(rel < 0.02))


def geometry(s):
    """Step-1 style evaluation with SIFT: F estimation (ours vs OpenCV), pose, sparse depth."""
    g0, g1, gt, K0, K1 = s["g0"], s["g1"], s["disp0"], s["K0"], s["K1"]
    p0, p1, _, _ = detect_and_match(g0, g1, "sift", 4000)
    ok, valid = match_precision(p0, p1, gt)
    gt0, gt1 = gt_correspondences(gt)
    row = dict(matches=len(p0), match_precision=100 * ok[valid].mean())
    F, mask = ransac_fundamental(p0, p1, 1.0, normalize=True)
    Fu, mu = ransac_fundamental(p0, p1, 1.0, normalize=False)
    Fcv, mcv = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 1.0, 0.999)
    row.update(inliers=int(mask.sum()),
               epi_ours=epipolar_distance(F, gt0, gt1).mean(),
               epi_unnorm=epipolar_distance(Fu, gt0, gt1).mean(),
               epi_opencv=epipolar_distance(Fcv / np.linalg.norm(Fcv), gt0, gt1).mean())
    R, t, X, _ = recover_pose(essential_from_fundamental(F, K0, K1), K0, K1, p0[mask], p1[mask])
    row["rot_err_deg"] = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    row["trans_err_deg"] = np.degrees(np.arccos(np.clip(t @ np.array([-1.0, 0, 0]), -1, 1)))
    h, w = gt.shape
    q = p0[mask]
    xi, yi = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1), np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
    d = gt[yi, xi]; v = np.isfinite(d) & (d > 0)
    Zg = K0[0, 0] * s["baseline"] / (d[v] + s["doffs"])
    row["sparse_depth_err_pct"] = 100 * np.median(np.abs(X[v, 2] * np.median(Zg / X[v, 2]) - Zg) / Zg)
    return row


def find_scenes():
    out = []
    for d in sorted(glob.glob("data/*")):
        if all(os.path.exists(os.path.join(d, f)) for f in ("im0.png", "im1.png", "calib.txt", "disp0.pfm")) \
                and not os.path.basename(d).startswith("Fake"):
            out.append(d)
    return out


def main(scenes, scale, out):
    os.makedirs(out, exist_ok=True)
    dense_rows, geo_rows = [], []
    for scene in scenes:
        name = os.path.basename(os.path.normpath(scene))
        print(f"\n================ {name} ================")
        s = load_scene(scene, scale)
        g0, g1, gt, K, B, doffs = s["g0"], s["g1"], s["disp0"], s["K0"], s["baseline"], s["doffs"]
        max_disp = int(np.ceil(np.nanmax(gt[np.isfinite(gt)]) / 16.0) * 16) + 16
        print(f"size {g0.shape[::-1]}, max_disp {max_disp}, baseline {B} mm")

        t = time.time(); d4, _ = sgm(g0, g1, max_disp, P1, P2, fill=False, paths=4); t4 = time.time() - t
        t = time.time(); d8, _ = sgm(g0, g1, max_disp, P1, P2, fill=False, paths=8); t8 = time.time() - t
        t = time.time(); d_sad = block_matching(g0, g1, max_disp, 9); t_sad = time.time() - t
        t = time.time(); d_cen = census_bm(g0, g1, max_disp); t_cen = time.time() - t
        t = time.time(); d_sgbm = sgbm(g0, g1, max_disp); t_sgbm = time.time() - t
        d8f = fill_holes(d8.copy())
        methods = [("SAD block matching", d_sad, t_sad), ("Census block matching", d_cen, t_cen),
                   ("SGBM (OpenCV)", d_sgbm, t_sgbm), ("SGM-4 (ours)", d4, t4), ("SGM-8 (ours)", d8, t8),
                   ("SGM-8 + hole filling (ours)", d8f, t8)]
        print(f"{'method':30s} {'cover%':>7s} {'bad1all':>8s} {'bad2all':>8s} {'bad1prod':>9s} {'RMSE':>6s} "
              f"{'depth med%':>10s} {'mean mm':>8s} {'<2%':>6s} {'t(s)':>6s}")
        for mname, d, sec in methods:
            r = score(d, gt, K, B, doffs)
            r.update(scene=name, method=mname, seconds=sec); dense_rows.append(r)
            print(f"{mname:30s} {r['coverage']:7.1f} {r['bad1_all']:8.1f} {r['bad2_all']:8.1f} {r['bad1_prod']:9.1f} "
                  f"{r['rmse']:6.2f} {r['depth_med_pct']:10.2f} {r['depth_mean_mm']:8.1f} {r['within2']:6.1f} {sec:6.1f}")

        try:
            g = geometry(s); g["scene"] = name; geo_rows.append(g)
            print(f"geometry (SIFT): {g['matches']} matches ({g['match_precision']:.0f}% correct), F epipolar error: "
                  f"ours {g['epi_ours']:.3f}px | unnormalized {g['epi_unnorm']:.2f}px | OpenCV {g['epi_opencv']:.3f}px; "
                  f"rotation err {g['rot_err_deg']:.2f} deg, translation err {g['trans_err_deg']:.2f} deg, "
                  f"sparse depth err {g['sparse_depth_err_pct']:.2f}%")
        except Exception as e:
            print("geometry step failed:", e)

        sd = os.path.join(out, name); os.makedirs(sd, exist_ok=True)
        clouds = [(n, *cloud_from_disparity(d, K, B, doffs, s["im0"], 2))
                  for n, d in (("SGM-8 (ours, rejected pixels left empty)", d8), ("SGM-8 + hole filling (ours)", d8f),
                               ("SGBM (OpenCV)", d_sgbm), ("Ground truth", gt))]
        write_viewer(os.path.join(sd, "demo_viewer.html"), clouds, K[0, 0], s["im0"].shape[1], f"Stereo 3D: {name}")

    # ---------------- summaries ----------------
    with open(os.path.join(out, "summary_dense.csv"), "w", newline="") as f:
        keys = ["scene", "method", "coverage", "bad1_all", "bad2_all", "bad1_prod", "rmse", "depth_med_pct",
                "depth_mean_mm", "within2", "seconds"]
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r[k] for k in keys}) for r in dense_rows]
    if geo_rows:
        with open(os.path.join(out, "summary_geometry.csv"), "w", newline="") as f:
            keys = list(geo_rows[0].keys()); w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow(r) for r in geo_rows]

    names = [m[0] for m in methods]
    scene_names = [os.path.basename(os.path.normpath(x)) for x in scenes]
    print("\n\n######## AVERAGE OVER", len(scenes), "SCENE(S):", ", ".join(scene_names), "########")
    print(f"{'method':30s} {'cover%':>7s} {'bad1all':>8s} {'bad2all':>8s} {'bad1prod':>9s} {'RMSE':>6s} {'depth med%':>10s} {'mean mm':>8s} {'<2%':>6s}")
    for n in names:
        rs = [r for r in dense_rows if r["method"] == n]
        av = lambda k: np.mean([r[k] for r in rs])
        print(f"{n:30s} {av('coverage'):7.1f} {av('bad1_all'):8.1f} {av('bad2_all'):8.1f} {av('bad1_prod'):9.1f} "
              f"{av('rmse'):6.2f} {av('depth_med_pct'):10.2f} {av('depth_mean_mm'):8.1f} {av('within2'):6.1f}")
    if geo_rows:
        av = lambda k: np.mean([g[k] for g in geo_rows])
        print(f"\ngeometry average: F error ours {av('epi_ours'):.3f}px vs unnormalized {av('epi_unnorm'):.2f}px vs OpenCV "
              f"{av('epi_opencv'):.3f}px; rotation {av('rot_err_deg'):.2f} deg; translation {av('trans_err_deg'):.2f} deg; "
              f"sparse depth {av('sparse_depth_err_pct'):.2f}%")

    for key, ylabel, fname in (("bad1_all", "pixels wrong by >1 px (%), lower is better", "summary_bad_pixels.png"),
                               ("depth_mean_mm", "mean depth error (mm), lower is better", "summary_depth_mm.png")):
        plt.figure(figsize=(max(7, 2.4 * len(scenes) + 4), 4.8))
        wd = 0.8 / len(names)
        for j, n in enumerate(names):
            vals = [next(r[key] for r in dense_rows if r["scene"] == sc and r["method"] == n) for sc in scene_names]
            plt.bar(np.arange(len(scenes)) + j * wd, vals, wd, label=n)
        plt.xticks(np.arange(len(scenes)) + 0.4 - wd / 2, scene_names); plt.ylabel(ylabel); plt.grid(axis="y", alpha=.3)
        plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(out, fname), dpi=130); plt.close()
    print(f"\nSaved summary CSVs/figures in {out}, and demo_viewer.html inside each results/<scene>/ folder")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    scenes = a.scenes or find_scenes()
    if not scenes:
        raise SystemExit("no scenes found in data/ (each needs im0.png, im1.png, calib.txt, disp0.pfm)")
    main(scenes, a.scale, a.out)