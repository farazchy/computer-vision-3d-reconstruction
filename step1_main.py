"""Step 1: feature matching -> F (8-point + RANSAC, from scratch) -> E -> pose -> sparse 3D,
evaluated against Middlebury ground truth.

Usage (PyCharm: Run > Edit Configurations > Parameters):
    python step1_main.py --scene data/Motorcycle --scale 0.25
"""
import argparse, os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io_utils import load_scene
from features import detect_and_match
from epipolar import ransac_fundamental, epipolar_distance, essential_from_fundamental
from triangulate import recover_pose, reprojection_error


def gt_correspondences(disp0, n=3000, seed=0):
    """Ground-truth matches from disparity: (x, y) in image 0  <->  (x - d, y) in image 1."""
    ys, xs = np.nonzero(np.isfinite(disp0) & (disp0 > 0))
    idx = np.random.default_rng(seed).choice(len(xs), min(n, len(xs)), replace=False)
    x, y, d = xs[idx].astype(float), ys[idx].astype(float), disp0[ys[idx], xs[idx]]
    return np.column_stack([x, y]), np.column_stack([x - d, y])


def match_precision(p0, p1, disp0, tol=2.0):
    """Fraction of matches that agree with the ground-truth disparity (within `tol` px)."""
    h, w = disp0.shape
    xi, yi = np.clip(np.round(p0[:, 0]).astype(int), 0, w - 1), np.clip(np.round(p0[:, 1]).astype(int), 0, h - 1)
    d = disp0[yi, xi]
    valid = np.isfinite(d)
    ok = valid & (np.abs(p1[:, 0] - (p0[:, 0] - d)) < tol) & (np.abs(p1[:, 1] - p0[:, 1]) < tol)
    return ok, valid


def draw_matches(im0, im1, p0, p1, path, max_lines=80):
    canvas = np.hstack([im0, im1]); w = im0.shape[1]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(p0), min(max_lines, len(p0)), replace=False):
        c = tuple(int(v) for v in rng.integers(60, 255, 3))
        cv2.line(canvas, (int(p0[i, 0]), int(p0[i, 1])), (int(p1[i, 0]) + w, int(p1[i, 1])), c, 1, cv2.LINE_AA)
    cv2.imwrite(path, canvas)


def draw_epilines(im0, im1, F, p0, p1, path, n=12):
    a, b = im0.copy(), im1.copy(); w = im1.shape[1]
    rng = np.random.default_rng(1)
    for i in rng.choice(len(p0), min(n, len(p0)), replace=False):
        c = tuple(int(v) for v in rng.integers(60, 255, 3))
        l = F @ np.array([p0[i, 0], p0[i, 1], 1.0])                  # epipolar line in image 1
        if abs(l[1]) > 1e-9:
            cv2.line(b, (0, int(-l[2] / l[1])), (w, int(-(l[2] + l[0] * w) / l[1])), c, 1, cv2.LINE_AA)
        cv2.circle(a, (int(p0[i, 0]), int(p0[i, 1])), 5, c, -1)
        cv2.circle(b, (int(p1[i, 0]), int(p1[i, 1])), 5, c, -1)
    cv2.imwrite(path, np.hstack([a, b]))


def run(scene_dir, scale, out_dir, thresh=1.0, max_points=4000):
    os.makedirs(out_dir, exist_ok=True)
    s = load_scene(scene_dir, scale)
    disp0, K0, K1 = s["disp0"], s["K0"], s["K1"]
    print(f"Scene: {os.path.basename(scene_dir)}  image size: {s['g0'].shape[::-1]}  scale={scale}")
    gt0, gt1 = gt_correspondences(disp0) if disp0 is not None else (None, None)
    rows = []

    for method in ("harris", "sift"):
        print(f"\n===== detector: {method} =====")
        t = time.time()
        p0, p1, n0, n1 = detect_and_match(s["g0"], s["g1"], method, max_points)
        t_match = time.time() - t
        print(f"keypoints: {n0}/{n1}   matches: {len(p0)}   ({t_match:.1f}s)")
        if len(p0) < 20:
            print("too few matches, skipping"); continue
        if disp0 is not None:
            ok, valid = match_precision(p0, p1, disp0)
            print(f"match precision vs ground truth (raw matches): {100*ok[valid].mean():.1f}%")

        # --- ours (from scratch), with and without Hartley normalization ---
        results = {}
        for name, norm in (("ours (normalized)", True), ("ours (unnormalized)", False)):
            t = time.time(); F, mask = ransac_fundamental(p0, p1, thresh, normalize=norm); dt = time.time() - t
            results[name] = (F, mask, dt)
        # --- OpenCV reference ---
        t = time.time()
        Fcv, mcv = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, thresh, 0.999)
        results["OpenCV RANSAC"] = (Fcv / np.linalg.norm(Fcv), mcv.ravel().astype(bool), time.time() - t)

        for name, (F, mask, dt) in results.items():
            line = f"{name:22s} inliers: {mask.sum():5d}  time: {dt:5.2f}s"
            if gt0 is not None:
                e = epipolar_distance(F, gt0, gt1)
                line += f"  epipolar err on GT matches: mean {e.mean():6.3f}px  median {np.median(e):6.3f}px"
                rows.append((method, name, int(mask.sum()), dt, e.mean(), np.median(e)))
            print(line)

        # --- pose + sparse 3D from our normalized F ---
        F, mask, _ = results["ours (normalized)"]
        q0, q1 = p0[mask], p1[mask]
        E = essential_from_fundamental(F, K0, K1)
        R, t_vec, X, counts = recover_pose(E, K0, K1, q0, q1)
        rot_err = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))      # GT: identity
        t_err = np.degrees(np.arccos(np.clip(t_vec @ np.array([-1.0, 0, 0]), -1, 1)))  # GT: (-1,0,0)
        print(f"pose  (cheirality counts {counts}): rotation error {rot_err:.2f} deg, "
              f"translation-direction error {t_err:.2f} deg  [rectified GT: R=I, t ~ (-1,0,0)]")
        P1 = K1 @ np.hstack([R, t_vec.reshape(3, 1)])
        print(f"mean reprojection error: {reprojection_error(P1, X, q1).mean():.3f}px")
        if disp0 is not None and s["baseline"] == s["baseline"]:
            h, w = disp0.shape
            xi, yi = np.clip(np.round(q0[:, 0]).astype(int), 0, w - 1), np.clip(np.round(q0[:, 1]).astype(int), 0, h - 1)
            d = disp0[yi, xi]; v = np.isfinite(d) & (d > 0)
            Zgt = K0[0, 0] * s["baseline"] / (d[v] + s["doffs"])
            scale_fix = np.median(Zgt / X[v, 2])
            rel = np.abs(X[v, 2] * scale_fix - Zgt) / Zgt
            print(f"sparse depth vs GT (after global scale alignment): median rel. error {100*np.median(rel):.2f}%  "
                  f"(on {v.sum()} points)")

        draw_matches(s["im0"], s["im1"], q0, q1, os.path.join(out_dir, f"matches_{method}.png"))
        draw_epilines(s["im0"], s["im1"], F, q0, q1, os.path.join(out_dir, f"epilines_{method}.png"))
        np.save(os.path.join(out_dir, f"points3d_{method}.npy"), X)

    if rows:
        print("\nSUMMARY (epipolar error on 3000 ground-truth correspondences)")
        print(f"{'detector':8s} {'estimator':22s} {'inliers':>8s} {'time(s)':>8s} {'mean px':>8s} {'median px':>9s}")
        for r in rows:
            print(f"{r[0]:8s} {r[1]:22s} {r[2]:8d} {r[3]:8.2f} {r[4]:8.3f} {r[5]:9.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="Middlebury scene folder (im0.png, im1.png, calib.txt, disp0.pfm)")
    ap.add_argument("--scale", type=float, default=0.25, help="downscale factor (full-res images are ~3000x2000)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--thresh", type=float, default=1.0, help="RANSAC inlier threshold in pixels")
    a = ap.parse_args()
    run(a.scene, a.scale, os.path.join(a.out, os.path.basename(os.path.normpath(a.scene))), a.thresh)
