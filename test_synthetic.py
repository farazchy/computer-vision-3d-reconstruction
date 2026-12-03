"""Self-test: checks epipolar.py + triangulate.py on synthetic data with known ground truth."""
import numpy as np
from epipolar import *
from triangulate import *

rng = np.random.default_rng(1)
K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.0]])
ang = np.deg2rad(10)
R_true = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
t_true = np.array([-1.0, 0.1, 0.05]); t_true /= np.linalg.norm(t_true)

X = np.column_stack([rng.uniform(-3, 3, 400), rng.uniform(-2, 2, 400), rng.uniform(5, 12, 400)])
def project(K, R, t, X):
    x = (X @ R.T + t) @ K.T
    return x[:, :2] / x[:, [2]]
p0 = project(K, np.eye(3), np.zeros(3), X) + rng.normal(0, 0.5, (400, 2))
p1 = project(K, R_true, t_true, X) + rng.normal(0, 0.5, (400, 2))
# 25% gross outliers
bad = rng.choice(400, 100, replace=False)
p1[bad] = rng.uniform([0, 0], [640, 480], (100, 2))

F, mask = ransac_fundamental(p0, p1, thresh=1.0)
good = np.ones(400, bool); good[bad] = False
print("inliers found: %d (true inliers: %d), outliers wrongly accepted: %d"
      % (mask.sum(), good.sum(), (mask & ~good).sum()))
print("mean epipolar dist on true inliers: %.3f px" % epipolar_distance(F, p0[good], p1[good]).mean())

# normalization ablation on a minimal-noise, no-outlier set
F_n = eight_point(p0[good], p1[good], True); F_u = eight_point(p0[good], p1[good], False)
print("8-point error  normalized: %.3f px   unnormalized: %.3f px"
      % (epipolar_distance(F_n, p0[good], p1[good]).mean(), epipolar_distance(F_u, p0[good], p1[good]).mean()))

E = essential_from_fundamental(F, K, K)
R, t, Xr, counts = recover_pose(E, K, K, p0[mask], p1[mask])
rot_err = np.degrees(np.arccos(np.clip((np.trace(R.T @ R_true) - 1) / 2, -1, 1)))
t_err = np.degrees(np.arccos(np.clip(t @ t_true, -1, 1)))
print("in-front counts for 4 candidates:", counts)
print("rotation error: %.3f deg   translation-direction error: %.3f deg" % (rot_err, t_err))
P1 = K @ np.hstack([R, t.reshape(3, 1)])
print("mean reprojection error: %.3f px" % reprojection_error(P1, Xr, p1[mask]).mean())
# depth ratio check (scale is arbitrary, so compare after global scaling)
Xtrue = X[mask]; s = np.median(Xtrue[:, 2] / Xr[:, 2])
print("median relative depth error after scale alignment: %.3f%%"
      % (100 * np.median(np.abs(Xr[:, 2] * s - Xtrue[:, 2]) / Xtrue[:, 2])))
assert rot_err < 1.0 and t_err < 2.0, "pose recovery failed"
print("SELF-TEST PASSED")
