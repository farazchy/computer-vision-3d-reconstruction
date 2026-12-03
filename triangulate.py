"""Linear (DLT) triangulation and pose selection by the cheirality check."""
import numpy as np
from epipolar import decompose_essential


def triangulate_dlt(P0, P1, p0, p1):
    """Triangulate N correspondences with the DLT. P0, P1: 3x4 projection matrices.
    Returns X (N,3)."""
    n = len(p0)
    A = np.empty((n, 4, 4))
    A[:, 0] = p0[:, [0]] * P0[2] - P0[0]
    A[:, 1] = p0[:, [1]] * P0[2] - P0[1]
    A[:, 2] = p1[:, [0]] * P1[2] - P1[0]
    A[:, 3] = p1[:, [1]] * P1[2] - P1[1]
    _, _, Vt = np.linalg.svd(A)                 # batched SVD
    Xh = Vt[:, -1, :]
    return Xh[:, :3] / Xh[:, [3]]


def recover_pose(E, K0, K1, p0, p1):
    """Pick the (R, t) among the 4 solutions of E for which most points lie in front of both
    cameras. Returns R, t (unit), X (N,3) in camera-0 coordinates, and the in-front counts."""
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    best = (-1, None, None, None)
    counts = []
    for R, t in decompose_essential(E):
        P1 = K1 @ np.hstack([R, t.reshape(3, 1)])
        X = triangulate_dlt(P0, P1, p0, p1)
        z0 = X[:, 2]
        z1 = (X @ R.T + t)[:, 2]
        count = int(np.sum((z0 > 0) & (z1 > 0)))
        counts.append(count)
        if count > best[0]:
            best = (count, R, t, X)
    return best[1], best[2], best[3], counts


def reprojection_error(P, X, p):
    """Pixel distance between projected 3D points and observed points."""
    Xh = np.hstack([X, np.ones((len(X), 1))])
    proj = Xh @ P.T
    proj = proj[:, :2] / proj[:, [2]]
    return np.linalg.norm(proj - p, axis=1)
