"""Epipolar geometry from scratch: normalized 8-point algorithm, RANSAC, error measures,
essential matrix and its decomposition."""
import numpy as np


def to_h(p):
    """(N,2) -> (N,3) homogeneous."""
    return np.hstack([p, np.ones((len(p), 1))])


def normalize_points(p):
    """Hartley normalization: translate centroid to origin, scale mean distance to sqrt(2)."""
    c = p.mean(axis=0)
    d = np.mean(np.linalg.norm(p - c, axis=1))
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]],
                  [0, s, -s * c[1]],
                  [0, 0, 1.0]])
    return (to_h(p) @ T.T)[:, :2], T


def enforce_rank2(F):
    U, S, Vt = np.linalg.svd(F)
    S[2] = 0.0
    return U @ np.diag(S) @ Vt


def eight_point(p0, p1, normalize=True):
    """Estimate F with  x1^T F x0 = 0  from >= 8 correspondences p0[i] <-> p1[i]."""
    if normalize:
        q0, T0 = normalize_points(p0)
        q1, T1 = normalize_points(p1)
    else:
        q0, q1, T0, T1 = p0, p1, np.eye(3), np.eye(3)
    x0, y0, x1, y1 = q0[:, 0], q0[:, 1], q1[:, 0], q1[:, 1]
    A = np.stack([x1 * x0, x1 * y0, x1, y1 * x0, y1 * y0, y1, x0, y0, np.ones_like(x0)], axis=1)
    _, _, Vt = np.linalg.svd(A)
    F = enforce_rank2(Vt[-1].reshape(3, 3))
    F = T1.T @ F @ T0                      # undo normalization
    return F / np.linalg.norm(F)


def sampson_distance(F, p0, p1):
    """Squared Sampson (first-order geometric) error per correspondence."""
    x0, x1 = to_h(p0), to_h(p1)
    Fx0 = x0 @ F.T                          # F x0
    Ftx1 = x1 @ F                           # F^T x1
    num = np.sum(x1 * Fx0, axis=1) ** 2
    den = Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2
    return num / np.maximum(den, 1e-18)


def epipolar_distance(F, p0, p1):
    """Symmetric point-to-epipolar-line distance in pixels (average of both images)."""
    x0, x1 = to_h(p0), to_h(p1)
    l1 = x0 @ F.T                           # epipolar line in image 1 for points of image 0
    l0 = x1 @ F                             # epipolar line in image 0 for points of image 1
    d1 = np.abs(np.sum(x1 * l1, axis=1)) / np.hypot(l1[:, 0], l1[:, 1])
    d0 = np.abs(np.sum(x0 * l0, axis=1)) / np.hypot(l0[:, 0], l0[:, 1])
    return 0.5 * (d0 + d1)


def ransac_fundamental(p0, p1, thresh=1.0, max_iters=3000, confidence=0.999, normalize=True,
                       local_opt=True, seed=0):
    """RANSAC around the 8-point algorithm. `thresh` is an inlier distance in pixels
    (compared with the Sampson distance). Returns (F, inlier_mask).

    A model from a minimal 8-point sample is very noise sensitive (a few pixels of error even
    for 0.5 px noise), so with `local_opt=True` (LO-RANSAC style) each promising model is
    refitted on its inliers in stages, with a shrinking threshold (10x, 5x, 2x `thresh`),
    before being scored with `thresh`."""
    rng = np.random.default_rng(seed)
    n = len(p0)
    if n < 8:
        raise ValueError("need at least 8 matches, got %d" % n)
    t2 = thresh ** 2
    best_mask, best_count = None, 0
    iters, i = max_iters, 0
    while i < iters:
        i += 1
        idx = rng.choice(n, 8, replace=False)
        try:
            F = eight_point(p0[idx], p1[idx], normalize)
            err = sampson_distance(F, p0, p1)
            if local_opt:
                if (err < (10 * thresh) ** 2).sum() < max(8, 0.5 * best_count):
                    continue                                   # hopeless sample, skip refinement
                for mult in (10, 5, 2):
                    loose = err < (mult * thresh) ** 2
                    if loose.sum() < 8:
                        break
                    F = eight_point(p0[loose], p1[loose], normalize)
                    err = sampson_distance(F, p0, p1)
        except np.linalg.LinAlgError:
            continue
        mask = err < t2
        count = int(mask.sum())
        if count > best_count:
            best_mask, best_count = mask, count
            w = count / n                                   # adaptive number of iterations
            if w >= 1.0:
                break
            p_clean = w ** 8                                # P(all 8 sampled points are inliers)
            if p_clean > 1e-12:
                iters = min(max_iters, int(np.log(1 - confidence) / np.log1p(-p_clean)) + 1)
    if best_mask is None or best_count < 8:
        raise RuntimeError("RANSAC failed to find a consistent model")
    F = eight_point(p0[best_mask], p1[best_mask], normalize)   # final refit on all inliers
    return F, sampson_distance(F, p0, p1) < t2


def essential_from_fundamental(F, K0, K1):
    """E = K1^T F K0 (calibrated case)."""
    return K1.T @ F @ K0


def decompose_essential(E):
    """Four candidate (R, t) pairs; t is a unit vector (scale is unobservable)."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    R1, R2 = U @ W @ Vt, U @ W.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]
