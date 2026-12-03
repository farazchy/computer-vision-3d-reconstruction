"""Interest points and matching.

Two detectors are compared in the report:
  * 'harris' : Harris corner detector implemented from scratch (+ SIFT descriptors on the corners)
  * 'sift'   : OpenCV SIFT detector + descriptor
Matches are filtered with Lowe's ratio test and a mutual (left-right) consistency check.
"""
import cv2
import numpy as np


def harris_response(gray, k=0.04, sigma=1.5):
    """Harris corner response R = det(H) - k * trace(H)^2 for the smoothed gradient matrix H."""
    g = gray.astype(np.float32) / 255.0
    Ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Sxx = cv2.GaussianBlur(Ix * Ix, (0, 0), sigma)
    Syy = cv2.GaussianBlur(Iy * Iy, (0, 0), sigma)
    Sxy = cv2.GaussianBlur(Ix * Iy, (0, 0), sigma)
    det = Sxx * Syy - Sxy ** 2
    trace = Sxx + Syy
    return det - k * trace ** 2


def harris_keypoints(gray, max_points=4000, rel_thresh=0.01, nms_radius=5, border=16):
    """Non-maximum-suppressed Harris corners, strongest first."""
    R = harris_response(gray)
    size = 2 * nms_radius + 1
    local_max = (R == cv2.dilate(R, np.ones((size, size), np.uint8)))
    mask = local_max & (R > rel_thresh * R.max())
    mask[:border, :] = mask[-border:, :] = False
    mask[:, :border] = mask[:, -border:] = False
    ys, xs = np.nonzero(mask)
    order = np.argsort(-R[ys, xs])[:max_points]
    return [cv2.KeyPoint(float(xs[i]), float(ys[i]), 16) for i in order]


def detect_and_describe(gray, method="sift", max_points=4000):
    sift = cv2.SIFT_create(nfeatures=max_points if method == "sift" else 0)
    if method == "sift":
        kps, desc = sift.detectAndCompute(gray, None)
    elif method == "harris":
        kps, desc = sift.compute(gray, harris_keypoints(gray, max_points))
    else:
        raise ValueError("method must be 'sift' or 'harris'")
    return kps, desc


def match_descriptors(d1, d2, ratio=0.75, mutual=True):
    """Lowe ratio test (+ optional mutual check). Returns list of (i1, i2) index pairs."""
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn12 = bf.knnMatch(d1, d2, k=2)
    good = [m[0] for m in knn12 if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if mutual:
        back = {m.queryIdx: m.trainIdx for m in (bf.match(d2, d1))}
        good = [m for m in good if back.get(m.trainIdx) == m.queryIdx]
    return [(m.queryIdx, m.trainIdx) for m in good]


def detect_and_match(g0, g1, method="sift", max_points=4000, ratio=0.75):
    """Returns pts0, pts1 as (N, 2) float arrays of matched pixel coordinates."""
    k0, d0 = detect_and_describe(g0, method, max_points)
    k1, d1 = detect_and_describe(g1, method, max_points)
    pairs = match_descriptors(d0, d1, ratio)
    pts0 = np.array([k0[i].pt for i, _ in pairs], np.float64)
    pts1 = np.array([k1[j].pt for _, j in pairs], np.float64)
    return pts0, pts1, len(k0), len(k1)
