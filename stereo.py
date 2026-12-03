"""Dense stereo on a rectified pair: block matching from scratch (cost volume) and OpenCV SGBM."""
import cv2
import numpy as np


def cost_volume(left, right, max_disp, win=9, cost="SAD"):
    """Matching cost for every pixel and disparity: volume[d, y, x] compares the window around
    left pixel (x, y) with the window around right pixel (x - d, y). Aggregation = box filter."""
    L, R = left.astype(np.float32), right.astype(np.float32)
    h, w = L.shape
    vol = np.full((max_disp, h, w), 1e9, np.float32)
    for d in range(max_disp):
        diff = L[:, d:] - R[:, :w - d]
        diff = np.abs(diff) if cost == "SAD" else diff * diff
        vol[d, :, d:] = cv2.boxFilter(diff, -1, (win, win), normalize=False)
    return vol


def block_matching(left, right, max_disp, win=9, cost="SAD", lr_check=False, subpixel=False,
                   uniqueness=0.0):
    """Winner-take-all block matching with optional extras (all from scratch):
      lr_check   : left-right consistency check -> NaN where inconsistent
      subpixel   : parabola fit through the 3 costs around the minimum
      uniqueness : reject pixels whose best cost is not at least `uniqueness` better than the
                   best cost at a disparity >= 2 away (removes textureless regions)."""
    vol = cost_volume(left, right, max_disp, win, cost)
    h, w = vol.shape[1:]
    dl = np.argmin(vol, axis=0)
    disp = dl.astype(np.float32)

    if uniqueness > 0:
        c1 = np.take_along_axis(vol, dl[None], 0)[0]
        v2 = vol.copy()
        for off in (-1, 0, 1):
            np.put_along_axis(v2, np.clip(dl + off, 0, max_disp - 1)[None], np.inf, 0)
        c2 = v2.min(axis=0)
        disp[~(c2 > c1 * (1.0 + uniqueness) + 1e-3)] = np.nan
        del v2

    if subpixel:
        c0 = np.take_along_axis(vol, np.clip(dl - 1, 0, max_disp - 1)[None], 0)[0]
        c1 = np.take_along_axis(vol, dl[None], 0)[0]
        c2 = np.take_along_axis(vol, np.clip(dl + 1, 0, max_disp - 1)[None], 0)[0]
        den = c0 - 2 * c1 + c2
        ok = (dl > 0) & (dl < max_disp - 1) & (den > 1e-6)
        disp[ok] += 0.5 * (c0[ok] - c2[ok]) / den[ok]

    if lr_check:
        vol_r = np.full_like(vol, 1e9)
        for d in range(max_disp):
            vol_r[d, :, :w - d] = vol[d, :, d:]
        dr = np.argmin(vol_r, axis=0)
        xs = np.arange(w)[None, :].repeat(h, 0)
        xr = np.clip(xs - dl, 0, w - 1)
        consistent = np.abs(dl - np.take_along_axis(dr, xr, 1)) <= 1
        disp[~consistent] = np.nan
    return disp


def sgbm(left, right, max_disp, block=5):
    """OpenCV semi-global block matching (reference method). Invalid pixels -> NaN."""
    max_disp = int(np.ceil(max_disp / 16.0) * 16)
    m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=max_disp, blockSize=block,
                              P1=8 * block ** 2, P2=32 * block ** 2, uniquenessRatio=10,
                              speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
                              mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = m.compute(left, right).astype(np.float32) / 16.0
    d[d < 0] = np.nan
    return d


def evaluate_disparity(pred, gt, thresholds=(1.0, 2.0)):
    """Metrics on pixels where ground truth exists. Bad-pixel rates are computed over all
    valid GT pixels (pixels the method left empty count as bad), and also over the pixels
    the method actually produced. Also returns coverage."""
    valid = np.isfinite(gt) & (gt > 0)
    produced = valid & np.isfinite(pred)
    err = np.abs(pred - gt)
    out = {"coverage": 100.0 * produced.sum() / valid.sum()}
    for t in thresholds:
        out[f"bad{t:g}_all"] = 100.0 * (1 - ((err <= t) & produced).sum() / valid.sum())
        out[f"bad{t:g}_prod"] = 100.0 * (err[produced] > t).mean()
    out["rmse"] = float(np.sqrt(np.mean(err[produced] ** 2)))
    return out


def disparity_to_points(disp, K, baseline, doffs, colors=None, step=2):
    """Back-project a disparity map to 3D (camera-0 frame, same units as `baseline`)."""
    h, w = disp.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    d = disp[ys, xs]
    ok = np.isfinite(d) & (d > 0)
    Z = K[0, 0] * baseline / (d[ok] + doffs)
    X = (xs[ok] - K[0, 2]) * Z / K[0, 0]
    Y = (ys[ok] - K[1, 2]) * Z / K[1, 1]
    pts = np.column_stack([X, Y, Z])
    cols = None if colors is None else colors[ys[ok], xs[ok]][:, ::-1]   # BGR -> RGB
    return pts, cols


def write_ply(path, pts, cols):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(pts))
        for p, c in zip(pts, cols):
            f.write("%.3f %.3f %.3f %d %d %d\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))