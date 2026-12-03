"""Semi-global matching (SGM) written from scratch, on a census matching cost.

Pipeline:  census cost volume  ->  4- or 8-path dynamic-programming aggregation (smoothness prior)
           ->  winner-take-all  ->  sub-pixel refinement  ->  left-right check  ->  hole filling
Reference: Hirschmuller, "Stereo processing by semiglobal matching and mutual information", PAMI 2008.
"""
import cv2
import numpy as np

_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


def census_signature(gray, r=2):
    """Bit per neighbour: is it darker than the centre pixel? Robust to brightness/contrast changes."""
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


def census_cost(left, right, max_disp, r=2):
    """C[y, x, d] = Hamming distance between the census signatures of left (x, y) and right (x-d, y)."""
    SL, SR = census_signature(left, r), census_signature(right, r)
    h, w = SL.shape
    worst = float((2 * r + 1) ** 2 - 1)
    C = np.full((h, w, max_disp), worst, np.float32)
    for d in range(max_disp):
        x = SL[:, d:] ^ SR[:, :w - d]
        C[:, d:, d] = (_POP16[x & 0xFFFF] + _POP16[x >> 16]).astype(np.float32)
    return C


def _aggregate_path(Cv, Sv, gv, reverse, P1, P2, smooth_thr=10):
    """One scan direction. Cv, Sv: (n_steps, m, D) views whose first axis is the scanning axis;
    gv: (n_steps, m) gray values. Recurrence (Hirschmuller 2008, eq. 3):
       L(p, d) = C(p, d) + min( L(p-r, d), L(p-r, d+-1) + P1, min_k L(p-r, k) + P2 ) - min_k L(p-r, k)
    P2 is lowered where the image has an intensity edge (depth discontinuities often coincide)."""
    n, m, D = Cv.shape
    order = range(n - 1, -1, -1) if reverse else range(n)
    prev, prev_g = None, None
    for i in order:
        cur = Cv[i].astype(np.float32)
        if prev is None:
            L = cur
        else:
            mn = prev.min(axis=1, keepdims=True)
            up = np.full_like(prev, np.inf); up[:, 1:] = prev[:, :-1]      # L(p-r, d-1)
            dn = np.full_like(prev, np.inf); dn[:, :-1] = prev[:, 1:]      # L(p-r, d+1)
            edge = np.abs(gv[i].astype(np.float32) - prev_g) >= smooth_thr
            p2 = np.where(edge, max(P1 + 1.0, P2 / 4.0), P2).astype(np.float32)[:, None]
            cand = np.minimum(np.minimum(prev, np.minimum(up, dn) + P1), mn + p2)
            L = cur + cand - mn
        Sv[i] += L
        prev, prev_g = L, gv[i].astype(np.float32)


def _aggregate_diag(C, S, gray, dx, reverse, P1, P2, smooth_thr=10):
    """Diagonal scan: row by row (top->bottom, or bottom->top if `reverse`); the predecessor of
    pixel (y, x) is (y-1, x-dx) (or (y+1, x-dx) when reversed). Same recurrence as above,
    vectorised over the columns."""
    h, w, D = C.shape
    order = range(h - 1, -1, -1) if reverse else range(h)
    cols = np.arange(w)
    prev, prev_g = None, None
    for y in order:
        cur = C[y].astype(np.float32)
        if prev is None:
            L = cur
        else:
            pred = np.zeros_like(prev)                    # predecessor costs (finite filler where none)
            pg = gray[y].astype(np.float32).copy()
            if dx > 0:
                pred[1:], pg[1:], valid = prev[:-1], prev_g[:-1], cols >= 1
            else:
                pred[:-1], pg[:-1], valid = prev[1:], prev_g[1:], cols < w - 1
            mn = pred.min(axis=1, keepdims=True)
            up = np.full_like(pred, np.inf); up[:, 1:] = pred[:, :-1]
            dn = np.full_like(pred, np.inf); dn[:, :-1] = pred[:, 1:]
            edge = np.abs(gray[y].astype(np.float32) - pg) >= smooth_thr
            p2 = np.where(edge, max(P1 + 1.0, P2 / 4.0), P2).astype(np.float32)[:, None]
            cand = np.minimum(np.minimum(pred, np.minimum(up, dn) + P1), mn + p2)
            L = np.where(valid[:, None], cur + cand - mn, cur)
        S[y] += L
        prev, prev_g = L, gray[y].astype(np.float32)


def aggregate(C, gray, P1=8.0, P2=32.0, paths=8):
    """Sum of path costs: 4 paths (left/right/up/down) or 8 paths (plus the 4 diagonals)."""
    h, w, D = C.shape
    S = np.zeros_like(C)
    Ct, St, gt = C.transpose(1, 0, 2), S.transpose(1, 0, 2), gray.T          # horizontal scans
    _aggregate_path(Ct, St, gt, False, P1, P2)
    _aggregate_path(Ct, St, gt, True, P1, P2)
    _aggregate_path(C, S, gray, False, P1, P2)                              # vertical scans
    _aggregate_path(C, S, gray, True, P1, P2)
    if paths == 8:
        for dx in (1, -1):
            for reverse in (False, True):
                _aggregate_diag(C, S, gray, dx, reverse, P1, P2)
    return S


def _subpixel(S, dl):
    h, w, D = S.shape
    ys, xs = np.mgrid[0:h, 0:w]
    c1 = S[ys, xs, dl]
    c0 = S[ys, xs, np.clip(dl - 1, 0, D - 1)]
    c2 = S[ys, xs, np.clip(dl + 1, 0, D - 1)]
    den = c0 - 2 * c1 + c2
    off = np.zeros((h, w), np.float32)
    ok = (dl > 0) & (dl < D - 1) & (den > 1e-6)
    off[ok] = 0.5 * (c0[ok] - c2[ok]) / den[ok]
    return dl.astype(np.float32) + np.clip(off, -0.5, 0.5)


def fill_holes(disp):
    """Fill NaNs (occlusions / rejected pixels) row by row with the SMALLER of the nearest valid
    disparities to the left and right (occluded pixels belong to the background = farther away),
    then smooth with a median filter."""
    out = disp.copy()
    h, w = out.shape
    for y in range(h):
        row = out[y]
        valid = np.isfinite(row)
        if not valid.any():
            continue
        idx = np.arange(w)
        left = np.where(valid, idx, -1); left = np.maximum.accumulate(left)
        right = np.where(valid, idx, w); right = np.minimum.accumulate(right[::-1])[::-1]
        lv = np.where(left >= 0, row[np.clip(left, 0, w - 1)], np.inf)
        rv = np.where(right < w, row[np.clip(right, 0, w - 1)], np.inf)
        fill = np.minimum(lv, rv)
        fill[~np.isfinite(fill)] = np.nan
        row[~valid] = fill[~valid]
    filled = np.nan_to_num(out, nan=0.0)
    med = cv2.medianBlur(filled.astype(np.float32), 5)
    out = np.where(np.isfinite(out), med, np.nan).astype(np.float32)
    return out


def sgm(left, right, max_disp, P1=8.0, P2=32.0, lr_thresh=1.0, fill=True, census_r=2, paths=8):
    """Full SGM (4 or 8 aggregation paths). Returns (disparity, S); invalid pixels are NaN unless fill=True."""
    C = census_cost(left, right, max_disp, census_r)
    S = aggregate(C, left, P1, P2, paths)
    del C
    dl = np.argmin(S, axis=2)
    disp = _subpixel(S, dl)

    # left-right consistency: the right-image disparity map comes from the same aggregated volume
    h, w, D = S.shape
    Sr = np.full_like(S, np.inf)
    for d in range(D):
        Sr[:, :w - d, d] = S[:, d:, d]
    dr = np.argmin(Sr, axis=2)
    xs = np.arange(w)[None, :].repeat(h, 0)
    xr = np.clip(np.round(xs - disp).astype(int), 0, w - 1)
    consistent = np.abs(disp - np.take_along_axis(dr.astype(np.float32), xr, 1)) <= lr_thresh
    disp[~consistent] = np.nan
    disp[:, :1] = np.nan
    return (fill_holes(disp) if fill else disp), S