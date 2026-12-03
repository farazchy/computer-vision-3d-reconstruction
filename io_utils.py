"""Loading Middlebury 2014 stereo scenes (images, calibration, ground-truth disparity)."""
import os
import re
import cv2
import numpy as np


def read_pfm(path):
    """Read a .pfm file (Middlebury ground-truth disparity). Returns float32 array (H, W)."""
    with open(path, "rb") as f:
        header = f.readline().decode("latin-1").strip()
        if header not in ("PF", "Pf"):
            raise ValueError("Not a PFM file: " + path)
        channels = 3 if header == "PF" else 1
        w, h = map(int, f.readline().decode("latin-1").split())
        scale = float(f.readline().decode("latin-1").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")
    data = data.reshape((h, w, channels) if channels == 3 else (h, w))
    return np.flipud(data).astype(np.float32)   # PFM rows are stored bottom-to-top


def read_calib(path):
    """Parse Middlebury calib.txt into a dict (cam0/cam1 become 3x3 numpy arrays)."""
    calib = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.startswith("cam"):
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", val)]
                calib[key] = np.array(nums).reshape(3, 3)
            else:
                try:
                    calib[key] = float(val)
                except ValueError:
                    calib[key] = val
    return calib


def load_scene(folder, scale=0.25):
    """Load a Middlebury scene folder, optionally downscaled by `scale` (0 < scale <= 1).

    Returns a dict with: im0, im1 (BGR), g0, g1 (gray uint8), K0, K1, baseline (mm),
    doffs (px, scaled), disp0 (ground-truth disparity in scaled pixels, NaN where unknown or None).
    """
    im0 = cv2.imread(os.path.join(folder, "im0.png"))
    im1 = cv2.imread(os.path.join(folder, "im1.png"))
    if im0 is None or im1 is None:
        raise FileNotFoundError("im0.png / im1.png not found in " + folder)
    calib = read_calib(os.path.join(folder, "calib.txt"))
    K0, K1 = calib["cam0"].copy(), calib["cam1"].copy()

    disp0 = None
    pfm = os.path.join(folder, "disp0.pfm")
    if os.path.exists(pfm):
        disp0 = read_pfm(pfm)
        disp0[~np.isfinite(disp0)] = np.nan

    if scale != 1.0:
        h, w = im0.shape[:2]
        size = (int(round(w * scale)), int(round(h * scale)))
        im0 = cv2.resize(im0, size, interpolation=cv2.INTER_AREA)
        im1 = cv2.resize(im1, size, interpolation=cv2.INTER_AREA)
        S = np.diag([scale, scale, 1.0])
        K0, K1 = S @ K0, S @ K1
        if disp0 is not None:
            disp0 = cv2.resize(disp0, size, interpolation=cv2.INTER_NEAREST) * scale

    return dict(im0=im0, im1=im1,
                g0=cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), g1=cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY),
                K0=K0, K1=K1, baseline=calib.get("baseline", np.nan),
                doffs=calib.get("doffs", 0.0) * scale, disp0=disp0, calib=calib)
