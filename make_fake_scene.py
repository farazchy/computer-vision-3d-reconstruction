"""Creates a fake rectified stereo scene in Middlebury format (for testing the code only)."""
import os, sys, cv2, numpy as np

def write_pfm(path, a):
    with open(path, "wb") as f:
        f.write(b"Pf\n%d %d\n-1.0\n" % (a.shape[1], a.shape[0]))
        np.flipud(a).astype("<f4").tofile(f)

out = sys.argv[1] if len(sys.argv) > 1 else "data/Fake"
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
H, W = 800, 1100
tex = (rng.random((H // 4, W // 4)) * 255).astype(np.uint8)
tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_CUBIC)
tex = cv2.GaussianBlur(tex, (0, 0), 1.2)
# piecewise-planar disparity: a ramp plus two raised boxes
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
disp = 20 + 0.03 * xx + 0.02 * yy
disp[200:500, 250:600] = 70; disp[400:700, 700:1000] = 55
# right image: im1(x - d, y) = im0(x, y)  -> sample im0 at x + d
map_x = (xx + disp).astype(np.float32)
im0c = cv2.merge([tex, np.roll(tex, 7, 1), np.roll(tex, 13, 0)])
im1c = cv2.remap(im0c, map_x, yy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
cv2.imwrite(f"{out}/im0.png", im0c); cv2.imwrite(f"{out}/im1.png", im1c)
write_pfm(f"{out}/disp0.pfm", disp.astype(np.float32))
f_ = 1500.0; baseline = 160.0
open(f"{out}/calib.txt", "w").write(
    f"cam0=[{f_} 0 {W/2}; 0 {f_} {H/2}; 0 0 1]\ncam1=[{f_} 0 {W/2}; 0 {f_} {H/2}; 0 0 1]\n"
    f"doffs=0\nbaseline={baseline}\nwidth={W}\nheight={H}\nndisp=100\n")
print("wrote", out)
