# Two-view 3D reconstruction from scratch (Step 1)

Install:  pip install opencv-python numpy matplotlib
(opencv-python >= 4.4 is needed for cv2.SIFT_create)

Files
  io_utils.py         load Middlebury scenes (images, calib.txt, disp0.pfm)
  features.py         Harris detector (from scratch) + SIFT, ratio test + mutual check
  epipolar.py         normalized 8-point, RANSAC (LO-style), Sampson/epipolar error, E, decomposition
  triangulate.py      DLT triangulation, cheirality pose selection, reprojection error
  step1_main.py       runs everything on a scene and prints the evaluation tables
  test_synthetic.py   self-test of epipolar.py + triangulate.py (no images needed)
  make_fake_scene.py  makes a fake Middlebury-format scene to smoke-test the pipeline

Run
  1. python test_synthetic.py                      -> should end with SELF-TEST PASSED
  2. put a Middlebury 2014 scene in data/<name>/   (im0.png, im1.png, calib.txt, disp0.pfm)
  3. python step1_main.py --scene data/<name> --scale 0.25
Figures and 3D points are written to results/<name>/
