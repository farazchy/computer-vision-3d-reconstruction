"""Download extra Middlebury 2014 scenes (the '-perfect' = rectified versions) into data/.

    python download_scenes.py                 # Cable and Couch (about 0.7 GB and 1 GB)
    python download_scenes.py Flowers Mask    # any scene names from the Middlebury 2014 page

If a download fails with 404, fetch the zip manually from
https://vision.middlebury.edu/stereo/data/scenes2014/ , unzip into data/ and rename the folder
(remove the '-perfect' suffix).
"""
import os, shutil, sys, urllib.request, zipfile

names = sys.argv[1:] or ["Cable", "Couch"]
os.makedirs("data", exist_ok=True)


def progress(blocks, bsize, total):
    if total > 0 and blocks % 400 == 0:
        print(f"\r   {min(100, 100 * blocks * bsize // total)}%", end="", flush=True)


for scene in names:
    if os.path.exists(f"data/{scene}/im0.png"):
        print(f"{scene}: already present, skipping")
        continue
    url = f"https://vision.middlebury.edu/stereo/data/scenes2014/zip/{scene}-perfect.zip"
    print(f"{scene}: downloading {url}")
    try:
        urllib.request.urlretrieve(url, "data/tmp.zip", progress)
    except Exception as e:
        print(f"\n   FAILED: {e}")
        continue
    print("\n   unzipping...")
    with zipfile.ZipFile("data/tmp.zip") as z:
        z.extractall("data")
    os.remove("data/tmp.zip")
    if os.path.exists(f"data/{scene}"):
        shutil.rmtree(f"data/{scene}")
    os.rename(f"data/{scene}-perfect", f"data/{scene}")
    print(f"   done: data/{scene}  {sorted(os.listdir(f'data/{scene}'))[:6]} ...")
print("\nScenes now in data/:", [d for d in os.listdir("data") if os.path.isdir(f"data/{d}")])