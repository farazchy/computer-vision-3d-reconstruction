import urllib.request, zipfile, os, shutil
scene = "Adirondack"
url = f"https://vision.middlebury.edu/stereo/data/scenes2014/zip/{scene}-perfect.zip"
os.makedirs("data", exist_ok=True)
print("downloading...")
urllib.request.urlretrieve(url, "data/tmp.zip")
with zipfile.ZipFile("data/tmp.zip") as z:
    z.extractall("data")
os.remove("data/tmp.zip")
if os.path.exists(f"data/{scene}"):
    shutil.rmtree(f"data/{scene}")
os.rename(f"data/{scene}-perfect", f"data/{scene}")
print("done:", os.listdir(f"data/{scene}"))