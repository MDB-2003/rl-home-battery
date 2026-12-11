"""download.py - Fetch the UCI dataset (~20 MB zip). Run: python -m energy_rl.download"""
import urllib.request
import zipfile

from energy_rl.data import RAW_FILE

URL = ("https://archive.ics.uci.edu/static/public/235/"
       "individual+household+electric+power+consumption.zip")

if __name__ == "__main__":
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_FILE.parent / "hpc.zip"
    print("downloading", URL)
    urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(RAW_FILE.parent)
    print("saved", RAW_FILE)
