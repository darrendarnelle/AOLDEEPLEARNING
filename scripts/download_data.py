"""Download the Enron spam dataset (about 33,700 English emails) into data/raw/."""
import io
import os
import urllib.request
import zipfile

URL = "https://github.com/MWiechmann/enron_spam_data/raw/master/enron_spam_data.zip"
OUT = os.path.join("data", "raw")

os.makedirs(OUT, exist_ok=True)
print("Downloading...")
data = urllib.request.urlopen(URL).read()
zipfile.ZipFile(io.BytesIO(data)).extractall(OUT)
print("Saved to", OUT, os.listdir(OUT))
