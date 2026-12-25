"""Read immutable private data-only releases shared by the app and tracker."""
import io
import json
import os
import shutil
from urllib.parse import quote
from zipfile import ZipFile, ZIP_DEFLATED

import requests
from data import C, D

BASE = C["week"]
YEAR = C["season"]
END = C["championship"]


class Bucket:
    def __init__(self):
        bucket = os.environ["MODEL_BUCKET"]
        token = requests.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"}, timeout=5,
        )
        token.raise_for_status()
        self.session = requests.Session()
        self.session.headers["Authorization"] = "Bearer " + token.json()["access_token"]
        self.path = "/storage/v1/b/" + bucket + "/o"

    def get(self, name, optional=False):
        url = "https://storage.googleapis.com" + self.path + "/" + quote(name, safe="")
        result = self.session.get(url, params={"alt": "media"}, timeout=60)
        if optional and result.status_code == 404:
            return None
        result.raise_for_status()
        return result.content

    def publish(self, name, payload):
        result = self.session.post("https://storage.googleapis.com/upload" + self.path,
                                   params={"uploadType": "media", "name": name,
                                           "ifGenerationMatch": 0},
                                   headers={"Content-Type": "application/zip"},
                                   data=payload, timeout=90)
        result.raise_for_status()


def key(w):
    return f"weekly/{YEAR}-{w:02d}.zip"


def files(w):
    names = {"players.csv", "current.parquet", "lines.csv", "independent.json",
             f"{YEAR}.csv", f"pbp-{YEAR}.parquet", f"context-{YEAR}-{w}.json",
             "training.json", "enhanced.json"}
    for week in range(BASE, w):
        names.add(f"{YEAR}-{week}-stats.csv")
    for week in range(BASE+1, w+1):
        names.add(f"{YEAR}-{week}-projections.csv")
    return names


def package(w):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for name in sorted(files(w)):
            z.write(D / name, name)
    return buffer.getvalue()


def install(payload, w, folder):
    with ZipFile(io.BytesIO(payload)) as z:
        if set(z.namelist()) != files(w) or len(z.namelist()) != len(files(w)):
            raise ValueError("Unexpected release contents")
        meta = json.loads(z.read("independent.json"))
        if (meta["season"], meta["week"]) != (YEAR, w):
            raise ValueError("Incorrect model week")
        for name in files(w):
            with z.open(name) as source, (folder / name).open("wb") as dest:
                shutil.copyfileobj(source, dest)


def latest(current, bucket=None):
    if current >= END or not os.getenv("MODEL_BUCKET"):
        return None
    store = bucket or Bucket()
    for w in range(END, current, -1):
        data = store.get(key(w), optional=True)
        if data is not None:
            return w, data
    return None


def activate():
    item = latest(C["week"])
    if item:
        week, payload = item
        install(payload, week, D)
        C["week"] = week
        print("Loaded trained model", YEAR, week)
