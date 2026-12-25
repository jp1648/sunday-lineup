"""Compare an authenticated revision with the same staged data on the SSD."""
import math
import os
import subprocess
import sys
from pathlib import Path

import requests


def same_metadata(a, b):
    """Allow numerical roundoff across CPU architectures, preserving feed fields."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_metadata(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_metadata(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
    return a == b


def verify(url, bundle):
    os.environ["SIM_DATA"] = str(bundle / "snapshot")
    sys.path.insert(0, str(bundle))
    from app import Lab

    token = subprocess.check_output(
        ["gcloud", "auth", "print-identity-token"], text=True
    ).strip()
    with requests.Session() as client:
        client.headers["Authorization"] = f"Bearer {token}"
        meta = client.get(f"{url}/meta", timeout=125)
        meta.raise_for_status()
        lab = Lab()
        if not same_metadata(meta.json()["players"], lab.meta["players"]):
            raise ValueError("Feed or player metadata changed during deployment")
        for engine in ("benchmark", "events"):
            params = {"engine": engine}
            response = client.post(f"{url}/run", json=params, timeout=125)
            response.raise_for_status()
            cloud = response.json()["ppr"]
            local = lab.run(params)["ppr"]
            if cloud.keys() != local.keys():
                raise ValueError("Different rosters")
            gap = max(abs(cloud[i] - local[i]) for i in local)
            print(engine, len(local), "players, largest mean PPR difference", gap)
            if gap > 0.01:
                raise ValueError("Cloud and SSD scores differ by more than 0.01 PPR")


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]))
