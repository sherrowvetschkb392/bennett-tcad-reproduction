"""Fetch the exact research archive required for the experiments."""

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from ws2.paper.recheck import ARCHIVE, DIGEST, check_archive

COMMIT = "908a185c6dca960c1c7be411957a174d902a2193"
URL = f"https://codeload.github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/zip/{COMMIT}"


def main():
    if not ARCHIVE.is_file():
        print("Downloading", URL)
        with NamedTemporaryFile(dir=ARCHIVE.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(URL, timeout=180) as stream, partial.open("wb") as f:
                shutil.copyfileobj(stream, f)
            check_archive(partial)
            os.replace(partial, ARCHIVE)
        finally:
            partial.unlink(missing_ok=True)
    else:
        check_archive()
    print("SHA-256", DIGEST)
    with ZipFile(ARCHIVE) as z:
        entries = z.namelist()
        root = entries[0]
        if not root.endswith(COMMIT + "/"):
            raise ValueError("Unexpected upstream revision")
        for suffix in ("variables.csv", "IdVg_Vds=0.1.csv", "IdVg_Vds=1.0.csv"):
            count = sum(k.endswith("/" + suffix) for k in entries)
            print(suffix, count)
            if count != 26000:
                raise ValueError("Incomplete data")
        for name in ("NN_forward", "NN_forward_well_trained", "NN_inverse"):
            data = z.read(root + "models/" + name + ".keras")
            print(name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
