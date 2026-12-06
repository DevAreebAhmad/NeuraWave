"""Download and verify the public PG-DQSNet fall dataset into data/external/lixb123.

    uv run python scripts/fetch_public_data.py

Source: github.com/lixb123/wifi-csi-datasets, release v1.0.0 (CC BY 4.0).
Credit: X. Li et al., Electronics 15(22), 5415, 2026, doi:10.3390/electronics15225415.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://github.com/lixb123/wifi-csi-datasets/releases/download/v1.0.0/"
       "mdpi-electronics-15-5415-model-ready.zip")
SHA256 = "362cd857d856c591805ca606d1e179c73b8c06c665a5c50ff8052990a1e1db62"
DEST = Path(__file__).resolve().parents[1] / "data" / "external" / "lixb123"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / URL.rsplit("/", 1)[1]
    if not archive.exists() or sha256(archive) != SHA256:
        print(f"Downloading {URL} (about 150 MB)...")
        urllib.request.urlretrieve(URL, archive)
    if sha256(archive) != SHA256:
        print("Checksum mismatch: the download is corrupted. Delete it and retry.")
        return 1
    with zipfile.ZipFile(archive) as z:
        z.extractall(DEST / "extracted")
    print(f"OK: {DEST / 'extracted' / 'dataset.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
