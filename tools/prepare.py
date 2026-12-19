"""Check archive structure on the Colab CPU instance, sync official TSL-300 metadata, and extract features."""
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile
import requests
from dataset import SPECS, NAMES, digest
from extract_data import Parts, extract

TSL300_BASE = "https://raw.githubusercontent.com/nku-zhichengzhang/TSL300/main/dataset/VideoSenti/"
META_SPECS = {
    "split_train.txt": ("split_train.txt", 4880, "275d9c46316eeae1eb321a1287931ac779e44336bc4ba01e236403c29eefabd9"),
    "split_test.txt": ("split_test.txt", 2483, "caab26b3dc99022731dd6b15f2192c052445aff2527959282d8c2d1615d9847a"),
    "fps_dict.json": ("fps_dict.json", 11945, "396397309c0915a0baa50aa265fe104b76d30fc74c453b3ae7541db0a2280e01"),
    "point_label.csv": ("point_gaussian/point_labels.csv", 53005, "0db28a43e0fea598d5149b7db6b30bb4033eced84bd29e958d89017ab347155e"),
    "gt.json": ("videosenti_gt.json", 99631, "762afd8f56af4b0ac536d4338ee26986ba6d21f5c3673f9036777ec67ff77a6e"),
}


def ensure_metadata(folder, data):
    cache = Path(folder) / "metadata"
    cache.mkdir(parents=True, exist_ok=True)
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    for local_name, (remote_rel, size, sha) in META_SPECS.items():
        cached = cache / local_name
        if not cached.is_file() or cached.stat().st_size != size or digest(cached) != sha:
            r = requests.get(TSL300_BASE + remote_rel, timeout=30)
            r.raise_for_status()
            payload = r.content
            if len(payload) != size or hashlib.sha256(payload).hexdigest() != sha:
                raise RuntimeError(f"Metadata checksum mismatch for {local_name}")
            tmp = cached.with_suffix(cached.suffix + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, cached)
            print("Cached verified metadata", local_name, size, sha[:12], flush=True)
        dest = data / local_name
        if not dest.is_file() or dest.stat().st_size != size or digest(dest) != sha:
            tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(cached, tmp_dest)
            os.replace(tmp_dest, dest)


def prepare(folder, data, output):
    paths = [folder / name for name in NAMES]
    for p, (size, _) in zip(paths, SPECS):
        if p.stat().st_size != size:
            raise IOError(f"Unexpected archive size {p.name}")
    with io.BufferedReader(Parts(paths), buffer_size=8 << 20) as stream:
        with zipfile.ZipFile(stream) as z:
            meta = [(e.filename, e.file_size) for e in z.infolist()]
    output.mkdir(parents=True, exist_ok=True)
    (output / "archive_inventory.json").write_text(json.dumps(meta, indent=1), encoding="utf8")
    print("Archive members", len(meta), Counter(Path(k).suffix for k, _ in meta).most_common(12), flush=True)
    ensure_metadata(folder, data)
    extract(paths, data)
    print("Data ready", data, flush=True)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
