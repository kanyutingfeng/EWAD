"""Verify the chronological B/16 ZIPs before extraction, using only the standard library."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

TAGS = {"ucf": "UCFCRIME", "cctv": "CCTVFIGHTS", "ub": "UBNORMAL"}


def verify(folder, dataset, split):
    manifest = Path(__file__).resolve().parent / "checksums" / "features_zip.sha256"
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if dataset and not name.startswith(TAGS[dataset] + "_"):
            continue
        if split and name.split("_")[2].lower() != split:
            continue
        expected[name] = digest
    if not expected:
        raise SystemExit("No archives for this dataset and split.")
    paths = {}
    for path in folder.rglob("*.zip"):
        if path.name in expected:
            paths.setdefault(path.name, []).append(path)
    valid = 0
    for name, digest in expected.items():
        candidates = paths.get(name, [])
        if len(candidates) != 1:
            print(f"Expected one {name}, found {len(candidates)}")
            continue
        h = sha256()
        with candidates[0].open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            print(f"Mismatch in {name}. Check for a pre-correction archive or incomplete transfer.")
            continue
        valid += 1
    print(f"{valid} / {len(expected)} requested archives matched the chronological release.")
    return valid == len(expected)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing downloaded ZIPs, including subfolders")
    parser.add_argument("--dataset", choices=TAGS)
    parser.add_argument("--split", choices=["train", "test", "unlisted"])
    opts = parser.parse_args()
    raise SystemExit(0 if verify(opts.folder, opts.dataset, opts.split) else 1)
