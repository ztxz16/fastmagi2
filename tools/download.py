"""Stage the pinned public release, verifying both source and optional local copy."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

MANIFEST = Path(__file__).with_name("manifest.json")


def matches(file, entry):
    n = entry["size"]
    if not file.is_file() or file.stat().st_size != n:
        return False
    h = hashlib.sha256() if entry["sha"] else hashlib.sha1(b"blob %d\0" % n)
    with file.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest() == (entry["sha"] or entry["git"])


def stage(path, entry, endpoint, source=None, verify_only=False):
    if verify_only or path.exists():
        if not matches(path, entry):
            raise ValueError(f"Missing or invalid file {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + (".copying" if source else ".part"))
    if source:
        shutil.copyfile(source, tmp)
    elif not tmp.exists() or tmp.stat().st_size < entry["size"]:
        url = f"{endpoint}/{entry['repo']}/resolve/{entry['rev']}/{entry['path']}"
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "5", "--connect-timeout", "20", "--continue-at", "-",
                        "--output", str(tmp), url], check=True)
    if not matches(tmp, entry):
        raise ValueError(f"Checksum mismatch in {tmp}")
    tmp.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--copy-to", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

    def process(entry):
        src = args.directory / entry["dest"]
        stage(src, entry, endpoint, verify_only=args.verify_only)
        if args.copy_to:
            stage(args.copy_to / entry["dest"], entry, endpoint, src, args.verify_only)
        print("verified", entry["dest"], flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(process, entries))
    print(f"{len(entries)} files, {sum(x['size'] for x in entries)} bytes per directory")


if __name__ == "__main__":
    main()
