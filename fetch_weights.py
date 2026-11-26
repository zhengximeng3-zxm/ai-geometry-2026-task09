"""Fetch the pinned public checkpoint and verify it before installation."""

import argparse
import hashlib
import os
from pathlib import Path

import requests

EXPECTED = "491a08f1922713df67099dfb7ffceaa6e039fd3953f99f80ecd7178d727c7f3f"
REV = "47e04daac585b2ce1cbbc72a42c0bf11971acddd"


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument(
        "--direct",
        action="store_true",
        help="Ignore system proxy for this single request",
    )
    p.add_argument("--weights", default="local")
    a = p.parse_args()
    dest = Path(a.weights) / "model.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and digest(dest) == EXPECTED:
        print("Point encoder SHA-256 verified")
        return
    import tempfile

    s = requests.Session()
    s.trust_env = not a.direct
    url = f"{a.endpoint.rstrip('/')}/OpenShape/openshape-pointbert-vitb32-rgb/resolve/{REV}/model.pt"
    partial = None
    try:
        with s.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                partial = Path(stream.name)
                for b in response.iter_content(1048576):
                    stream.write(b)
        if digest(partial) != EXPECTED:
            raise ValueError("Invalid checkpoint checksum")
        os.replace(partial, dest)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
