"""download cifar-10 (torchvision, md5 checked) and the geirhos shape probes.

geirhos stimuli: github.com/rgeirhos/texture-vs-shape, CC BY 4.0 (DATASET_LICENSE
in that repo). only the 7 categories that map to cifar-10 are fetched, and for
cue-conflict only images whose texture class is also one of the 7.
"""
import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = "rgeirhos/texture-vs-shape"
SHA = "ccd0c01d42c0a8a834e90ec141e7f24fa915dc23"
CLASSES = {"airplane", "car", "bird", "cat", "dog", "boat", "truck"}
KINDS = ("style-transfer-preprocessed-512", "filled-silhouettes", "edges")


def want(path: str) -> bool:
    parts = path.split("/")
    if len(parts) != 4 or parts[0] != "stimuli" or parts[1] not in KINDS or parts[2] not in CLASSES:
        return False
    if parts[1] == "style-transfer-preprocessed-512":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from devorder.data import parse_cue_conflict
        s, t = parse_cue_conflict(parts[3])
        return t in CLASSES and s != t
    return parts[3].endswith(".png")


def fetch_many(pairs: list[tuple[str, Path]], timeout: float = 60.0):
    """one curl process for all files so the connection is reused. on this machine
    each new tls connection to raw.githubusercontent.com took ~15 s, and python's
    urllib stalled for minutes per file."""
    if not pairs:
        return
    cfg = "".join(f'url = "{u}"\noutput = "{o}"\n' for u, o in pairs)
    for o in {o.parent for _, o in pairs}:
        o.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["curl", "-sSfL", "--retry", "3", "--max-time", str(timeout), "-K", "-"],
                       input=cfg, text=True)
    bad = [o for _, o in pairs if not o.exists() or o.stat().st_size == 0]
    for o in bad:
        o.unlink(missing_ok=True)
    if r.returncode or bad:
        raise RuntimeError(f"curl exit {r.returncode}, {len(bad)} files missing; rerun to resume")


MANIFEST = Path(__file__).with_name("geirhos_manifest.txt")


def list_files() -> list[str]:
    """file list at SHA. read from the committed manifest (made from the git tree
    api once) so the anonymous api rate limit does not matter; fall back to the api."""
    if MANIFEST.exists():
        paths = [l.split()[1] for l in MANIFEST.read_text().splitlines() if l.strip()]
    else:
        url = f"https://api.github.com/repos/{REPO}/git/trees/{SHA}?recursive=1"
        tree = json.load(urllib.request.urlopen(url, timeout=30))["tree"]
        paths = [t["path"] for t in tree if t["type"] == "blob"]
    return [p for p in paths if want(p)]


def get_geirhos(dst: Path):
    files = list_files()
    todo = [(f"https://raw.githubusercontent.com/{REPO}/{SHA}/{p}", dst / p.removeprefix("stimuli/"))
            for p in files]
    todo = [(u, o) for u, o in todo if not o.exists()]
    print(f"geirhos: {len(files)} files, {len(todo)} to fetch", flush=True)
    fetch_many(todo)
    print(f"geirhos: done, {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    a = ap.parse_args()
    root = Path(a.root)
    from torchvision.datasets import CIFAR10
    CIFAR10(str(root / "cifar10"), train=True, download=True)
    CIFAR10(str(root / "cifar10"), train=False, download=True)
    get_geirhos(root / "geirhos")


if __name__ == "__main__":
    main()
