"""download cifar-10 (torchvision, md5 checked) and the geirhos shape probes.

geirhos stimuli: github.com/rgeirhos/texture-vs-shape, CC BY 4.0 (DATASET_LICENSE
in that repo). only the 7 categories that map to cifar-10 are fetched, and for
cue-conflict only images whose texture class is also one of the 7.
"""
import argparse
import json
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


def fetch(url: str, out: Path, tries: int = 4, timeout: float = 20.0):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                body = r.read()
            out.write_bytes(body)
            return
        except OSError as e:
            print(f"retry {k + 1} {url}: {e}")
    raise RuntimeError(f"failed: {url}")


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
    for i, p in enumerate(files):
        out = dst / p.removeprefix("stimuli/")
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        fetch(f"https://raw.githubusercontent.com/{REPO}/{SHA}/{p}", out)
        if i % 100 == 0:
            print(f"geirhos {i}/{len(files)}")
    print(f"geirhos: {len(files)} files in {dst}")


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
