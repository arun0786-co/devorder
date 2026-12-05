import importlib.util
from pathlib import Path

from devorder.data import GEIRHOS_TO_CIFAR, parse_cue_conflict

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("get_data", ROOT / "scripts" / "get_data.py")
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)


def test_manifest_subset():
    files = gd.list_files()
    kinds = [p.split("/")[1] for p in files]
    assert kinds.count("edges") == 70 and kinds.count("filled-silhouettes") == 70
    cc = [p for p in files if "/style-transfer-preprocessed-512/" in p]
    assert len(cc) == 210
    for p in cc:
        s, t = parse_cue_conflict(p.split("/")[-1])
        assert s in GEIRHOS_TO_CIFAR and t in GEIRHOS_TO_CIFAR and s != t


def test_want_filters():
    assert gd.want("stimuli/edges/cat/cat1.png")
    assert not gd.want("stimuli/edges/bear/bear1.png")
    assert not gd.want("stimuli/style-transfer-preprocessed-512/cat/cat1-bear2.png")
    assert gd.want("stimuli/style-transfer-preprocessed-512/cat/cat1-dog2.png")
