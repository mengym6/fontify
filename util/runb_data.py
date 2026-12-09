"""Default Run B data and the identities of approved fixed splits."""
import hashlib
from pathlib import Path


REVIEWED_ROOT = Path("fontdata_runb_reviewed")
NO_LEAK_ROOT = Path("fontdata_runb_reviewed_no_leak")
# SHA-256 of the ordered fixed-pair file -> (BF count, JT count).
FIXED_COUNTS = {
    "314068d4258c50087131b343ab476ee5bc764a1fecc94ba6e768557cd130e7f7": (133, 96),
    "3b9373097017165b5634122acf62db67b304c4166d34ed97ca2305643f331a30": (139, 101),
    "e7f42a2dcb6a8ed4b281f4ac3ef293700b732ae46d3bfd96020b99d421f17aff": (62, 54),
}

DATA_PROFILES = {
    "reviewed_229": {
        "train_sha256": "1e50d03d4b47023c2671a0acba3329230a0d7319c0d586c6c2fb1810d839c43b",
        "val_sha256": "5a21de10e308f3f204e042203d7b17d65f96954c0523a7815a6ac8177bb4a384",
        "cache_sha256": "8798820cc0043ffc37cf6965af78fb1c12a9eff25f18e596c0fa6f7c65f3ac65",
        "fixed_counts": (133, 96),
        "train_pools": {"dual": 617, "bf_only": 263, "jt_only": 193},
        "val_len": 229,
    },
    "no_leak_116": {
        "train_sha256": "865da911fe5c6f23bc30727822b8b06c0c18645c71a7da24a1a1a6471142ca71",
        "val_sha256": "42a0533e18fa9d27df2842ae4fd5bd277b73724b127d0b39b916846b0be80c73",
        "cache_sha256": "c77e1533dd5a2ceb47bf9b4010b84eacf21705aa582be910049db61e9a467035",
        "fixed_counts": (62, 54),
        "train_pools": {"dual": 570, "bf_only": 276, "jt_only": 194},
        "val_len": 116,
    },
}


def fixed_counts(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest not in FIXED_COUNTS:
        raise ValueError("Run B requires an approved fixed validation split")
    return FIXED_COUNTS[digest]


def validation_files(root):
    return sorted((Path(root) / "val_json_clean_v2").glob("*.json"))
