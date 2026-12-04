"""Default Run B data and the identities of the two published fixed splits."""
import hashlib
from pathlib import Path


REVIEWED_ROOT = Path("fontdata_runb_reviewed")
# SHA-256 of the ordered fixed-pair file -> (BF count, JT count).
FIXED_COUNTS = {
    "314068d4258c50087131b343ab476ee5bc764a1fecc94ba6e768557cd130e7f7": (133, 96),
    "3b9373097017165b5634122acf62db67b304c4166d34ed97ca2305643f331a30": (139, 101),
}


def fixed_counts(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest not in FIXED_COUNTS:
        raise ValueError("Run B requires an approved fixed validation split")
    return FIXED_COUNTS[digest]


def validation_files(root):
    return sorted((Path(root) / "val_json_clean_v2").glob("*.json"))
