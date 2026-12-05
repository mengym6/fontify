"""Frozen CalliPhase region extraction for Run B training."""

BF_WEIGHT = 1.0
BASELINE_TEACHER_SHA256 = "9978cd311ffb31338b988ff3b81bf207652e1aa035bf7b65afd546c50a555d78"
RGB_PARENT_SHA256 = "339ae9781f4f3831b9c97a19f3c5160c72fa790dbc82157d1d7d6ddf7be17dac"

V3_BRANCH_FILE = "stage_relocalizer_v3.pth"
V3_TEACHER_SHA256 = "191deb19c9c4a11e5345dcf787ffa39148ba128f446c67e1905dff6a1a9195cf"
V3_BF_MISSING_SUPPORT = "gt-missing-residual-after-matched-gen-bf-v1"
BF_DEFECT_SUPPORT = "gen-extras-and-gt-missing-stages-plus-residual-v1"


def weight_files(directory):
    names = ["sdnet_model.pth", "model.pth", "model_extract.pth"]
    if (directory / V3_BRANCH_FILE).is_file():
        names.append(V3_BRANCH_FILE)
    return [directory / name for name in names]


def frozen_pipeline(weights, device):
    if not (weights / V3_BRANCH_FILE).is_file():
        from .pair import PairPipeline
        return PairPipeline(weights, device)
    from .v3_adapter import FrozenRecovery
    return FrozenRecovery(weights, device)
