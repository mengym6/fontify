"""Bridge the selected v3 inference result to Fontify's original RGB loss domains."""
import torch

from .v3.calliphase_io import decode_jt
from .v3.calliphase_specialist import load_pipeline
from .v3.calliphase_v3 import RecoveryPipeline


class FrozenRecovery:
    joint_missing = True

    def __init__(self, weights, device):
        self.device = torch.device(device)
        self.model = load_pipeline(None, weights, self.device)
        if not isinstance(self.model, RecoveryPipeline):
            raise ValueError("Expected the v3 recovery branch and v2.2 specialist heads")
        for net in (*self.model.base.models, self.model.branch):
            net.eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, sample, *, include_extras=True, include_local_missing=False, include_registration=False):
        if include_extras:
            # v3 filters reverse missing fragments in the same pass as its forward match.
            return self.model.predict(sample, include_local_missing=include_local_missing,
                                      include_registration=include_registration)
        # A true JT-only training sample has no BF anchors or BF loss. Run the
        # same SDNet registration / JT decoding, without invoking the BF heads.
        refs = sample["refs"]
        if any(r["level"] != "JT" for r in refs):
            raise ValueError("Non-JT references in JT-only mode")
        parts = []
        if refs:
            grid, _ = self.model.registration_grid(sample)
            polygons = self.model.base.jt_polygons(sample, grid)
            parts = [decode_jt(sample, r, polygons[r["id"]], sample["anchors"][i])
                     for i, r in enumerate(refs)]
        return {"by_ref": parts, "extras": [], "missing_segments": []}
