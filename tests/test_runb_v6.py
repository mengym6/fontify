"""Stage transitions on the real Run B methods, using the tiny CPU test model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_dual_model import instance_targets, sample_inputs, small_model
from util.pixel_mask import expand_mask


@pytest.mark.parametrize("epoch,pixel,bright", [(0, False, True), (29, True, True), (29, True, False)])
def test_f1_only_runs_plain_reconstruction_with_per_example_masks(epoch, pixel, bright, monkeypatch):
    original = small_model()
    staged = small_model(dual=True)
    staged.load_state_dict(original.state_dict(), strict=False)
    staged.f1_only_epochs = 30
    staged.f1_full_probability = 0.1
    encode = Mock(wraps=staged.forward_encoder)
    monkeypatch.setattr(staged, "forward_encoder", encode)
    forbid = Mock(side_effect=AssertionError("F2 or Stroke called in F1-only stage"))
    monkeypatch.setattr(staged, "_dual_full_prediction", forbid)
    monkeypatch.setattr(staged, "stroke_regions", forbid, raising=False)

    image, target, mask, valid = sample_inputs()
    # The original loss has an absolute visible-RGB sum cutoff. A bright canvas
    # makes this tiny fixture large enough in intensity to retain pixel gradients.
    if bright:
        target += 8
    if pixel:
        mask = expand_mask(mask, target, staged.patch_size)[:, 0].clone()
        mask[:, 1, 1] = True  # partial patches survive on the semantic samples
    # Pick a reproducible seed giving one Bernoulli success and one failure.
    seed = next(s for s in range(100) if
                (torch.rand(2, generator=torch.Generator().manual_seed(s)) < .1).sum() == 1)
    torch.manual_seed(seed)
    actual = staged(image, target, mask.clone(), valid.clone(), epoch=epoch,
                    no_gan=True, dual_targets=None)
    encode.assert_called_once()
    forbid.assert_not_called()
    assert actual[8] is None
    chosen = actual[6].reshape_as(mask)
    full = torch.zeros_like(mask)
    full[:, mask.shape[1] // 2:] = True
    using_full = (chosen == full).flatten(1).all(1)
    assert using_full.sum() == 1
    torch.testing.assert_close(chosen[~using_full], mask[~using_full])
    expected_valid = valid.clone()
    if pixel and not bright:
        # The legacy full patch view ignores blank references. Preserve that rule
        # on native full rows without suppressing semantic BF rows in this batch.
        expected_valid[using_full] = 0
    expected = original(image, target, chosen, expected_valid, epoch=epoch, no_gan=True)
    for got, want in zip(actual[:8], expected[:8]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert all(value > 0 for value in actual[1:4])  # pixel, VGG, edge
    actual[0].backward()
    for param in (staged.patch_embed.proj.weight, staged.decoder_pred[-1].weight):
        assert param.grad is not None and param.grad.abs().sum() > 0
    for module in (staged.dual_head, staged.dual_fusion):
        assert all(param.grad is None for param in module.parameters())

    torch.testing.assert_close(staged.predict_full(image, target, f1_only=True),
                               original.predict_full(image, target), rtol=0, atol=0)
    forbid.assert_not_called()


def test_epoch31_direct_start_matches_existing_v5_stroke_losses_and_gradients():
    original = small_model(dual=True)
    staged = small_model(dual=True)
    staged.f1_only_epochs = 30
    staged.f1_full_probability = 0.1
    # Loading identical weights directly at this epoch also covers resume without
    # a preceding warmup forward or a stateful transition in the model.
    staged.load_state_dict(original.state_dict())
    inputs = sample_inputs()
    labels = instance_targets([True, False])
    labels["has_bf"] = torch.tensor([True, False])
    labels["stroke_reference"] = (None, None)
    parts = labels["voro"][:, None] == torch.arange(1, 5)[None, :, None, None]
    regions = SimpleNamespace(bf=parts[:, :1], gen_parts=parts, gt_parts=parts,
                              matched=labels["instance_valid"])
    expected, actual = [], []
    for model, result in ((original, expected), (staged, actual)):
        model.stroke_regions = Mock(return_value=regions)
        output = model(*inputs, epoch=30, no_gan=True, dual_targets=labels)
        model.stroke_regions.assert_called_once()
        result.extend(output[:8])
        result.extend(output[8][name] for name in
                      ("L_pen", "L_full", "J", "L_H", "R_pen", "R_global", "R_BF"))
        output[0].backward()
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    grads = dict(original.named_parameters())
    for name, param in staged.named_parameters():
        reference_grad = grads[name].grad
        assert (param.grad is None) == (reference_grad is None), name
        if reference_grad is not None:
            torch.testing.assert_close(param.grad, reference_grad, rtol=0, atol=0)
    assert staged.dual_fusion.projection.weight.grad.abs().sum() > 0


def test_ddp_steps_across_f1_only_to_dual_boundary(tmp_path):
    dist = torch.distributed
    if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("requires an unused Gloo process group")
    try:
        dist.init_process_group("gloo", rank=0, world_size=1,
                                init_method=f"file://{tmp_path}/gloo-store")
    except RuntimeError as error:
        if "Operation not permitted" not in str(error):
            raise
        # Restricted workspaces can exercise the same DDP reducer with
        # PyTorch's in-process single-rank collective backend.
        pytest.importorskip("torch.testing._internal.distributed.multi_threaded_pg")
        dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        model = small_model(dual=True)
        model.f1_only_epochs = 30
        wrapped = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=.001)
        labels = instance_targets([True, False])
        # A following forward exposes unfinished DDP reductions from the prior step.
        for epoch in (29, 30, 31):
            optimizer.zero_grad(set_to_none=True)
            loss = wrapped(*sample_inputs(), epoch=epoch, no_gan=True, dual_targets=labels)[0]
            loss.backward()
            if epoch == 29:
                assert all(param.grad is None for param in model.dual_head.parameters())
            else:
                assert any(param.grad is not None and param.grad.abs().sum() > 0
                           for param in model.dual_head.parameters())
            optimizer.step()
    finally:
        dist.destroy_process_group()
