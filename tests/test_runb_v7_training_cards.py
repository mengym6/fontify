from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from data.dual_dataset import DualDataset, fixed_augmentation_seed, MEAN, STD
from data.v7_dataset import BF_MASK_REGIONS
from stroke_extraction.masked_preview import recognize_masked_bf, resize_mask
from stroke_extraction.pair import SIZE
from tools.stroke_tb_preview import stroke_layers, stroke_section


@pytest.mark.parametrize("total", [3, 10, 11, 28])
def test_bf_draw_seals_distinct_ids_and_real_union(tmp_path, total):
    ds = DualDataset.__new__(DualDataset)
    ds.root = tmp_path
    ds.image_size = 448
    ds.num_mask_annotations_bf = BF_MASK_REGIONS
    row = {"target_path": "sample.png", "bf_semantic_mask_path": "bf.npy"}
    ids = [3 * i + 19 for i in range(total)]
    ds._cache_metadata = {
        "bf_coordinate_audit": {"records": {"sample.png": {"annotation_ids": ids}}}
    }
    layers = np.zeros((total, 448, 448), dtype=np.uint8)
    for i in range(total):
        # Adjacent labels merge spatially, but they are still distinct annotations.
        layers[i, 60:120, 2 + 10 * i : 13 + 10 * i] = 1
    np.save(tmp_path / "bf.npy", layers)
    with fixed_augmentation_seed(39):
        union, picked, n = ds._bf_mask(row, with_selection=True)
    with fixed_augmentation_seed(39):
        legacy = ds._bf_mask(row)
    assert n == total and len(set(picked)) == len(picked) == min(total, 11)
    if total <= 11:
        assert set(picked) == set(ids)
    np.testing.assert_array_equal(union, layers[[ids.index(j) for j in picked]].any(0))
    np.testing.assert_array_equal(union, legacy)


def region_fixture():
    roi = np.zeros((448, 448), bool)
    roi[80:192, 80:176] = True
    roi[128:176, 160:224] = True
    roi[112:128, 112:144] = False  # A hole: a bounding box would leak here.
    roi[208:240, 208:240] = True

    def ref(id_, rect):
        level = id_.split(":")[0]
        x1, y1, x2, y2 = rect
        d = dict(id=id_, level=level, polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], class_id=0)
        if level == "BF":
            d.update(stroke_type="横", phase="起笔")
        return d

    refs = [
        ref("BF:11", (72, 64, 244, 245)),
        ref("BF:19", (290, 290, 350, 360)),
        ref("JT:71", (32, 32, 270, 270)),
        ref("JT:72", (50, 50, 260, 260)),
    ]
    return roi, refs


class RegionSpy:
    def __init__(self):
        self.calls = []

    def predict(self, sample, **flags):
        self.calls.append((sample, flags))
        full = np.ones((SIZE, SIZE), bool)
        by = []
        for r in sample["refs"]:
            item = dict(gt_region_id=r["id"], level=r["level"], status="matched")
            if r["level"] == "JT":
                item["target_polygons"] = [[[0, 0], [448, 0], [448, 448], [0, 448]]]
            else:
                item["target_mask"] = full
            by.append(item)
        y, x = np.indices(full.shape)
        grid = np.stack((x + 4, y), axis=-1).astype(np.float32)
        return dict(
            by_ref=by,
            extras=[dict(target_mask=full)] if flags["include_extras"] else [],
            missing_segments=[dict(target_mask=full)] if flags["include_local_missing"] else [],
            gt_to_gen_xy=grid,
        )


@pytest.mark.parametrize("with_bf", [True, False])
def test_teacher_inputs_references_and_results_are_scoped_before_and_after_inference(with_bf):
    roi, refs = region_fixture()
    if not with_bf:
        refs = [r for r in refs if r["level"] == "JT"]
    teacher = SimpleNamespace(_ensure_pipeline=lambda device: None, pipeline=RegionSpy())
    black = -torch.tensor(MEAN)[:, None, None] / torch.tensor(STD)[:, None, None]
    p = black.expand(3, 448, 448).clone().requires_grad_()
    inside = torch.from_numpy(roi)
    s, z = recognize_masked_bf(teacher, p, p.detach(), roi, refs)
    t, q = recognize_masked_bf(
        teacher, torch.where(inside, p, 20.0), torch.where(inside, p, -30.0), roi, refs
    )
    model_roi = resize_mask(roi, (SIZE, SIZE))
    assert {v["id"] for v in s["refs"]} == ({"BF:11"} if with_bf else set())
    if with_bf:
        assert teacher.pipeline.calls[0][1] == dict(
            include_extras=True, include_local_missing=True, include_registration=True
        )
    else:
        assert teacher.pipeline.calls == []
    for k in ("gt", "gen", "regions", "anchors"):
        np.testing.assert_array_equal(s[k], t[k])
        assert not s[k][..., ~model_roi].any()
    assert all(not z[~roi].any() for z in s["native_regions"])
    for a, b in zip(
        z["by_ref"] + z["extras"] + z["missing_segments"],
        q["by_ref"] + q["extras"] + q["missing_segments"],
    ):
        for key, mask in (("target_mask", model_roi), ("target_native_mask", roi)):
            if key in a:
                np.testing.assert_array_equal(a[key], b[key])
                assert not a[key][~mask].any()
    layers, legend, marks = stroke_layers(teacher.pipeline, s, z)
    assert len(layers[0]) == int(with_bf) and len(layers[2]) == 0
    for layer in layers:
        for mask, _ in layer:
            assert not mask[~(roi if mask.shape == roi.shape else model_roi)].any()
    assert p.grad is None


def test_outside_defects_and_painted_contours_cannot_escape_the_patch_mask():
    from util.v7_preview import font_path

    roi, _ = region_fixture()
    scope256 = resize_mask(roi, (256, 256))
    yy, xx = np.indices((256, 256))
    grid = np.stack((xx + 70, yy + 3), axis=2).astype(np.float32)
    layers = [[(np.ones_like(roi), (222, 58, 42))] for _ in range(4)]
    page = stroke_section(
        Image.new("RGB", (448, 448), "black"),
        Image.new("RGB", (448, 448), "black"),
        layers,
        [],
        "test",
        font_path() or "DejaVuSans.ttf",
        support=roi,
        gt_to_gen_xy=grid,
        missing_stages=[(7, scope256)],
        missing_segments=[scope256],
    )
    scaled = np.asarray(Image.fromarray(roi).resize((224, 224), Image.Resampling.NEAREST)).astype(
        bool
    )
    for i in range(4):
        x = 18 + 260 * i
        panel = np.asarray(page)[57:281, x : x + 224]
        assert (panel[~scaled] == 255).all() and (panel[scaled] < 255).any()


def test_jt_only_train_and_val_cards_skip_the_teacher_entirely():
    from io import BytesIO
    from util.v7_stroke_card import jt_training_card, validation_card

    class NoTeacher:
        def __getattr__(self, name):
            raise AssertionError(f"unlabelled v7 preview called teacher.{name}")

    scope, _ = region_fixture()
    target = torch.zeros((1, 3, 896, 448))
    b = dict(
        target=target,
        image=target,
        valid=torch.ones_like(target),
        mode=["JT"],
        component=["右"],
        component_id=torch.tensor([71]),
        has_bf=torch.tensor([False]),
        has_jt=torch.tensor([True]),
        target_path=["動.png"],
        reference_path=["識.png"],
        sample_key=["demo"],
        stroke_reference={},
    )
    mask = torch.zeros((1, 56, 28), dtype=torch.bool)
    mask[:, 28:] = torch.from_numpy(scope.reshape(28, 16, 28, 16).any((1, 3)))
    b["mask"] = mask
    for blob in (
        jt_training_card(b, 0, target, NoTeacher(), 16, "demo "),
        validation_card(b, 0, target, NoTeacher(), 16, 0),
    ):
        image = Image.open(BytesIO(blob))
        assert image.width == 1060 and image.height > 900


def test_bf_only_regions_skip_unlabelled_rows_before_loading_networks():
    from stroke_extraction.regions import FrozenStrokeRegions
    from unittest.mock import patch

    teacher = FrozenStrokeRegions("unused", "unused", bf_only=True)
    target = torch.ones(1, 3, 896, 448)
    with (
        patch.object(
            teacher, "_ensure_pipeline", side_effect=AssertionError("unnecessary model load")
        ),
        patch.object(
            teacher, "predict_references", side_effect=AssertionError("unnecessary forward")
        ),
    ):
        d = teacher(
            target,
            target,
            {
                "has_bf": torch.tensor([False]),
                "stroke_reference": {"jt_ids": torch.tensor([[71, -1, -1, -1]])},
            },
        )
    assert not d.bf.any() and d.matched.shape == (1, 0) and d.gen_parts.shape == (1, 0, 448, 448)


def test_bf_detail_zoom_keeps_both_panels_within_the_same_irregular_mask():
    from util.v7_preview import font_path

    roi, _ = region_fixture()
    layers = [[(np.ones_like(roi), (222, 58, 42))]] * 2 + [[], []]
    page = stroke_section(
        Image.new("RGB", (448, 448), "black"),
        Image.new("RGB", (448, 448), "black"),
        layers,
        [],
        "test",
        font_path() or "DejaVuSans.ttf",
        support=roi,
        bf_only=True,
    )
    stencil = Image.fromarray(roi)
    left, top, right, bottom = stencil.getbbox()
    size = min(448, max(right - left, bottom - top) + 24)
    x = min(max(0, (left + right - size) // 2), 448 - size)
    y = min(max(0, (top + bottom - size) // 2), 448 - size)
    visible = np.asarray(
        stencil.crop((x, y, x + size, y + size)).resize((288, 288), Image.Resampling.NEAREST)
    )
    for x in (121, 651):
        tile = np.asarray(page)[57:345, x : x + 288]
        assert (tile[~visible] == 255).all() and (tile[visible] < 255).any()


def test_validation_reuses_bf_match_or_only_queries_verified_bf_donor(monkeypatch):
    from util.v7_stroke_card import validation_card
    import util.v7_stroke_card as module
    from unittest.mock import Mock

    mask = torch.zeros((1, 56, 28), dtype=torch.bool)
    mask[:, 28:] = True
    pix = torch.ones((1, 3, 896, 448))
    b = dict(
        image=pix,
        target=pix,
        valid=pix,
        mask=mask,
        target_path=["a.png"],
        reference_path=["b.png"],
        fixed_index=torch.tensor([0]),
        has_bf=torch.tensor([True]),
        has_jt=torch.tensor([True]),
        stroke_reference={"JT_annotation": ["fixture"]},
    )
    empty = dict(refs=[], wh=(448, 448))
    output = dict(by_ref=[], extras=[])
    teacher = SimpleNamespace(pipeline=None, predict_references=Mock(return_value=(empty, output)))
    donor = Mock(
        return_value=([{"level": "BF", "id": "BF:1"}, {"level": "JT", "id": "JT:2"}], "BF")
    )
    monkeypatch.setattr(module, "display_references", donor)
    validation_card(b, 0, pix, teacher, 16, 0, captured=[(empty, output)])
    teacher.predict_references.assert_not_called()
    donor.assert_not_called()
    b["has_bf"] = torch.tensor([False])
    validation_card(b, 0, pix, teacher, 16, 0)
    donor.assert_called_once()
    assert teacher.predict_references.call_count == 1
    assert teacher.predict_references.call_args.args[2] == [{"level": "BF", "id": "BF:1"}]
