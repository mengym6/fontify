import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

from tools.stroke_tb_preview import (
    MISSING_SEGMENT_COLOR, MISSING_STAGE_COLOR, Renderer, _visible_missing_segments, card_address, layout,
)


def test_native_image_addresses_are_scoped_to_the_requested_run():
    def address(step, tag, run):
        blob = base64.urlsafe_b64encode(json.dumps(["", "images", run, tag, step, 2]).encode()).decode()
        return card_address({"REQUEST_METHOD":"GET","PATH_INFO":"/data/plugin/timeseries/imageData",
                             "QUERY_STRING":"imageId="+blob}, "v2")
    assert address(39,"epoch:007/validation","v2") == (7,39)
    assert address(40,"epoch:007/validation","v2") is None
    assert address(0,"epoch:007/validation","other") is None
    assert address(0,"train/loss","v2") is None


@pytest.mark.parametrize("has_bf", [False,True])
def test_both_views_and_four_input_quadrants_select_the_right_recorded_pixels(has_bf, monkeypatch):
    default_font=ImageFont.load_default()
    # Keep this layout test independent of the optional deployment CJK font.
    monkeypatch.setattr(ImageFont,"truetype",lambda *a,**kw:default_font)
    from PIL import ImageDraw
    monkeypatch.setattr(ImageDraw.ImageDraw,"text",lambda *args,**kwargs:None)
    source=Image.new("RGB",(896,1177))
    for row in range(2):
        for col in range(4):
            for lower in (0,1):
                y=row*467+19+224*lower
                source.paste((row*70+col*10+lower,0,0),(col*224,y,(col+1)*224,y+224))
    gen=Image.new("RGB",(224,224),(225,0,0))
    out=Image.open(io.BytesIO(layout(source,("乗","列"),has_bf,gen,[[],[],[],[]],[],"test",Path("unused"),7)))
    sample=lambda x,y:out.getpixel((x,y))[0]
    assert [sample(x,y) for x,y in [(60,160),(250,160),(60,400),(250,400)]]==[0,30,1,11]
    assert [sample(x,170) for x in (460,670,880)]==([71,81,31] if has_bf else [91,101,31])
    assert [sample(x,410) for x in (460,670,880)]==[11,225,31]
    assert [sample(x,690) for x in (60,320,580,840)]==[31,225,31,225]

def test_complementary_jt_uses_native_scan_and_coco_geometry(tmp_path):
    import torch
    from tools.stroke_tb_preview import display_references
    from types import SimpleNamespace
    from pathlib import Path
    folder=Path("WriterBF")
    other=Path("WriterJT")
    for dirname in (folder,other):
        for sub in ("images","images_text_denoised"):
            dest=tmp_path/dirname/sub/"列.png"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(sub.encode())
    c=tmp_path/other/"annotations"/"instances_default.json"
    c.parent.mkdir();c.write_text("{}")
    index=({"列.png":{"id":10,"width":1280,"height":1094}},{10:[{"id":29,"category_id":1},{"id":30,"category_id":2},
                                       {"id":31,"category_id":3}]},{1:"左",2:"右",3:"text"})
    teacher=SimpleNamespace(annotations=SimpleNamespace(root=tmp_path,_index=lambda _:index),
                            _references=lambda m,i,side:m["jt_ids"][0].tolist())
    data={"target_path":[str(folder/"images_text_denoised/列.png")],
          "stroke_reference":{"geometry":["pad_square"],"BF_annotation":["source"],"JT_annotation":[""],"jt_ids":torch.tensor([[-1]])}}
    assert display_references(teacher,data)==([29,30],"JT")
    assert data["stroke_reference"]["JT_annotation"]==[""]
    (tmp_path/other/"images_text_denoised/列.png").write_bytes(b"other denoising")
    assert display_references(teacher,data)==([29,30],"JT")
    (tmp_path/other/"images/列.png").write_bytes(b"xxxxxx")
    assert display_references(teacher,data)==([-1],None)


@pytest.mark.parametrize("has_bf", [False, True])
def test_full_card_includes_reconstruction_and_regions_in_both_training_stages(tmp_path, monkeypatch, has_bf):
    logs = tmp_path / "run" / "logs"
    logs.mkdir(parents=True)
    ref = "ref.png"
    (logs.parent / "hparams.json").write_text(json.dumps({
        "f1_only_epochs": 30,
        "dual_target_cache": "cache",
        "fixed_pair_path": "fixed.json",
        "val_json_path": ["val.json"],
    }))
    (tmp_path / "val.json").write_text(json.dumps([{"target_path": ref}]))
    (tmp_path / "fixed.json").write_text(json.dumps({
        ref: {"target_path": "query.png", "has_bf": has_bf},
    }))
    default_font = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "truetype", lambda *args, **kwargs: default_font)
    from PIL import ImageDraw
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", lambda *args, **kwargs: None)
    source = Image.new("RGB", (896, 1177))
    for col, color in enumerate((20, 40, 60, 80)):
        source.paste((color, 0, 0), (col * 224, 710, (col + 1) * 224, 934))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    renderer = Renderer(tmp_path, logs, tmp_path / "unused.ttf")
    calls = []

    def render_with_regions(old, epoch, step, path):
        calls.append((epoch, step))
        return b"full-layout"

    monkeypatch.setattr(renderer, "render_with_regions", render_with_regions)
    assert renderer.render(buffer.getvalue(), 29, 0) == b"full-layout"
    assert calls == [(29, 0)]
    # Repeated requests reuse the complete card; the training stage is not hidden.
    assert renderer.render(buffer.getvalue(), 29, 0) == b"full-layout"
    assert calls == [(29, 0)]
    assert renderer.render(buffer.getvalue(), 30, 0) == b"full-layout"
    assert calls == [(29, 0), (30, 0)]


def test_missing_stages_and_fragments_are_projected_as_dashes_on_gen(monkeypatch):
    default_font = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "truetype", lambda *args, **kwargs: default_font)
    from PIL import ImageDraw
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", lambda *args, **kwargs: None)
    source = Image.new("RGB", (896, 1177), "white")
    source.paste((42, 42, 42), (772, 343, 792, 363))
    gen = Image.new("RGB", (224, 224), (225, 225, 225))
    stage = np.zeros((224, 224), dtype=bool)
    stage[20:40, 30:50] = True
    fragment = np.zeros((224, 224), dtype=bool)
    fragment[90:110, 120:150] = True
    yy, xx = np.indices(stage.shape)
    grid = np.stack((xx + 40, yy + 12), axis=-1)
    matched = np.zeros_like(fragment)
    matched[106:114, 158:179] = True
    out = Image.open(io.BytesIO(layout(
        source, ("雲", "伐"), True, gen, [[], [], [], []], [], "test", Path("unused"), 4,
        missing_stages=[(9, stage)], missing_segments=[fragment], gt_to_gen_xy=grid,
        matched_bf=matched, f1_only=True,
    )))
    assert out.size == (1060, 941)
    gt_panel = np.asarray(out)[624:848, 18:242]
    gen_panel = np.asarray(out)[624:848, 278:502]
    assert not (gt_panel == MISSING_STAGE_COLOR).all(axis=-1).any()
    assert tuple(gt_panel[104, 104]) == (42, 42, 42)
    assert tuple(gen_panel[32, 73]) == MISSING_STAGE_COLOR
    assert tuple(gen_panel[32, 77]) == (225, 225, 225)
    assert tuple(gen_panel[20, 33]) == (225, 225, 225)
    blue = (gen_panel == MISSING_SEGMENT_COLOR).all(axis=-1)
    assert blue[102:122, 160:190].any()
    assert not blue[matched].any()
    assert not (gen_panel[90:110, 120:150] == MISSING_SEGMENT_COLOR).all(axis=-1).any()


def test_projected_defect_subtracts_matched_pixels_without_dropping_residual():
    yy, xx = np.indices((20, 24))
    grid = np.stack((xx + 4, yy + 2), axis=-1)
    partial = np.zeros_like(xx, dtype=bool)
    partial[4:9, 3:12] = True
    covered = np.zeros_like(partial)
    covered[12:15, 4:7] = True
    matched = np.zeros_like(partial)
    matched[6:11, 7:11] = True
    matched[14:17, 8:11] = True
    visible = _visible_missing_segments([partial, covered], grid, matched)
    expected = np.zeros_like(partial)
    expected[6:11, 11:16] = True
    assert len(visible) == 1
    np.testing.assert_array_equal(visible[0], expected)
