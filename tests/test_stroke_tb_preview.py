import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

from tools.stroke_tb_preview import card_address, layout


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
