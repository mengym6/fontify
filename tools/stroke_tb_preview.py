"""Read-only TensorBoard rendering of fixed RGB validation cards (layout v2)."""

import base64
import colorsys
import hashlib
import io
import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from urllib.parse import parse_qs

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = [(28, 145, 119), (44, 111, 205), (158, 86, 192), (206, 116, 30),
          (180, 58, 104), (21, 144, 171), (139, 128, 29), (81, 104, 181)]
MISSING_STAGE_COLOR = (177, 80, 13)
MISSING_SEGMENT_COLOR = (10, 106, 194)


def card_address(env, run):
    if env.get("REQUEST_METHOD") != "GET" or not env.get("PATH_INFO", "").endswith("/timeseries/imageData"):
        return None
    try:
        blob = parse_qs(env.get("QUERY_STRING", ""))["imageId"][0]
        _, plugin, name, tag, step, _ = json.loads(base64.urlsafe_b64decode(blob + "=" * (-len(blob) % 4)))
        match = re.fullmatch(r"epoch:(\d+)/validation", tag)
        if plugin == "images" and name == run and match and type(step) is int and 0 <= step < 40:
            return int(match[1]), step
    except (KeyError, ValueError, TypeError, UnicodeError):
        pass
    return None


def _colored(base, regions):
    result = np.array(base, copy=True)
    outlines = []
    for mask, color in regions:
        m = cv2.resize(mask.astype(np.uint8), (base.width, base.height),
                       interpolation=cv2.INTER_NEAREST)
        hit = m.astype(bool)
        result[hit] = np.rint(.69 * result[hit] + .31 * np.asarray(color)).astype(np.uint8)
        outlines.append((cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], color))
    for contours, color in outlines:
        cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return Image.fromarray(result)


def f1_layout(old, names, has_bf, font_path, epoch, run_name):
    """Display the F1 masking example directly from the saved event."""
    def crop(col, row=0, lower=True):
        y = row * 467 + 19 + (224 if lower else 0)
        return old.crop((col * 224, y, (col + 1) * 224, y + 224))

    reference, target = names
    mask_col = 0 if has_bf else 2
    mask_label = "笔法语义遮盖" if has_bf else "随机遮盖"
    page = Image.new("RGB", (1060, 286), (245, 247, 249))
    draw = ImageDraw.Draw(page)
    title_font = ImageFont.truetype(str(font_path), 23)
    label_font = ImageFont.truetype(str(font_path), 17)
    color = (35, 48, 61)
    draw.text((18, 9), f"{run_name}  /  第 {epoch + 1} 轮 F1  ·  参考「{reference}」  目标「{target}」",
              font=title_font, fill=color)
    panels = (
        ("参考风格字", crop(3, lower=False)),
        ("目标电脑字", crop(0)),
        (mask_label, crop(mask_col, row=1)),
        ("F1 生成", crop(mask_col + 1, row=1)),
        ("目标 GT", crop(3)),
    )
    for index, (label, image) in enumerate(panels):
        x = 18 + index * 207
        draw.text((x, 45), label, font=label_font, fill=color)
        page.paste(image.resize((192, 192), Image.Resampling.LANCZOS), (x, 74))
    output = io.BytesIO()
    page.save(output, format="PNG")
    return output.getvalue()


def _dash_path(draw, points, color):
    dash = 5.0
    remaining = dash
    visible = True
    for start, end in zip(points, np.roll(points, -1, axis=0)):
        delta = end - start
        length = np.linalg.norm(delta)
        if not np.isfinite(length) or length < 1e-6:
            continue
        offset = 0.0
        while offset < length - 1e-6:
            part = min(remaining, length - offset)
            if visible:
                a = start + delta * (offset / length)
                b = start + delta * ((offset + part) / length)
                draw.line((tuple(a), tuple(b)), fill=color, width=2)
            offset += part
            remaining -= part
            if remaining < 1e-6:
                visible = not visible
                remaining = dash


def _visible_missing_segments(segments, grid_xy, matched_bf):
    """Project each GT mask and keep its residual outside matched BF ink."""
    visible = []
    for mask in segments:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        polygons = []
        for contour in contours:
            x, y = contour[:, 0].T
            points = grid_xy[y, x]
            if np.isfinite(points).all():
                polygons.append(np.rint(points * 16).astype(np.int32))
        projected = np.zeros(grid_xy.shape[:2], dtype=np.uint8)
        if polygons:
            cv2.fillPoly(projected, polygons, 1, shift=4)
        residual = projected.astype(bool)
        if matched_bf is not None:
            residual &= ~matched_bf
        if residual.any():
            visible.append(residual)
    return visible


def _missing_on_gen(base, grid_xy, stages, segments, matched_bf, font_path):
    """Overlay expected GT regions on the GEN frame using the forward field."""
    image = base.copy()
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), 14)
    scale = np.asarray(image.size) / np.asarray(grid_xy.shape[:2][::-1])

    def project(x, y):
        return (grid_xy[y, x] + 0.5) * scale - 0.5

    if segments:
        stencil = Image.new("L", image.size)
        stroke = ImageDraw.Draw(stencil)
        for mask in segments:
            raster = cv2.resize(mask.astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(raster, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if len(contour) == 1:
                    stroke.point(tuple(contour[0, 0]), fill=255)
                else:
                    _dash_path(stroke, contour[:, 0].astype(float), 255)
        if matched_bf is not None:
            # A two-pixel outline can extend beyond its mask by a pixel.
            occupied = cv2.resize(matched_bf.astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST)
            ink = np.array(stencil)
            ink[occupied != 0] = 0
            stencil = Image.fromarray(ink)
        image.paste(MISSING_SEGMENT_COLOR, mask=stencil)
    for number, expected_mask in stages:
        y, x = np.nonzero(expected_mask)
        xy = project(x, y)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            continue
        left, top = np.maximum(np.floor(xy.min(axis=0)), 0)
        right, bottom = np.minimum(np.ceil(xy.max(axis=0)), np.asarray(image.size) - 1)
        if right <= left or bottom <= top:
            continue
        box = np.array(((left, top), (right, top), (right, bottom), (left, bottom)))
        _dash_path(draw, box, MISSING_STAGE_COLOR)
        draw.text((left + 2, top + 1), str(number), font=font,
                  fill=MISSING_STAGE_COLOR, stroke_width=2, stroke_fill="white")
    return image


def stroke_layers(pipe, sample, result, added=None, *, bf_only=False):
    from util.calli_labels import BF_CLASSES, JT_CLASSES
    from stroke_extraction.pair import SIZE, polygon_mask
    refs = sample["refs"]
    matched={v['gt_region_id']:v for v in result['by_ref']}
    layers=[[],[],[],[]];legend=[]
    missing_stages = []
    matched_bf = np.zeros((SIZE, SIZE), dtype=bool)
    for i,v in enumerate(refs):
        if bf_only and v["level"] != "BF":
            continue
        j=0 if v['level']=='BF' else 2
        color=(COLORS[i] if i<len(COLORS) else tuple(round(255*c) for c in colorsys.hsv_to_rgb((i*.618034)%1,.65,.75)))
        name=(BF_CLASSES if j==0 else JT_CLASSES)[v['class_id']]
        legend.append((color,f"{i+1} {name}"))
        native = (sample["native_regions"][i] if "native_regions" in sample else
                  polygon_mask([v['polygon']],(448,448),(448,448)))
        layers[j].append((native,color))
        m=matched[v['id']]
        if m['status']=='matched':
            region = m['target_mask'] if j==0 else polygon_mask(m['target_polygons'],(448,448),(448,448))
            layers[j+1].append((region,color))
            if j == 0:
                matched_bf |= region.astype(bool)
        elif j == 0 and m['status'] == 'missing' and m.get('expected_polygon') is not None:
            expected = (sample["regions"][i] if "native_regions" in sample else
                        polygon_mask([m['expected_polygon']], (448, 448)))
            missing_stages.append((i + 1, expected))
    missing_segments = [item['target_mask'] for item in result.get('missing_segments', ())]
    gt_to_gen_xy = result.get("gt_to_gen_xy")
    if (missing_stages or missing_segments) and gt_to_gen_xy is None:
        # The legacy pipeline does not return its field with the predictions.
        field, _ = pipe.registration_grid(sample)
        gt_to_gen_xy = ((field[0] + 1) * ((SIZE - 1) / 2)).cpu().numpy()
    if result['extras']:
        color=(222,58,42);legend.append((color,'额外墨迹'))
        layers[1].extend((m['target_mask'],color) for m in result['extras'])
    if added is not None:
        legend.append(((67,75,86), f"同图补充 {added}（仅展示）"))
    return layers, legend, dict(missing_stages=missing_stages, missing_segments=missing_segments,
                                gt_to_gen_xy=gt_to_gen_xy, matched_bf=matched_bf)

def stroke_section(gt, gen, layers, legend, provenance, font_path, *,
                   missing_stages=(), missing_segments=(), gt_to_gen_xy=None, matched_bf=None,
                   support=None, bf_only=False, has_bf=True):
    """The v6.3 four panels and legend, shared by both versions."""
    nrows = max(1, (len(legend) + 4) // 5)
    visible_segments = (_visible_missing_segments(missing_segments, gt_to_gen_xy, matched_bf)
                        if gt_to_gen_xy is not None else [])
    if support is not None and gt_to_gen_xy is not None:
        # Local defects are projected GT -> GEN. Drop projections outside the
        # actual removed patches before counting or drawing them.
        h, w = gt_to_gen_xy.shape[:2]
        roi = cv2.resize(support.astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST).astype(bool)
        visible_segments = [m & roi for m in visible_segments if (m & roi).any()]
        finite = np.isfinite(gt_to_gen_xy).all(axis=2)
        xy = np.rint(np.where(finite[..., None], gt_to_gen_xy, 0)).astype(np.int64)
        x,y = xy[...,0],xy[...,1]
        allowed = (finite & (x>=0) & (x<w) & (y>=0) & (y<h) &
                   roi[np.clip(y,0,h-1),np.clip(x,0,w-1)])
        missing_stages = [(k,m & allowed) for k,m in missing_stages if (m & allowed).any()]
    has_missing = gt_to_gen_xy is not None and bool(missing_stages or visible_segments)
    missing_height = 30 if has_missing else 0
    side = 288 if bf_only else 224
    offset = side - 224
    page = Image.new("RGB", (1060, 315 + offset + missing_height + 29 * (nrows if legend or not bf_only else 0)), (245, 247, 249))
    draw = ImageDraw.Draw(page)
    def title(x, y, text, size=19, color=(35, 48, 61)):
        draw.text((x, y), text, font=ImageFont.truetype(str(font_path), size), fill=color)
    def tile(x, y, side, caption, image):
        title(x, y, caption, 16)
        stencil = None
        if support is not None:
            stencil = Image.fromarray(support.astype(np.uint8)*255).resize(image.size,Image.Resampling.NEAREST)
            image = Image.composite(image, Image.new("RGB", image.size, "white"), stencil)
            if bf_only:
                # Magnify only the finished display, with one identical crop for GT/GEN.
                # Inference and GT -> GEN registration have already used native coordinates.
                left,top,right,bottom = stencil.getbbox()
                box_side = min(image.width, max(right-left,bottom-top)+24)
                origin_x = min(max(0,(left+right-box_side)//2), image.width-box_side)
                origin_y = min(max(0,(top+bottom-box_side)//2), image.height-box_side)
                box = (origin_x,origin_y,origin_x+box_side,origin_y+box_side)
                image,stencil = image.crop(box),stencil.crop(box)
        resized = image.resize((side, side), Image.Resampling.LANCZOS)
        if stencil is not None:
            # Clip interpolated pixels, antialiasing, outlines and dashes at the display resolution.
            resized = Image.composite(resized,Image.new("RGB",(side,side),"white"),
                                      stencil.resize((side,side),Image.Resampling.NEAREST))
        page.paste(resized, (x, y+24))

    if bf_only:
        title(18,0,("遮盖内笔法对照 · 同范围放大" if support is not None else "整字笔法对照")
              + ("    同色对应同一 GT 标注" if has_bf else "    无 BF 标注，未运行笔法识别"),19)
        names = ("GT 笔法标注","GEN 笔法识别") if has_bf else ("GT 墨迹","GEN 墨迹")
        panels = zip((121,651),names,(gt,gen),layers[:2])
    else:
        title(18,0,"04   StrokeExtraction    同色对应同一 GT 区域；无标注或无匹配时只显示原字",19)
        panels = zip((18,278,538,798),("GT 笔法标注","GEN 笔法识别","GT 结体标注","GEN 结体识别"),
                     (gt,gen,gt,gen),layers)
    for col,(x,name,base,regions) in enumerate(panels):
        panel = _colored(base, regions)
        if col == 1 and has_missing:
            panel = _missing_on_gen(panel, gt_to_gen_xy, missing_stages, visible_segments, matched_bf, font_path)
        tile(x,33,side,name,panel)
    if has_missing:
        if missing_stages:
            label = "遮盖内未匹配阶段" if support is not None else "整阶段缺失"
            title(18,284+offset,f"橙色虚线框 · {label} {len(missing_stages)}",16,MISSING_STAGE_COLOR)
        if visible_segments:
            title(334 if missing_stages else 18,284+offset,
                  f"蓝色虚线 · 局部缺损 {len(visible_segments)}",16,MISSING_SEGMENT_COLOR)
        title(703,284+offset,"少笔位置由 GT 配准到 GEN",16)
    title(18,284 + offset + missing_height,provenance,16)
    for i,(color,name) in enumerate(legend):
        x,y=18+(i%5)*206,315+offset+missing_height+(i//5)*29
        draw.rectangle((x,y+3,x+14,y+17),fill=color);title(x+22,y,name,15)
    return page


def layout(old, names, has_bf, gen, layers, legend, provenance, font_path, epoch,
           run_name="fontify-stroke-v2", *, missing_stages=(), missing_segments=(),
           gt_to_gen_xy=None, matched_bf=None, f1_only=False):
    def crop(col, row, bottom=True):
        y = row * 467 + 19 + (224 if bottom else 0)
        return old.crop((col * 224, y, (col + 1) * 224, y + 224))

    ref, target = names
    gt = crop(3, 0)
    strip = stroke_section(gt, gen, layers, legend, provenance, font_path,
                           missing_stages=missing_stages, missing_segments=missing_segments,
                           gt_to_gen_xy=gt_to_gen_xy, matched_bf=matched_bf)
    page = Image.new("RGB", (1060, 567 + strip.height), (245, 247, 249))
    draw = ImageDraw.Draw(page)
    def title(x, y, text, size=19, color=(35, 48, 61)):
        draw.text((x, y), text, font=ImageFont.truetype(str(font_path), size), fill=color)
    def tile(x, y, side, caption, image):
        title(x, y, caption, 16)
        page.paste(image.resize((side, side), Image.Resampling.LANCZOS), (x, y + 24))

    title(18, 8, f"{run_name}   /   epoch {epoch:03d}     参考字「{ref}」    目标字「{target}」", 26)
    title(18, 54, "01   输入四宫格", 20)
    for x, y, caption, src in [(18,89,"参考电脑字",crop(0,0,False)),(215,89,"参考风格字",crop(3,0,False)),
                               (18,315,"目标电脑字",crop(0,0)),(215,315,"目标风格字 · 全遮",crop(1,0))]:
        tile(x,y,182,caption,src)
    gt = crop(3,0)
    title(422,54,"02   Forward 1    " + ("笔法语义遮盖" if has_bf else "随机遮盖"),20)
    full_title = "Forward 1    整字全遮验证" if f1_only else "Forward 2    整字全遮"
    title(422,310,"03   " + full_title,20)
    for y,row in [(89,[crop(0 if has_bf else 2,1),crop(1 if has_bf else 3,1),gt]),
                  (345,[crop(1,0),gen,gt])]:
        for j,(name,im) in enumerate(zip(("遮盖输入","GEN","GT"),row)):
            tile(422+j*211,y,192,name,im)
    page.paste(strip, (0, 567))
    buf=io.BytesIO();page.save(buf,format="PNG");return buf.getvalue()


def display_references(teacher, batch):
    """Join complementary COCO labels only for the identical archived glyph."""
    import torch
    from util.calli_labels import normalize_category

    meta = dict(batch["stroke_reference"])
    target = Path(batch["target_path"][0])
    folder = target.parent.parent
    level = folder.name[-2:]
    if level not in ("BF", "JT"):
        return teacher._references(meta, 0, 448), None
    other = "JT" if level == "BF" else "BF"
    sibling = folder.with_name(folder.name[:-2] + other)
    root = teacher.annotations.root
    coco = sibling / "annotations/instances_default.json"
    if meta[other + "_annotation"][0] or not (root / coco).is_file():
        return teacher._references(meta, 0, 448), None
    images, by_image, cats = teacher.annotations._index(str(coco))
    # COCO polygons live on the native scan. Both label sets use the same
    # pad_square transform; task-specific denoising can change RGB values.
    if meta["geometry"][0] != "pad_square":
        return teacher._references(meta, 0, 448), None
    native, _, _ = teacher.annotations._index(meta[level + "_annotation"][0])
    own = native[target.name]
    def identical(name):
        candidate = images[name]
        if (candidate["width"], candidate["height"]) != (own["width"], own["height"]):
            return False
        a, b = root / folder / "images" / target.name, root / sibling / "images" / name
        return (a.is_file() and b.is_file() and a.stat().st_size == b.stat().st_size
                and a.read_bytes() == b.read_bytes())
    if target.name in images and identical(target.name):
        name = target.name
    else:
        names = [n for n in images if n != target.name and identical(n)]
        name = names[0] if len(names) == 1 else None
    if name is None:
        return teacher._references(meta, 0, 448), None
    rows = [a for a in by_image.get(images[name]["id"], [])
            if normalize_category(cats[a["category_id"]]) != "text"]
    if not rows:
        return teacher._references(meta, 0, 448), None
    meta[other + "_annotation"] = [str(coco)]
    meta[other + "_image"] = [str(sibling / target.parent.name / name)]
    if other == "JT":
        meta["jt_ids"] = torch.tensor([[a["id"] for a in rows]])
    return teacher._references(meta, 0, 448), other


class Renderer:
    def __init__(self, root, run_dir, font):
        self.root,self.run_dir,self.font=Path(root),Path(run_dir).parent,Path(font)
        self.cache=OrderedDict()
        self.lock=threading.Lock()
        self.data=self.model=self.model_key=None
        self.params = self.f1_samples = None

    def validation_inputs(self):
        params = self.params
        # Historical cards follow their recorded paths, including the original 240 pairs.
        data = self.root / params.get("data_path", str(Path(params["dual_target_cache"]).parent))
        val = ([self.root / p for p in params["val_json_path"]]
               if params.get("val_json_path") else sorted((data / "val_json_clean_v2").glob("*.json")))
        fixed = self.root / params["fixed_pair_path"] if params.get("fixed_pair_path") else data / "val_pairs_fixed_clean.json"
        return data, val, fixed

    def f1_sample(self, step):
        if self.f1_samples is None:
            from tools.build_dual_manifest import normalize_record

            _, manifests, fixed_path = self.validation_inputs()
            fixed = json.loads(fixed_path.read_text())
            samples = []
            for manifest in manifests:
                for record in json.loads(manifest.read_text()):
                    reference = record["target_path"]
                    if reference in fixed:
                        target = fixed[reference]
                        if "has_bf" not in target:
                            target = normalize_record(target)
                        names = (Path(reference).stem, Path(target["target_path"]).stem)
                        samples.append((names, target["has_bf"]))
            self.f1_samples = samples
        return self.f1_samples[2 * step]

    def setup(self):
        import torch
        from data.dual_dataset import DualDataset
        from util.masking_generator import MaskingGenerator
        from stroke_extraction.regions import FrozenStrokeRegions
        from stroke_extraction import frozen_pipeline
        torch.set_num_threads(2);cv2.setNumThreads(1)
        params = self.params
        d, val, fixed = self.validation_inputs()
        self.teacher=FrozenStrokeRegions(self.root/params["stroke_region_weights"],d)
        self.pipe=frozen_pipeline(self.teacher.weights,torch.device("cpu"))
        cache = Path(params["dual_target_cache"])
        if not cache.is_absolute():
            cache = self.root / cache
        self.data=DualDataset(d,val,cache,
                              MaskingGenerator((56,28),784,max_num_patches=392),is_train=False,
                              fixed_pair_path=fixed,stroke_references=True)

    def checkpoint(self, epoch):
        for n in (f"checkpoint-{epoch}.pth",f"checkpoint-probe-{epoch}.pth"):
            p=self.run_dir/n
            if p.is_file():return p
        p=self.run_dir/"checkpoint-best.pth"
        if p.is_file():
            rows=[json.loads(s) for s in (self.run_dir/"log.txt").read_text().splitlines() if s.endswith("}")]
            if rows and min(rows,key=lambda r:r["test_S"])["epoch"]==epoch:return p
        return None

    def render(self, raw, epoch, step):
        with self.lock:
            if self.params is None:
                self.params = json.loads((self.run_dir / "hparams.json").read_text())
            # Keep both reconstruction views and StrokeExtraction for every epoch.
            # The full card labels the first 30 epochs as F1-path full-mask validation.
            path = self.checkpoint(epoch)
            key = (hashlib.sha256(raw).digest(), epoch, step, path)
            if key in self.cache:
                return self.cache[key]
            old = Image.open(io.BytesIO(raw)).convert("RGB")
            if old.size != (896, 1177):
                return raw
            img = self.render_with_regions(old, epoch, step, path)
            self.cache[key] = img
            if len(self.cache) > 96:
                self.cache.popitem(last=False)
            return img

    def render_with_regions(self, old, epoch, step, path):
        import torch
        from torch.utils.data import default_collate
        from data.dual_dataset import MEAN,STD
        from util.calli_labels import BF_CLASSES,JT_CLASSES
        from util.stroke_rgb_validation import rgb01
        from stroke_extraction.regions import _ink
        from stroke_extraction.pair import SIZE, STROKE_IDS,polygon_mask
        from tools.dual_view_protocol import load_dual_model
        with torch.inference_mode():
            if self.data is None:self.setup()
            f1_only = epoch < self.params.get("f1_only_epochs", 0)
            b=default_collate([self.data[2*step]])
            def panel(t):return Image.fromarray(np.rint(rgb01(t)[0].permute(1,2,0).numpy()*255).astype(np.uint8))
            # Check the source and GT against the actual event before binding labels.
            for col,k in [(0,'image'),(3,'target')]:
                expected=panel(b[k]).resize((224,448),Image.Resampling.LANCZOS)
                actual=old.crop((224*col,19,224*(col+1),467))
                if not np.array_equal(expected,actual):raise ValueError("Fixed sample and recorded image disagree")
            gen=old.crop((448,243,672,467))
            raw_gen=None
            if path is not None:
                mark=(str(path),path.stat().st_mtime_ns)
                if mark!=self.model_key:
                    m,saved=load_dual_model(str(path),"cpu")
                    ep=saved.get("epoch");del saved
                    if ep==epoch:self.model,self.model_key=m.eval(),mark
                if self.model_key==mark:
                    raw_gen = self.model.predict_full(b['image'], b['target'], f1_only=f1_only)[:, :, -448:]
                    replay=panel(raw_gen).resize((224,224),Image.Resampling.LANCZOS)
                    if np.abs(np.asarray(replay,dtype=float)-np.asarray(gen,dtype=float)).mean()>1:
                        raw_gen=None
                    else:gen=replay
            if raw_gen is None:
                rgb=np.asarray(gen.resize((448,448),Image.Resampling.BICUBIC)).copy()
                tensor=torch.from_numpy(rgb).permute(2,0,1).float()/255
                raw_gen=((tensor-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None])[None]
                source="GEN 标注来源：对本轮保存的 224 像素预览重新识别；区域边界可能与训练时有差异。"
            else:source="GEN 标注来源：同轮 checkpoint 的 448 像素 RGB 输出，CPU 回放；已与原预览核对。"
            gt=cv2.resize(_ink(b['target'][0,:,448:]),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
            g=cv2.resize(_ink(raw_gen[0]),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
            refs,added=display_references(self.teacher,b)
            regions=np.array([polygon_mask([v['polygon']],(448,448)) for v in refs],np.uint8).reshape(-1,SIZE,SIZE)
            anchors=regions & (gt>.5)
            ids=np.array([i for i,v in enumerate(refs) if v['level']=='BF' and anchors[i].any()],np.int64)
            sample=dict(gt=gt,gen=g,refs=refs,wh=(448,448),regions=regions,anchors=anchors,
                        bf_indices=ids,bf_types=np.array([STROKE_IDS[refs[i]['stroke_type']] for i in ids],np.int64))
            bf=bool(b['has_bf'][0]); display_bf=any(v['level']=='BF' for v in refs)
            kwargs = ({"include_local_missing": display_bf, "include_registration": display_bf}
                      if getattr(self.pipe, "joint_missing", False) else {})
            result=self.pipe.predict(sample,include_extras=display_bf,**kwargs)
            layers, legend, missing = stroke_layers(self.pipe, sample, result, added)
            names=[Path(b[k][0]).stem for k in ('reference_path','target_path')]
            return layout(old,names,bf,gen,layers,legend,source,self.font,epoch,self.run_dir.name,
                          **missing, f1_only=f1_only)


def server_for(root, directory, font, run, comparisons=None):
    from tensorboard import program
    renderers = {name: Renderer(r, d, font)
                 for name, (r, d) in {run: (root, directory), **(comparisons or {})}.items()}
    # TensorBoard uses threads. Bound CPU replay to one request at a time.
    lock = threading.Lock()
    for renderer in renderers.values():
        renderer.lock = lock
    class Server(program.WerkzeugServer):
        def __init__(self,app,flags):
            def wrapped(env,start):
                for name, renderer in renderers.items():
                    where = card_address(env, name)
                    if where is not None:
                        break
                else:
                    return app(env,start)
                captured=[]
                def capture(status,headers,exc_info=None):
                    captured.extend((status,headers))
                resp=app(env,capture)
                try:body=b"".join(resp)
                finally:
                    if hasattr(resp,"close"):resp.close()
                status,headers=captured
                if status.startswith("200") and body.startswith(b"\x89PNG"):
                    body=renderer.render(body,*where)
                    headers=[(k,v) for k,v in headers if k.lower() not in ("content-length","etag","cache-control")]
                    headers.extend([("Content-Length",str(len(body))),("Cache-Control","no-cache")])
                start(status,headers);return [body]
            super().__init__(wrapped,flags)
    return Server
