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


def layout(old, names, has_bf, gen, layers, legend, provenance, font_path, epoch, run_name="fontify-stroke-v2", f1_only=False):
    def crop(col, row, bottom=True):
        y = row * 467 + 19 + (224 if bottom else 0)
        return old.crop((col * 224, y, (col + 1) * 224, y + 224))

    ref, target = names
    nrows = max(1, (len(legend) + 4) // 5)
    page = Image.new("RGB", (1060, 882 + 29 * nrows), (245, 247, 249))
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
    title(422,310,("03   Forward 1    整字全遮验证" if f1_only else "03   Forward 2    整字全遮"),20)
    for y,row in [(89,[crop(0 if has_bf else 2,1),crop(1 if has_bf else 3,1),gt]),
                  (345,[crop(1,0),gen,gt])]:
        for j,(name,im) in enumerate(zip(("遮盖输入","GEN","GT"),row)):
            tile(422+j*211,y,192,name,im)
    title(18,567,"04   StrokeExtraction    同色对应同一 GT 区域；无标注或无匹配时只显示原字",19)
    for col,(name,base,regions) in enumerate(zip(
            ("GT 笔法标注","GEN 笔法识别","GT 结体标注","GEN 结体识别"),
            (gt,gen,gt,gen),layers)):
        tile(18+col*260,600,224,name,_colored(base,regions))
    title(18,851,provenance,16)
    for i,(color,name) in enumerate(legend):
        x,y=18+(i%5)*206,882+(i//5)*29
        draw.rectangle((x,y+3,x+14,y+17),fill=color);title(x+22,y,name,15)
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

    def setup(self):
        import torch
        from data.dual_dataset import DualDataset
        from util.masking_generator import MaskingGenerator
        from stroke_extraction.regions import FrozenStrokeRegions
        from stroke_extraction import frozen_pipeline
        torch.set_num_threads(2);cv2.setNumThreads(1)
        params = json.loads((self.run_dir/"hparams.json").read_text())
        self.f1_only_epochs = params.get("f1_only_epochs", 0)
        # Historical cards follow their recorded paths, including the original 240 pairs.
        d = self.root / params.get("data_path", str(Path(params["dual_target_cache"]).parent))
        val = ([self.root / p for p in params["val_json_path"]]
               if params.get("val_json_path") else sorted((d / "val_json_clean_v2").glob("*.json")))
        fixed = self.root / params["fixed_pair_path"] if params.get("fixed_pair_path") else d / "val_pairs_fixed_clean.json"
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
        import torch
        from torch.utils.data import default_collate
        from data.dual_dataset import MEAN,STD
        from util.calli_labels import BF_CLASSES,JT_CLASSES
        from util.stroke_rgb_validation import rgb01
        from stroke_extraction.regions import _ink
        from stroke_extraction.pair import SIZE, STROKE_IDS,polygon_mask
        from tools.dual_view_protocol import load_dual_model
        with self.lock, torch.inference_mode():
            if self.data is None:self.setup()
            f1_only = epoch < self.f1_only_epochs
            path=self.checkpoint(epoch)
            key=(hashlib.sha256(raw).digest(),epoch,step,path)
            if key in self.cache:return self.cache[key]
            old=Image.open(io.BytesIO(raw)).convert("RGB")
            if old.size!=(896,1177):return raw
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
                    if f1_only:
                        raw_gen = self.model.predict_full(b['image'], b['target'], f1_only=True)[:, :, -448:]
                    else:
                        raw_gen = self.model.predict_full(b['image'], b['target'])[:, :, -448:]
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
            kwargs={"include_local_missing": display_bf} if getattr(self.pipe,"joint_missing",False) else {}
            result=self.pipe.predict(sample,include_extras=display_bf,**kwargs)
            matched={v['gt_region_id']:v for v in result['by_ref']}
            layers=[[],[],[],[]];legend=[]
            for i,v in enumerate(refs):
                j=0 if v['level']=='BF' else 2
                color=(COLORS[i] if i<len(COLORS) else tuple(round(255*c) for c in colorsys.hsv_to_rgb((i*.618034)%1,.65,.75)))
                name=(BF_CLASSES if j==0 else JT_CLASSES)[v['class_id']]
                legend.append((color,f"{i+1} {name}"))
                layers[j].append((polygon_mask([v['polygon']],(448,448),(448,448)),color))
                m=matched[v['id']]
                if m['status']=='matched':
                    region=m['target_mask'] if j==0 else polygon_mask(m['target_polygons'],(448,448),(448,448))
                    layers[j+1].append((region,color))
            if result['extras']:
                color=(222,58,42);legend.append((color,'额外墨迹'))
                layers[1].extend((m['target_mask'],color) for m in result['extras'])
            if added is not None:
                legend.append(((67,75,86), f"同图补充 {added}（仅展示）"))
            names=[Path(b[k][0]).stem for k in ('reference_path','target_path')]
            img=layout(old,names,bf,gen,layers,legend,source,self.font,epoch,self.run_dir.name,f1_only)
            self.cache[key]=img
            if len(self.cache)>96:self.cache.popitem(last=False)
            return img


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
