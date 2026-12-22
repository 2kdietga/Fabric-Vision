"""Run from FabricVision root: python scripts/convert_ctvg_v2.py"""
import csv, hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageDraw
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(items, **kwargs):
        return items

def digest(b):
    return hashlib.sha256(b).hexdigest()

def convert(img, label):
    m=json.loads(label.read_text(encoding="utf-8-sig"))["image"]
    parts=m["polygons"]
    if (m["width"],m["height"])!=img.size or not parts or len(parts)!=m["n_polygons"]:
        raise ValueError("size or polygon count mismatch")
    rows=[]
    masks=[]
    w,h=img.size
    for p in parts:
        xy=[(float(x),float(y)) for x,y in p["segmentation"]]
        if len(set(xy))<3 or not all(0<=x<=w and 0<=y<=h for x,y in xy):
            raise ValueError("bad vertices")
        if not sum(x*b-y*a for (x,y),(a,b) in zip(xy,xy[1:]+xy[:1])):
            raise ValueError("zero area")
        mask=Image.new("1",img.size)
        ImageDraw.Draw(mask).polygon(xy,fill=1)
        masks.append(digest(mask.tobytes()))
        rows.append("0 "+" ".join(f"{x/w:.8f} {y/h:.8f}" for x,y in xy))
    if len(set(masks))!=len(masks):
        raise ValueError("repeated instance")
    return sorted(masks),rows,str(m.get("filepath","")).replace(chr(92),"/")

def main():
    src=Path("data/raw/ctvg_v2/CTVG/448/all_448")
    out=Path(sys.argv[1] if len(sys.argv)>1 else "data/processed/ctvg_v2")
    if out.resolve().is_relative_to(Path("data/raw").resolve()):
        sys.exit("Output cannot be inside raw data")
    files=sorted(p for p in src.rglob("*") if p.suffix.lower() in {".jpeg",".jpg",".png"})
    if not files: sys.exit(f"No images in {src}")
    if out.exists(): sys.exit("Output exists. Choose a new output path.")
    groups=defaultdict(list)
    records=[]
    for p in tqdm(files,desc="Audit"):
        rel=p.relative_to(src)
        r=dict(source=rel.as_posix(),pixel_hash="",status="",split="",name="",objects=0,metadata_mismatch=False,error="")
        records.append(r)
        try:
            with Image.open(p) as im: rgb=im.convert("RGB")
            key=digest(str(rgb.size).encode()+rgb.tobytes())
            r["pixel_hash"]=key
            groups[key].append(r)
            if len(rel.parts)<5: raise ValueError("unknown path layout")
            masks,rows,declared=convert(rgb,p.with_suffix(".json"))
            r.update(masks=masks,rows=rows,objects=len(rows),metadata_mismatch=declared!=r["source"])
        except (OSError,KeyError,TypeError,ValueError,OverflowError) as exc:
            r.update(status="invalid",error=str(exc))
    for kind in ("images","labels"):
        for s in ("train","val","test"):
            (out/kind/s).mkdir(parents=True)
    (out/"preview").mkdir()
    preview=Counter()
    for group in tqdm(groups.values(),desc="Export"):
        if any(r["error"] for r in group) or any(r["masks"]!=group[0]["masks"] for r in group):
            for r in group:
                if not r["error"]: r["status"]="conflict"
            continue
        group.sort(key=lambda r:r["metadata_mismatch"])
        r=group[0]
        for other in group[1:]: other["status"]="duplicate"
        rel=Path(r["source"])
        category=rel.parts[2].lower()
        split={"skirt":"val","shorts":"test"}.get(category,"train")
        name=r["pixel_hash"]
        r.update(status="kept",split=split,name=name)
        p=src/rel
        (out/"images"/split/(name+p.suffix)).write_bytes(p.read_bytes())
        txt=out/"labels"/split/(name+".txt")
        txt.write_text("\n".join(r["rows"])+"\n",encoding="ascii")
        k=(split,rel.parts[0],category)
        if preview[k]<2:
            with Image.open(p) as im: im=im.convert("RGB")
            draw=ImageDraw.Draw(im)
            for row in txt.read_text().splitlines():
                v=list(map(float,row.split()[1:]))
                draw.polygon([(x*im.width,y*im.height) for x,y in zip(v[::2],v[1::2])],outline="lime",width=2)
            im.save(out/"preview"/("_".join(k)+"_"+name[:12]+".png"))
            preview[k]+=1
    fields="source pixel_hash status split name objects metadata_mismatch error".split()
    for filename,subset in [("manifest.csv",records),("conflicts.csv",[r for r in records if r["status"] in ("conflict","invalid")])]:
        with (out/filename).open("w",encoding="utf-8-sig",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            wr.writeheader()
            wr.writerows(subset)
    report=dict(images=len(records),status=Counter(r["status"] for r in records),
                splits=Counter(r["split"] for r in records if r["split"]),
                metadata_mismatches=sum(r["metadata_mismatch"] for r in records),
                objects_kept=sum(r["objects"] for r in records if r["split"]))
    msg=json.dumps(report,indent=2)
    print(msg)
    (out/"dataset_report.json").write_text(msg,encoding="utf8")
    if len(report["splits"])!=3: sys.exit("Empty split. Review manifest before training.")
    (out/"data.yaml").write_text("path: "+json.dumps(out.resolve().as_posix())+"\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cloth\n",encoding="utf8")
    print("Done:",out.resolve())
if __name__=="__main__":
    main()
