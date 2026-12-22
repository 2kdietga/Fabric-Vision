"""FabricVision training entry point. Run --check before training."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def validate(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    base = Path(data["path"]).resolve()
    if base != path.parent or data["names"] != {0: "cloth"}:
        raise ValueError("Check dataset path and names in data.yaml")
    report = json.loads((base/"dataset_report.json").read_text())
    fingerprint = hashlib.sha256(path.read_bytes())
    seen = set()
    total = 0
    for split in ("train","val","test"):
        images = base/data[split]
        labels = base/"labels"/split
        files = sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
        ids = {p.stem for p in files}
        if not files or len(files)!=report["splits"][split] or len(ids)!=len(files) or ids!={p.stem for p in labels.glob("*.txt")} or ids & seen:
            raise ValueError(f"{split}: check counts, pairs and duplicate IDs")
        seen.update(ids)
        count = 0
        for img in files:
            label = labels/(img.stem+".txt")
            raw = label.read_bytes()
            rows = raw.decode("ascii").splitlines()
            if not rows:
                raise ValueError(f"Empty label: {label}")
            for line in rows:
                parts = line.split()
                if len(parts)<7 or len(parts)%2!=1 or parts[0]!="0" or not all(0<=float(x)<=1 for x in parts[1:]):
                    raise ValueError(f"Invalid polygon: {label}")
            count += len(rows)
            fingerprint.update(img.relative_to(base).as_posix().encode())
            fingerprint.update(hashlib.sha256(img.read_bytes()).digest())
            fingerprint.update(hashlib.sha256(raw).digest())
        total += count
        print(f"{split}: {len(files)} images, {count} objects")
    if total!=report["objects_kept"]:
        raise ValueError("Object count differs from dataset_report.json")
    print("Dataset check OK:",len(seen),"images,",total,"objects")
    return fingerprint.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile",choices=["smoke","baseline"],default="smoke")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT/"configs/train.yaml").read_text(encoding="utf-8-sig"))
    options = {**cfg["common"], **cfg["profiles"][args.profile]}
    data = (ROOT/cfg["data"]).resolve()
    sha = validate(data)
    options.update(data=str(data),project=str(ROOT/"experiments"),exist_ok=False)
    print("Dataset SHA256:",sha)
    print(options)
    if args.check:
        return
    import torch
    import ultralytics
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    target = ROOT/"experiments"/options["name"]
    if target.exists():
        sys.exit("Run already exists. Change name in configs/train.yaml")
    model = ultralytics.YOLO(cfg["model"])
    if model.task!="segment":
        raise ValueError("Expected segmentation weights")
    model.train(**options)
    folder = Path(model.trainer.save_dir)
    record = dict(profile=args.profile,config=cfg, dataset_sha256=sha,
                  python=platform.python_version(),torch=torch.__version__,
                  cuda=torch.version.cuda,ultralytics=ultralytics.__version__,
                  gpu=torch.cuda.get_device_name(options["device"]))
    (folder/"run_info.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    (folder/"pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable,"-m","pip","freeze"]))
    print("Results:",folder)

if __name__=="__main__":
    main()
