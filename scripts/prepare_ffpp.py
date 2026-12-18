"""Map the official FaceForensics++ videos into the trainer's split layout.

Uses the official pair-based train/val/test split files and symlinks the c23
videos. The separate DeepFakeDetection subset is intentionally excluded.
"""
from __future__ import annotations
import argparse, json, urllib.request
from pathlib import Path

SPLIT_URLS = {
    name: f"https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{name}.json"
    for name in ("train", "val", "test")
}
METHODS = ("Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures")

def get_splits(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, url in SPLIT_URLS.items():
        path = cache / f"{name}.json"
        if not path.exists(): urllib.request.urlretrieve(url, path)
        data[name] = json.loads(path.read_text())
    return data

def original_index(folder: Path):
    result = {}
    for p in folder.glob("*.mp4"):
        if p.stem.isdigit(): result[int(p.stem)] = p
    return result

def fake_index(folder: Path):
    result = {}
    for p in folder.glob("*.mp4"):
        bits = p.stem.split("_")
        if len(bits) == 2 and all(b.isdigit() for b in bits):
            result[(int(bits[0]), int(bits[1]))] = p
    return result

def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve(): return
        dst.unlink()
    elif dst.exists(): return
    dst.symlink_to(src.resolve())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("data/ffpp-training"))
    ap.add_argument("--split-cache",type=Path,default=Path("data/ffpp-splits"))
    args=ap.parse_args(); root=args.dataset_root; out=args.output
    original_dir=root/"original_sequences/youtube/c23/videos"
    if not original_dir.is_dir(): raise SystemExit(f"Missing c23 original videos directory: {original_dir}")
    splits=get_splits(args.split_cache); originals=original_index(original_dir)
    id_split={}
    for split,pairs in splits.items():
        for pair in pairs:
            for value in pair:
                ident=int(value)
                if ident in id_split and id_split[ident] != split:
                    raise SystemExit(f"Official split overlap for original video {ident}")
                id_split[ident]=split
    counts={s:{"real":0,"fake":0,"missing":0} for s in splits}
    for ident,split in id_split.items():
        src=originals.get(ident)
        if src is None: counts[split]["missing"]+=1; continue
        link(src,out/split/"real"/src.name); counts[split]["real"]+=1
    for method in METHODS:
        folder=root/f"manipulated_sequences/{method}/c23/videos"
        if not folder.is_dir(): continue
        for pair,src in fake_index(folder).items():
            split_a=id_split.get(pair[0]); split_b=id_split.get(pair[1])
            if split_a is None or split_b is None or split_a != split_b: continue
            dst=out/split_a/"fake"/f"{method}__{src.name}"
            link(src,dst); counts[split_a]["fake"]+=1
    manifest={"dataset":"FaceForensics++ c23","split_source":"official authors' pair splits","excluded":["DeepFakeDetection"],"methods":list(METHODS),"counts":counts}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))

if __name__=="__main__": main()
