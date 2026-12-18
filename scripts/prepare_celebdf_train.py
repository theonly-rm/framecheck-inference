"""Stage authorized Celeb-DF v2 videos as training-only additions.

The authors' official testing list is mandatory. Listed files are never staged.
The script does not download the dataset or change FF++ validation/test data.
"""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path

VIDEO_EXTS={".mp4", ".avi", ".mov", ".mkv"}
SOURCES={"Celeb-real":"real", "YouTube-real":"real", "Celeb-synthesis":"fake"}

def read_test_list(path:Path)->tuple[set[str],list[str]]:
    if not path.is_file(): raise SystemExit(f"Required official test list is missing: {path}")
    values=set(); videos=[]
    for raw in path.read_text(errors="replace").splitlines():
        entry=raw.strip().replace("\\", "/").split()[-1] if raw.strip() else ""
        if entry and not entry.startswith("#"):
            if Path(entry).suffix.lower() not in VIDEO_EXTS: continue
            values.add(entry.casefold())
            values.add(Path(entry).name.casefold())
            videos.append(entry)
    if not values: raise SystemExit(f"Official test list is empty: {path}")
    return values,videos

def celeb_source_keys(name:str)->set[str]:
    """Return source-video keys encoded by Celeb-DF filenames."""
    stem=Path(name).stem
    fake=re.fullmatch(r"id(\d+)_id(\d+)_(\d+)",stem)
    if fake:
        # A fake uses one celebrity's face in another celebrity's source clip.
        # Reserve both associated real-video keys to avoid source leakage.
        return {f"id{fake.group(1)}_{fake.group(3)}",f"id{fake.group(2)}_{fake.group(3)}"}
    real=re.fullmatch(r"id(\d+)_(\d+)",stem)
    return {f"id{real.group(1)}_{real.group(2)}"} if real else set()

def dev_group_key(source:str,name:str)->str:
    keys=sorted(celeb_source_keys(name))
    if source=="Celeb-synthesis":
        match=re.fullmatch(r"id(\d+)_id(\d+)_(\d+)",Path(name).stem)
        return f"celeb-real:id{match.group(2)}_{match.group(3)}"
    if source=="Celeb-real" and keys: return f"celeb-real:{keys[0]}"
    return f"{source}:{Path(name).stem}"

def split_group(key:str,seed:int,val_fraction:float)->str:
    digest=hashlib.sha256(f"{seed}:{key}".encode()).digest()
    value=int.from_bytes(digest[:8],"big")/2**64
    return "val" if value<val_fraction else "train"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,required=True,help="Authorized, locally downloaded Celeb-DF v2 root")
    parser.add_argument("--output",type=Path,default=Path("data/celebdf-training-videos"),help="Output root containing train/{real,fake}")
    parser.add_argument("--test-output",type=Path,help="Optional separate output root containing official test-list videos/{real,fake}")
    parser.add_argument("--val-fraction",type=float,default=.15,help="Source-video-group share for Celeb-DF development validation")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if not 0<args.val_fraction<1: parser.error("--val-fraction must be between 0 and 1")
    root=args.dataset_root
    test_entries,test_video_paths=read_test_list(root/"List_of_testing_videos.txt")
    test_source_keys=set().union(*(celeb_source_keys(entry) for entry in test_entries))
    staged={split:{"real":0,"fake":0} for split in ("train","val")}; skipped_test={"real":0,"fake":0}; per_source={}; groups={"train":set(),"val":set()}
    resolved={name:root/name for name in SOURCES}
    missing=[str(path) for path in resolved.values() if not path.is_dir()]
    if missing: raise SystemExit("Missing official Celeb-DF v2 folders: "+", ".join(missing))
    for source,label in SOURCES.items():
        source_root=resolved[source]; seen=0; source_staged=0; source_skipped=0
        for path in sorted(source_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS: continue
            seen+=1
            relative=path.relative_to(root).as_posix().casefold()
            if source in {"Celeb-real","Celeb-synthesis"} and not celeb_source_keys(path.name):
                raise SystemExit(f"Cannot establish source-video keys from {source} filename; refusing unsafe split: {path.name}")
            shares_held_out_source=bool(celeb_source_keys(path.name)&test_source_keys)
            if relative in test_entries or path.name.casefold() in test_entries or shares_held_out_source:
                skipped_test[label]+=1
                source_skipped+=1
                continue
            group=dev_group_key(source,path.name)
            split=split_group(group,args.seed,args.val_fraction)
            groups[split].add(group)
            destination=args.output/split/label/f"{source}__{path.name}"
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.is_symlink():
                if destination.resolve()!=path.resolve(): raise FileExistsError(f"Staged path points to a different source: {destination}")
            elif destination.exists():
                raise FileExistsError(f"Refusing to overwrite staged file: {destination}")
            else:
                destination.symlink_to(path.resolve())
            staged[split][label]+=1
            source_staged+=1
        per_source[source]={"available_videos":seen,"staged_for_training":source_staged,"official_test_or_source_overlap_excluded":source_skipped}
    test_counts={"real":0,"fake":0}
    if args.test_output:
        for entry in test_video_paths:
            path=root/entry
            if not path.is_file(): raise SystemExit(f"Official test-list video does not exist: {path}")
            category=Path(entry).parts[0] if Path(entry).parts else ""
            if category not in SOURCES: raise SystemExit(f"Unrecognized source category in official test list: {entry}")
            label=SOURCES[category]
            destination=args.test_output/label/f"{category}__{path.name}"
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.is_symlink():
                if destination.resolve()!=path.resolve(): raise FileExistsError(f"Test staging path points to a different source: {destination}")
            elif destination.exists(): raise FileExistsError(f"Refusing to overwrite staged test file: {destination}")
            else: destination.symlink_to(path.resolve())
            test_counts[label]+=1
    if any(not staged[split][label] for split in staged for label in ("real","fake")):
        raise SystemExit(f"Expected real and fake videos in each development split: {staged}; check dataset root, test list, and val fraction")
    manifest={"dataset":"Celeb-DF v2","training_use":"train + development-validation only","official_test_list":"List_of_testing_videos.txt","development_videos":staged,"development_source_groups":{split:len(items) for split,items in groups.items()},"val_fraction":args.val_fraction,"split_seed":args.seed,"excluded_official_test_or_source_overlap":skipped_test,"official_test_videos_staged_separately":test_counts if args.test_output else None,"source_folders":per_source,"held_out_data":"Official Celeb-DF testing-list entries and filename-linked source videos are excluded from both development splits; FF++ validation/test are unchanged","source_leakage_policy":"All crops and fake variants tied to one underlying Celeb-real source-video key stay in one development split; reserve both identity/sequence keys encoded in official test fake filenames","terms":"Dataset requester must follow the authors' Terms to Use Celeb-DF"}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__": main()
