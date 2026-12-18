"""Create a deterministic, video-source-grouped DFDC evaluation-only holdout.

This never copies a DFDC clip into training or validation roots. The original
metadata.json files must be from an authorized labeled DFDC distribution.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

VIDEO_EXTS={".mp4", ".avi", ".mov", ".mkv"}
LABELS={"REAL":"real","FAKE":"fake"}

def stable_holdout(group:str,seed:int,fraction:float)->bool:
    digest=hashlib.sha256(f"dfdc-holdout:{seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:8],"big")/2**64 < fraction

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,required=True,help="Root containing DFDC shards with metadata.json")
    parser.add_argument("--output",type=Path,default=Path("data/dfdc-holdout-videos"),help="Evaluation-only output containing real/ and fake/")
    parser.add_argument("--fraction",type=float,default=.2,help="Fraction of source groups reserved for evaluation")
    parser.add_argument("--seed",type=int,default=2601)
    args=parser.parse_args()
    if not 0<args.fraction<1: parser.error("--fraction must be between 0 and 1")
    root=args.dataset_root.resolve()
    metadata_files=sorted(root.rglob("metadata.json"))
    if not metadata_files: raise SystemExit(f"No metadata.json files found under {root}")
    records=[]; source_groups={}
    for metadata_path in metadata_files:
        shard=metadata_path.parent
        metadata=json.loads(metadata_path.read_text())
        if not isinstance(metadata,dict): raise SystemExit(f"Expected a filename-to-record map in {metadata_path}")
        shard_id=shard.relative_to(root).as_posix()
        for filename,info in metadata.items():
            if not isinstance(info,dict): continue
            label=LABELS.get(str(info.get("label","")).upper())
            if label is None: continue
            video=(shard/filename).resolve()
            if not video.is_relative_to(root): raise SystemExit(f"Metadata path escapes dataset root: {metadata_path}:{filename}")
            if not video.is_file() or video.suffix.lower() not in VIDEO_EXTS: continue
            original=info.get("original")
            if label=="fake" and not original:
                raise SystemExit(f"Fake entry lacks source-video metadata; refusing unsafe split: {metadata_path}:{filename}")
            source_name=Path(str(original)).name if label=="fake" else Path(str(original or filename)).name
            group=source_name
            record={"path":video,"label":label,"group":group,"shard":shard_id}
            records.append(record); source_groups.setdefault(group,[]).append(record)
    if not records: raise SystemExit("No labeled video files found in the DFDC metadata shards")
    selected={key for key in source_groups if stable_holdout(key,args.seed,args.fraction)}
    if not selected: raise SystemExit("The deterministic holdout selected no source groups; try another --seed")
    counts={"real":0,"fake":0}; groups_by_class={"real":set(),"fake":set()}; shard_counts={}
    for record in records:
        if record["group"] not in selected: continue
        label=record["label"]
        relative=record["path"].relative_to(root)
        name="__".join((*relative.parent.parts,record["path"].name))
        destination=args.output/label/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.is_symlink():
            if destination.resolve()!=record["path"].resolve(): raise FileExistsError(f"Holdout path points to a different source: {destination}")
        elif destination.exists(): raise FileExistsError(f"Refusing to overwrite: {destination}")
        else: destination.symlink_to(record["path"].resolve())
        counts[label]+=1; groups_by_class[label].add(record["group"])
        shard_counts.setdefault(record["shard"],{"real":0,"fake":0})[label]+=1
    if not counts["real"] or not counts["fake"]:
        raise SystemExit(f"Reserved holdout must contain both classes; got {counts}. Try another --seed.")
    inventory=sorted(f"{r['path'].relative_to(root).as_posix()}|{r['label']}|{r['group']}" for r in records if r["group"] in selected)
    manifest={"dataset":"DFDC labeled public training release","role":"evaluation-only holdout; never add to training or validation","selection":{"method":"stable SHA-256 assignment of source groups","fraction":args.fraction,"seed":args.seed,"selected_source_groups":len(selected),"inventory_sha256":hashlib.sha256("\n".join(inventory).encode()).hexdigest()},"video_counts":counts,"source_groups_by_class":{label:len(items) for label,items in groups_by_class.items()},"shards":shard_counts,"metadata_files_read":len(metadata_files),"source_group":"FAKE original filename, paired with same-shard REAL filename; each source and its generated fakes remain together"}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__": main()
