"""Preflight the extracted FF++ YuNet crops for class parity and split leakage."""
from __future__ import annotations
import argparse, json, re
from collections import Counter
from pathlib import Path

IMAGE_EXTS={".jpg", ".jpeg", ".png", ".webp"}
SPLITS=("train", "val", "test")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("data/faces-yunet"))
    parser.add_argument("--split-cache",type=Path,default=Path("data/ffpp-splits"))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    split_by_source={}
    for split in SPLITS:
        pairs=json.loads((args.split_cache/f"{split}.json").read_text())
        for pair in pairs:
            for source_id in pair:
                canonical=str(int(source_id))
                previous=split_by_source.setdefault(canonical,split)
                if previous != split:
                    raise SystemExit(f"Source {canonical} appears in both {previous} and {split} split lists")
    report={"dataset":"FaceForensics++ c23 YuNet crops","splits":{},"source_video_split_leakage":[],"checks":[]}
    for split in SPLITS:
        report["splits"][split]={}
        for label in ("real","fake"):
            class_dir=args.data/split/label
            if not class_dir.is_dir(): raise SystemExit(f"Missing directory: {class_dir}")
            video_dirs=sorted(p for p in class_dir.iterdir() if p.is_dir())
            counts=Counter(); images=0; invalid=[]
            for folder in video_dirs:
                marker=folder/".complete"
                crops=[p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
                if not marker.is_file(): invalid.append(f"{folder}: missing .complete marker")
                elif int(marker.read_text().strip() or "0") != len(crops): invalid.append(f"{folder}: marker count differs from crop count")
                counts[len(crops)]+=1; images+=len(crops)
                if label=="real":
                    if not folder.name.isdigit(): invalid.append(f"Unexpected real-video folder name: {folder.name}")
                    ids=[str(int(folder.name))] if folder.name.isdigit() else []
                else:
                    match=re.search(r"__(\d+)_(\d+)$",folder.name)
                    if not match: invalid.append(f"Cannot parse fake-video source pair: {folder.name}"); ids=[]
                    else: ids=[str(int(match.group(1))),str(int(match.group(2)))]
                for source_id in ids:
                    expected=split_by_source.get(source_id)
                    if expected != split:
                        report["source_video_split_leakage"].append({"clip":folder.name,"source_id":source_id,"clip_split":split,"official_split":expected})
            report["splits"][split][label]={"videos":len(video_dirs),"crops":images,"crops_per_video":dict(sorted(counts.items())),"incomplete_or_malformed":invalid}
        report["checks"].append({"split":split,"classes_have_crops":all(report["splits"][split][k]["crops"]>0 for k in ("real","fake")),"matched_preprocessing":not any(report["splits"][split][k]["incomplete_or_malformed"] for k in ("real","fake"))})
    report["status"]="pass" if not report["source_video_split_leakage"] and all(not row["incomplete_or_malformed"] for s in SPLITS for row in report["splits"][s].values()) else "fail"
    serialized=json.dumps(report,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(serialized+"\n")
    print(serialized)
    if report["status"]!="pass": raise SystemExit(1)

if __name__=="__main__": main()
