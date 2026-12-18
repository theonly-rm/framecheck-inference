"""Train one of the provided image or temporal video classifiers.

Expected layout: DATA/{train,val,test}/{real,fake}/...
Image models consume extracted face crops; 3D CNN consumes videos or frame folders.
"""
from __future__ import annotations
import argparse, itertools, json, random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from deepfake_detector.data import ImageFolderDataset, VideoFolderDataset
from deepfake_detector.models.classifiers import build_image_model, Temporal3DCNN

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def score(model, loader, device):
    model.eval(); ys=[]; probs=[]
    with torch.no_grad():
        for x,y in loader:
            logits=model(x.to(device)); probs.extend(logits.softmax(1)[:,1].cpu().tolist()); ys.extend(y.tolist())
    pred=(np.asarray(probs)>=.5).astype(int)
    precision,recall,f1,_=precision_recall_fscore_support(ys,pred,average="binary",zero_division=0)
    return {"accuracy":float(accuracy_score(ys,pred)),"auc":float(roc_auc_score(ys,probs)) if len(set(ys))==2 else None,
            "precision":float(precision),"recall":float(recall),"f1":float(f1)}

def video_balanced_sampler(dataset, num_samples=None):
    """Give each class equal sampling probability and each source video equal weight."""
    groups={}
    for index,item in enumerate(dataset.items):
        path,label=item[0],int(item[1])
        video_id=path.parent.name if path.suffix.lower() in {".jpg",".jpeg",".png",".webp"} else path.stem if path.is_file() else path.name
        groups.setdefault((label,video_id),[]).append(index)
    videos_per_class={label:sum(1 for group_label,_ in groups if group_label==label) for label in (0,1)}
    weights=torch.zeros(len(dataset),dtype=torch.double)
    for (label,_),indices in groups.items():
        weight=1.0/max(1,videos_per_class[label]*len(indices))
        weights[indices]=weight
    return WeightedRandomSampler(weights,num_samples=num_samples or len(dataset),replacement=True),videos_per_class

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True,help="Dataset root with train/val/test splits")
    ap.add_argument("--architecture",choices=["resnet50","efficientnet_b0","3d_cnn"],required=True)
    ap.add_argument("--epochs",type=int,default=10); ap.add_argument("--batch-size",type=int,default=24)
    ap.add_argument("--patience",type=int,default=5,help="Stop a run after this many epochs without better validation AUC (0 disables)")
    ap.add_argument("--workers",type=int,default=4); ap.add_argument("--grid-search",action="store_true")
    ap.add_argument("--init-checkpoint",type=Path,help="Continue fine-tuning from an existing checkpoint instead of ImageNet weights")
    ap.add_argument("--balance-videos",action=argparse.BooleanOptionalAction,default=True,
                    help="Sample real/fake classes equally and weight source videos equally (default: enabled)")
    ap.add_argument("--samples-per-epoch",type=int,
                    help="Draw this many training examples per epoch; only applies to the balanced sampler")
    ap.add_argument("--extra-train-data",type=Path,action="append",default=[],
                    help="Additional training-only DATA/train/{real,fake} root; may be supplied more than once")
    ap.add_argument("--extra-val-data",type=Path,action="append",default=[],
                    help="Additional validation-only DATA/{real,fake} root; checkpoint selection averages AUC across validation sources")
    ap.add_argument("--skip-test",action="store_true",
                    help="Do not load or evaluate the held-out test split during training")
    ap.add_argument("--output",type=Path,default=Path("checkpoints")); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--preprocessing-id",default="unspecified",help="Record the deterministic crop pipeline used for train/val/test")
    args=ap.parse_args(); seed_everything(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    temporal=args.architecture=="3d_cnn"
    Dataset=VideoFolderDataset if temporal else ImageFolderDataset
    train_ds=Dataset(args.data/"train",**({"training":True,"extra_roots":args.extra_train_data} if not temporal else {"frames":16,"size":112,"training":True,"extra_roots":args.extra_train_data}))
    val_ds=Dataset(args.data/"val",**({} if not temporal else {"frames":16,"size":112}))
    test_ds=None if args.skip_test else Dataset(args.data/"test",**({} if not temporal else {"frames":16,"size":112}))
    sampler,video_counts=video_balanced_sampler(train_ds,args.samples_per_epoch) if args.balance_videos else (None,{})
    train_dl=DataLoader(train_ds,batch_size=args.batch_size,shuffle=sampler is None,sampler=sampler,
                        num_workers=args.workers,pin_memory=device.type=="cuda")
    val_dl=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers)
    test_dl=None if test_ds is None else DataLoader(test_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers)
    extra_val_dls=[]
    for root in args.extra_val_data:
        extra_ds=Dataset(root,**({} if not temporal else {"frames":16,"size":112}))
        extra_val_dls.append((root,DataLoader(extra_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers)))
    arch=args.architecture
    candidates=list(itertools.product([1e-4,3e-4,1e-3],[0.0,1e-4])) if args.grid_search else [(3e-4,1e-4)]
    label_counts=np.bincount([int(item[1]) for item in train_ds.items],minlength=2)
    class_weights=(torch.ones(2,dtype=torch.float32,device=device) if sampler is not None else
                   torch.tensor(len(train_ds)/(2*np.maximum(label_counts,1)),dtype=torch.float32,device=device))
    if sampler is not None:
        print(json.dumps({"video_balanced_sampling":True,"source_videos_per_class":video_counts}),flush=True)
    best=-1; args.output.mkdir(parents=True,exist_ok=True)
    for lr,wd in candidates:
        model=Temporal3DCNN() if temporal else build_image_model(arch,pretrained=not bool(args.init_checkpoint))
        if args.init_checkpoint:
            initial=torch.load(args.init_checkpoint,map_location="cpu",weights_only=False)
            model.load_state_dict(initial["state_dict"])
        model.to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd); loss_fn=nn.CrossEntropyLoss(weight=class_weights)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=0.5,patience=2,min_lr=1e-6)
        local_best=-1; epochs_without_improvement=0
        for epoch in range(args.epochs):
            model.train(); losses=[]
            for step,(x,y) in enumerate(train_dl,1):
                optimizer.zero_grad(set_to_none=True); logits=model(x.to(device)); loss=loss_fn(logits,y.to(device)); loss.backward(); optimizer.step(); losses.append(loss.item())
                if step % 100 == 0:
                    print(json.dumps({"epoch":epoch+1,"batch":step,"batches":len(train_dl)}), flush=True)
            primary_metrics=score(model,val_dl,device)
            additional_metrics=[{"source":str(root),**score(model,loader,device)} for root,loader in extra_val_dls]
            all_validation=[primary_metrics,*additional_metrics]
            aucs=[item["auc"] for item in all_validation if item["auc"] is not None]
            objective=float(np.mean(aucs)) if aucs else float(np.mean([item["accuracy"] for item in all_validation]))
            metrics={"primary":primary_metrics,"additional_sources":additional_metrics,"selection_metric":"macro mean validation AUC" if aucs else "mean validation accuracy","selection_score":objective}
            scheduler.step(objective)
            print(json.dumps({"epoch":epoch+1,"lr":optimizer.param_groups[0]["lr"],"weight_decay":wd,"train_loss":float(np.mean(losses)),"validation":metrics}), flush=True)
            if objective>local_best:
                local_best=objective
                epochs_without_improvement=0
                if objective>best:
                    best=objective; torch.save({"architecture":arch,"state_dict":model.state_dict(),"validation":metrics,"lr":lr,"weight_decay":wd,"seed":args.seed,"epoch":epoch+1,"video_balanced_sampling":sampler is not None,"source_videos_per_class":video_counts,"preprocessing_id":args.preprocessing_id,"input_size":112 if temporal else 224,"clip_preprocessing":"yunet-face-crop-v1" if temporal else None},args.output/f"{arch}.pt")
            else:
                epochs_without_improvement+=1
            if args.patience and epochs_without_improvement>=args.patience:
                print(json.dumps({"early_stopping":True,"epoch":epoch+1,"patience":args.patience,"best_validation_auc":local_best}))
                break
    checkpoint=torch.load(args.output/f"{arch}.pt",map_location=device,weights_only=False)
    final_model=Temporal3DCNN() if temporal else build_image_model(arch,pretrained=False)
    final_model.load_state_dict(checkpoint["state_dict"]); final_model.to(device)
    report={"architecture":arch,"validation":checkpoint["validation"],"test":None if test_dl is None else score(final_model,test_dl,device),"device":str(device),"training_examples":len(train_ds),"test_examples":None if test_ds is None else len(test_ds)}
    (args.output/f"{arch}-metrics.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=="__main__": main()
