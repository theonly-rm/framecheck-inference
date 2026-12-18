from __future__ import annotations
import base64, io, json, os, tempfile
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from deepfake_detector.data import read_video_clip, image_transform
from deepfake_detector.faces import make_face_detector, aligned_face_crop
from deepfake_detector.models.classifiers import build_image_model, Temporal3DCNN

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
ROOT=Path(os.getenv("CHECKPOINT_DIR","checkpoints/first-run"))
TRANSFORM=image_transform(False)
BASELINE_REFERENCES={
    "resnet50":{"accuracy":.730,"auc":.684,"run":"FF++ c23 initial held-out run"},
    "efficientnet_b0":{"accuracy":.795,"auc":.858,"run":"FF++ c23 YuNet-crop re-evaluation"},
    "3d_cnn":{"accuracy":.649,"auc":.582,"run":"FF++ c23 initial held-out run"},
}

def load_model(architecture):
    ckpt=ROOT/f"{architecture}.pt"
    if not ckpt.exists(): return None
    model=Temporal3DCNN() if architecture=="3d_cnn" else build_image_model(architecture,pretrained=False)
    checkpoint=torch.load(ckpt,map_location=DEVICE,weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.decision_threshold=float(checkpoint.get("threshold",.5))
    model.clip_preprocessing=checkpoint.get("clip_preprocessing")
    return model.eval().to(DEVICE)

def gradcam(model,x,architecture):
    # Keep the temporal axis for the 3D CNN so the report can show which clip
    # segments contributed the strongest activation.
    target=model.layer4[-1] if architecture=="resnet50" else model.features[-2] if architecture=="efficientnet_b0" else model.features[14]
    activations=[]; gradients=[]
    h1=target.register_forward_hook(lambda _m,_i,o: activations.append(o))
    h2=target.register_full_backward_hook(lambda _m,_gi,go: gradients.append(go[0]))
    try:
        model.zero_grad(set_to_none=True); logits=model(x); logits[:,1].sum().backward()
        a=activations[-1]; g=gradients[-1]
        weights=g.mean(dim=tuple(range(2,g.ndim)),keepdim=True); cam=torch.relu((weights*a).sum(1,keepdim=True))
        temporal=cam.ndim==5
        if temporal:
            batch,_,steps,_,_=cam.shape
            cam=torch.nn.functional.interpolate(cam.permute(0,2,1,3,4).reshape(batch*steps,1,*cam.shape[-2:]),size=(224,224),mode="bilinear",align_corners=False)
            cam=cam.reshape(batch,steps,224,224)
        else:
            cam=torch.nn.functional.interpolate(cam,size=(224,224),mode="bilinear",align_corners=False)[:,0]
        maps=cam.detach().cpu().numpy()
        output=[]
        for sample in maps:
            if temporal:
                normalized=[]
                for plane in sample:
                    normalized.append((plane-plane.min())/(plane.max()-plane.min()+1e-8))
            else:
                normalized=[(sample-sample.min())/(sample.max()-sample.min()+1e-8)]
            output.append([cv2.cvtColor(cv2.applyColorMap(np.uint8(plane*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB) for plane in normalized])
        return output
    finally:
        h1.remove();h2.remove()

def encode_activation(frame, cam):
    overlay=cv2.addWeighted(frame,.58,cam,.42,0)
    ok,encoded=cv2.imencode(".jpg",cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,75])
    return "data:image/jpeg;base64,"+base64.b64encode(encoded).decode() if ok else None

def temporal_clip(frames, size=112):
    indices=np.linspace(0,len(frames)-1,16).astype(int)
    sampled=[cv2.resize(frames[int(i)],(size,size)).astype(np.float32)/255.0 for i in indices]
    arr=np.stack(sampled)
    arr=(arr-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return torch.from_numpy(arr).permute(3,0,1,2).contiguous().unsqueeze(0).to(DEVICE),indices

def center_preview(path):
    cap=cv2.VideoCapture(str(path));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,count//2));ok,frame=cap.read();cap.release()
    if not ok: raise ValueError("Could not read a preview frame.")
    h,w=frame.shape[:2];side=min(h,w);x=(w-side)//2;y=(h-side)//2
    return cv2.cvtColor(cv2.resize(frame[y:y+side,x:x+side],(224,224)),cv2.COLOR_BGR2RGB)

def _predict_frames(model,key,frames):
    if key=="3d_cnn":
        clip,_=temporal_clip(frames)
        with torch.no_grad(): return float(model(clip).softmax(1)[0,1])
    batch=torch.stack([TRANSFORM(Image.fromarray(frame)) for frame in frames]).to(DEVICE)
    with torch.no_grad(): return float(model(batch).softmax(1)[:,1].mean())

def _robustness_sweep(model,key,frames,threshold,baseline):
    variants=[]
    def add(name,altered):
        score=_predict_frames(model,key,altered)
        variants.append({"name":name,"score":score,"delta":score-baseline,"label":"Manipulated" if score>=threshold else "Likely authentic","decision_changed":(score>=threshold)!=(baseline>=threshold),"threshold":threshold})
    add("JPEG quality 40",[cv2.imdecode(cv2.imencode(".jpg",f,[cv2.IMWRITE_JPEG_QUALITY,40])[1],cv2.IMREAD_COLOR)[:,:,::-1] for f in frames])
    add("Half-size then upscaled",[cv2.resize(cv2.resize(f,(112,112)),(224,224)) for f in frames])
    add("Gaussian blur",[cv2.GaussianBlur(f,(7,7),2) for f in frames])
    add("Sparse 8-frame sampling",[frames[int(i)] for i in np.linspace(0,len(frames)-1,min(8,len(frames))).astype(int)])
    return {"model":{"resnet50":"ResNet-50","efficientnet_b0":"EfficientNet-B0","3d_cnn":"3D CNN"}[key],"baseline_score":baseline,"results":variants}

def _quality_report(path,count,fps,frames,frame_shapes,detected_faces,blur_scores,scores,thresholds,robustness):
    duration=count/fps if fps>0 else 0
    size=Path(path).stat().st_size
    width,height=frame_shapes[0] if frame_shapes else (0,0)
    bitrate_kbps=(size*8/1000/duration) if duration>0 else 0
    checks=[]
    def check(code,severity,title,detail): checks.append({"code":code,"severity":severity,"title":title,"detail":detail})
    if duration<1.5: check("short_clip","severe","Clip is very short",f"Decoded source duration is {duration:.2f} seconds; temporal evidence may be insufficient.")
    elif duration<3: check("short_clip","warning","Short clip",f"Clip duration is {duration:.2f} seconds.")
    if min(width,height)<160: check("low_resolution","severe","Very low resolution",f"Sampled frame size is {width}×{height}.")
    elif min(width,height)<320: check("low_resolution","warning","Low resolution",f"Sampled frame size is {width}×{height}; facial artifacts may be lost.")
    if bitrate_kbps<90: check("compression","severe","Likely heavy compression",f"Estimated bitrate is {bitrate_kbps:.0f} kb/s; this is a rough quality proxy, not a codec-level measurement.")
    elif bitrate_kbps<220: check("compression","warning","Possible heavy compression",f"Estimated bitrate is {bitrate_kbps:.0f} kb/s; this is a rough quality proxy.")
    needed=max(3,min(5,int(np.ceil(len(frames)*.35))))
    if detected_faces<needed: check("few_faces","severe","Too few usable faces",f"Face detector found {detected_faces} usable faces in {len(frames)} sampled frames; at least {needed} are recommended.")
    elif detected_faces<len(frames)*.65: check("face_coverage","warning","Limited face coverage",f"Usable faces were found in {detected_faces} of {len(frames)} sampled frames; center crops filled the remaining samples.")
    median_blur=float(np.median(blur_scores)) if blur_scores else 0
    if blur_scores and median_blur<8: check("blur","severe","Faces are heavily blurred",f"Median Laplacian variance is {median_blur:.1f}.")
    elif blur_scores and median_blur<25: check("blur","warning","Faces may be blurred",f"Median Laplacian variance is {median_blur:.1f}.")
    spread=max(scores)-min(scores) if len(scores)>1 else 0
    if len(set("Manipulated" if s>=t else "Likely authentic" for s,t in zip(scores,thresholds)))>1:
        check("model_disagreement","severe","Models disagree","The available model predictions fall on different sides of their decision thresholds.")
    elif spread>.25: check("model_spread","warning","Models give different scores",f"Model scores span {spread:.2f}; their outputs are not interchangeable.")
    margins=[abs(s-t) for s,t in zip(scores,thresholds)]
    if margins and min(margins)<.04: check("threshold_margin","warning","Score is near the decision boundary","A small score change could reverse the model label.")
    if robustness:
        deltas=[abs(item["delta"]) for item in robustness["results"]]
        if any(item["decision_changed"] for item in robustness["results"]): check("robustness_flip","severe","Result changes under a quality transform","At least one compression, resize, blur, or sampling variant crosses the decision threshold.")
        elif deltas and max(deltas)>.15: check("robustness_swing","warning","Result is sensitive to video quality",f"A tested transform changes the fake score by as much as {max(deltas):.2f}.")
    shift_codes={"low_resolution","compression","blur","robustness_flip","robustness_swing"}
    possible_shift=any(c["code"] in shift_codes for c in checks)
    severe=[c for c in checks if c["severity"]=="severe"]
    reasons=[c["title"] for c in severe]
    if margins and min(margins)<.04: reasons.append("score near decision boundary")
    if len(set("Manipulated" if s>=t else "Likely authentic" for s,t in zip(scores,thresholds)))>1: reasons.append("models disagree")
    return {"status":"warning" if checks else "good","possible_distribution_shift":possible_shift,"heuristic_only":True,"note":"These are input-quality and model-stability heuristics, not a trained out-of-distribution detector.","duration_seconds":duration,"resolution":{"width":width,"height":height},"estimated_bitrate_kbps":bitrate_kbps,"usable_faces":detected_faces,"sampled_frames":len(frames),"checks":checks,"inconclusive_reasons":reasons}

def analyze_video(path, choice, robustness=False):
    cap=cv2.VideoCapture(str(path)); count=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))); fps=float(cap.get(cv2.CAP_PROP_FPS) or 0); indexes=np.linspace(0,count-1,min(count,24)).astype(int)
    face_detector=make_face_detector()
    frames=[]; frame_numbers=[]; timestamps=[]; detected_faces=0; blur_scores=[]; frame_shapes=[]
    for idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,frame=cap.read()
        if not ok: continue
        frame_shapes.append((frame.shape[1],frame.shape[0]))
        aligned=aligned_face_crop(frame,face_detector,size=224,margin=.12)
        if aligned is not None:
            detected_faces+=1
            crop,_confidence=aligned
            blur_scores.append(float(cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()))
        else:
            h,w=frame.shape[:2]; side=min(h,w); x=(w-side)//2; y=(h-side)//2
            crop=cv2.resize(frame[y:y+side,x:x+side],(224,224))
        frames.append(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)); frame_numbers.append(int(idx)); timestamps.append(float(idx/fps) if fps>0 else 0.0)
    cap.release()
    if not frames: raise ValueError("No decodable video frames were found.")
    architectures={"EfficientNet-B0":"efficientnet_b0","ResNet-50":"resnet50","3D CNN":"3d_cnn"}
    compare_all=choice in ("Ensemble","Compare all three")
    keys=list(architectures.values()) if compare_all else [architectures[choice]]
    if robustness and compare_all: raise ValueError("Run the robustness lab with one selected model at a time.")
    scores=[]; thresholds=[]; cam_data=None; used=[]; image_frame_scores=[]; evidence=[]; temporal_evidence=[]; model_comparison=[]; loaded_models={}
    for key in keys:
        model=load_model(key)
        if model is None: continue
        used.append(key)
        loaded_models[key]=model
        thresholds.append(model.decision_threshold)
        frame_probabilities=None
        if key=="3d_cnn":
            clip,clip_indices=temporal_clip(frames)
            logits=model(clip);prob=float(logits.detach().softmax(1)[0,1])
            cam_maps=gradcam(model,clip,key)[0]
            temporal_indices=np.linspace(0,len(clip_indices)-1,len(cam_maps)).round().astype(int)
            strengths=np.array([float(m.mean()) for m in cam_maps],dtype=np.float32)
            low,high=float(strengths.min()),float(strengths.max())
            influences=(strengths-low)/(high-low+1e-8) if high-low>1e-8 else np.full_like(strengths,.5)
            for step,(cam,influence) in enumerate(zip(cam_maps,influences)):
                sampled_index=int(clip_indices[temporal_indices[step]])
                temporal_evidence.append({"frame_number":frame_numbers[sampled_index],"timestamp":timestamps[sampled_index],"score":float(influence),"activation":encode_activation(frames[sampled_index],cam),"score_kind":"temporal_influence"})
            center=len(temporal_evidence)//2
            if not image_frame_scores and temporal_evidence: cam_data=temporal_evidence[center]["activation"]
        else:
            ims=torch.stack([TRANSFORM(Image.fromarray(f)) for f in frames]).to(DEVICE)
            with torch.no_grad(): probs=model(ims).softmax(1)[:,1]
            prob=float(probs.mean())
            frame_probabilities=probs.detach().cpu().numpy().tolist()
            image_frame_scores.append(frame_probabilities)
            cams=[]
            for start in range(0,len(frames),8):
                cams.extend(gradcam(model,ims[start:start+8],key))
            this_evidence=[]
            for ix,(frame,score,maps) in enumerate(zip(frames,frame_probabilities,cams)):
                activation=encode_activation(frame,maps[0])
                this_evidence.append({"frame_number":frame_numbers[ix],"timestamp":timestamps[ix],"score":float(score),"activation":activation,"score_kind":"frame_score"})
            if not evidence or evidence[0].get("score_kind")=="frame_score":
                evidence=this_evidence
            # Explain the frame whose score is closest to the video average.
            ix=int(np.argmin(np.abs(np.asarray(frame_probabilities)-prob)))
            cam_data=this_evidence[ix]["activation"]
        scores.append(prob)
        reference=BASELINE_REFERENCES[key]
        model_comparison.append({"name":{"resnet50":"ResNet-50","efficientnet_b0":"EfficientNet-B0","3d_cnn":"3D CNN"}[key],"score":float(prob),"threshold":float(model.decision_threshold),"label":"Manipulated" if prob>=model.decision_threshold else "Likely authentic","scope":"clip" if key=="3d_cnn" else "frames","frame_scores":frame_probabilities,"baseline_accuracy":reference["accuracy"],"baseline_auc":reference["auc"],"baseline_run":reference["run"]})
    if not scores: raise RuntimeError("No trained checkpoints found. Place at least one .pt checkpoint (e.g. efficientnet_b0.pt) in CHECKPOINT_DIR.")
    confidence=float(np.mean(scores)); threshold=float(np.mean(thresholds))
    ensemble_threshold=ROOT/"ensemble-threshold.json"
    if compare_all and len(used)==len(keys) and ensemble_threshold.exists():
        threshold=float(json.loads(ensemble_threshold.read_text()).get("threshold",threshold))
    raw_label="Manipulated" if confidence>=threshold else "Likely authentic"
    if image_frame_scores:
        combined=np.mean(np.asarray(image_frame_scores),axis=0).tolist()
        for item,score in zip(evidence,combined):
            if item.get("score_kind")=="frame_score": item["score"]=float(score)
    elif temporal_evidence:
        evidence=temporal_evidence
        cam_data=evidence[len(evidence)//2]["activation"]
    robustness_report=_robustness_sweep(loaded_models[used[0]],used[0],frames,float(thresholds[0]),float(scores[0])) if robustness else None
    quality=_quality_report(path,count,fps,frames,frame_shapes,detected_faces,blur_scores,scores,thresholds,robustness_report)
    inconclusive=bool(quality["inconclusive_reasons"])
    label="Inconclusive" if inconclusive else raw_label
    warning="Face detection missed some sampled frames; center crops were used." if detected_faces<len(frames) else None
    if compare_all and len(used)!=len(keys):
        missing=[name for name,key in architectures.items() if key in keys and key not in used]
        note=f"Only {', '.join(used)} loaded on this server (missing: {', '.join(missing)})."
        warning=(warning+" " if warning else "")+note
    if "3d_cnn" in used and image_frame_scores:
        warning=(warning+" " if warning else "")+"The 3D CNN contributes a clip-level score; plotted frame scores combine the image models."
    selected_index=int(np.argmin(np.abs(np.asarray([item["score"] for item in evidence])-float(np.mean([item["score"] for item in evidence]))))) if evidence and evidence[0]["score_kind"]=="frame_score" else max(0,len(evidence)//2)
    return {"label":label,"raw_label":raw_label,"inconclusive":inconclusive,"confidence":confidence if confidence>=.5 else 1-confidence,"fake_score":confidence,"decision_threshold":threshold,"frames_analyzed":len(frames),"model":" + ".join(used),"heatmap":cam_data,"evidence":evidence,"selected_evidence_index":selected_index,"model_comparison":model_comparison if compare_all else None,"quality":quality,"robustness":robustness_report,"warning":warning}
