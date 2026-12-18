"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowDownToLine,
  ArrowUpRight,
  BadgeCheck,
  Check,
  CircleHelp,
  FileVideo2,
  Fingerprint,
  Gauge,
  Image as ImageIcon,
  LockKeyhole,
  Play,
  ScanFace,
  Shield,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { useAuth } from "./AuthContext";
import { SiteHeader } from "./SiteHeader";
import { analyzeVideoInBrowser, checkBrowserModelsReady } from "../_lib/browserInference";

type FrameEvidence = {
  frame_number: number;
  timestamp: number;
  score: number;
  activation?: string | null;
  score_kind: "frame_score" | "temporal_influence" | "ai_frame_score";
};

type ModelComparison = {
  name: string;
  score: number;
  threshold: number;
  label: string;
  scope: "frames" | "clip";
  frame_scores?: number[] | null;
  baseline_accuracy?: number | null;
  baseline_auc?: number | null;
  baseline_run?: string | null;
};

type QualityCheck = {
  code: string;
  severity: "warning" | "severe";
  title: string;
  detail: string;
};

type Analysis = {
  label: string;
  raw_label?: string;
  inconclusive?: boolean;
  confidence: number;
  fake_score?: number;
  decision_threshold?: number;
  frames_analyzed: number;
  model: string;
  heatmap?: string;
  evidence?: FrameEvidence[];
  selected_evidence_index?: number;
  model_comparison?: ModelComparison[] | null;
  quality?: {
    status: string;
    possible_distribution_shift: boolean;
    heuristic_only: boolean;
    note: string;
    duration_seconds: number;
    resolution: { width: number; height: number };
    estimated_bitrate_kbps: number;
    usable_faces: number;
    sampled_frames: number;
    checks: QualityCheck[];
    inconclusive_reasons: string[];
  };
  robustness?: {
    model: string;
    baseline_score: number;
    results: {
      name: string;
      score: number;
      delta: number;
      label: string;
      decision_changed: boolean;
      threshold: number;
    }[];
  } | null;
  provenance_note?: string | null;
  warning?: string;
};

type HealthStatus = {
  inferenceConfigured: boolean;
  localOnlyAvailable: boolean;
  remoteInferenceAvailable: boolean;
  directUploadUrl?: string | null;
  uploadRetention: string;
};

type RetentionPolicy = "after-analysis" | "15-minutes" | "tab-session";
export type AnalyzerMode = "face_deepfake" | "ai_media";

const FACE_MODELS = ["Compare all three", "EfficientNet-B0", "ResNet-50", "3D CNN"];
const DATASETS = [
  { name: "FaceForensics++", summary: "Face swaps, reenactment, and facial editing across compression levels" },
  { name: "Celeb-DF v2", summary: "High-resolution celebrity face swaps with fewer boundary artifacts" },
  { name: "DFDC", summary: "In-the-wild clips with varied lighting and camera quality" },
];
const AI_GENERATORS = [
  { name: "Held-out Test (399 items)", summary: "Framecheck AI ViT achieved 98.0% accuracy (0.9998 AUC) across real & AI videos and photos" },
  { name: "Unseen Generators (136 clips)", summary: "81.6% accuracy / 0.939 AUC / 96.5% precision on Sora 2, Veo 3.1 & Veo 3.1 Fast held out from training" },
  { name: "Training Sources", summary: "Custom-trained ViT-Small 384 on Pexels real clips, aslhlf/Gen_videos, and Parveshiiii/AI-vs-Real" },
];

const SAMPLE_REPORT: Analysis = {
  label: "Manipulated",
  confidence: 0.89,
  fake_score: 0.89,
  decision_threshold: 0.744,
  frames_analyzed: 16,
  model: "Compare all three",
  selected_evidence_index: 2,
  evidence: [
    { frame_number: 1, timestamp: 0, score: 0.62, score_kind: "frame_score" },
    { frame_number: 18, timestamp: 0.8, score: 0.78, score_kind: "frame_score" },
    { frame_number: 36, timestamp: 1.5, score: 0.94, score_kind: "frame_score" },
    { frame_number: 54, timestamp: 2.3, score: 0.86, score_kind: "frame_score" },
    { frame_number: 72, timestamp: 3.0, score: 0.74, score_kind: "frame_score" },
    { frame_number: 90, timestamp: 3.8, score: 0.83, score_kind: "frame_score" },
  ],
  quality: {
    status: "good",
    possible_distribution_shift: false,
    heuristic_only: true,
    note: "These are input-quality and model-stability heuristics, not a trained out-of-distribution detector.",
    duration_seconds: 4.2,
    resolution: { width: 1280, height: 720 },
    estimated_bitrate_kbps: 1450,
    usable_faces: 16,
    sampled_frames: 16,
    checks: [],
    inconclusive_reasons: [],
  },
  model_comparison: [
    {
      name: "EfficientNet-B0",
      score: 0.89,
      threshold: 0.744,
      label: "Manipulated",
      scope: "frames",
      baseline_accuracy: 0.905,
      baseline_auc: 0.973,
      baseline_run: "FF++ c23 + Celeb-DF v2 dev (YuNet crops)",
    },
    {
      name: "ResNet-50",
      score: 0.81,
      threshold: 0.98,
      label: "Likely authentic",
      scope: "frames",
    },
    {
      name: "3D CNN",
      score: 0.72,
      threshold: 0.616,
      label: "Manipulated",
      scope: "clip",
    },
  ],
  robustness: {
    model: "EfficientNet-B0",
    baseline_score: 0.89,
    results: [
      { name: "JPEG recompression (quality 65)", score: 0.84, delta: -0.05, label: "Manipulated", decision_changed: false, threshold: 0.744 },
      { name: "Downscale & upscale (0.5x)", score: 0.79, delta: -0.1, label: "Manipulated", decision_changed: false, threshold: 0.744 },
      { name: "Gaussian blur (subtle)", score: 0.71, delta: -0.18, label: "Likely authentic", decision_changed: true, threshold: 0.744 },
    ],
  },
};

function formatTimestamp(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function ModelComparisonView({ models: comparison }: { models: ModelComparison[] }) {
  const manipulated = comparison.filter((item) => item.label === "Manipulated").length;
  const split = new Set(comparison.map((item) => item.label)).size > 1;

  return (
    <section className="subpanel" aria-labelledby="model-comparison-title">
      <div className="subpanel-head">
        <div>
          <strong id="model-comparison-title">Model breakdown</strong>
          <small>
            {split
              ? `${manipulated} of ${comparison.length} models flagged manipulation. Inspect sampled frames closely.`
              : `All ${comparison.length} models agree on this clip (${comparison[0]?.label ?? "No result"}).`}
          </small>
        </div>
        <span className={`pill-tag ${split ? "warn" : ""}`}>{split ? "Mixed signal" : "Agreement"}</span>
      </div>

      <div className="comparison-grid">
        {comparison.map((item) => (
          <article className="comparison-tile" key={item.name}>
            <div className="comparison-tile-head">
              <strong>{item.name}</strong>
              <span className={`verdict-chip ${item.label === "Manipulated" ? "fake" : "real"}`}>{item.label}</span>
            </div>
            <div className="comparison-pct">{(item.score * 100).toFixed(1)}%</div>
            <div className="score-bar" aria-hidden="true">
              <div className="score-bar-fill" style={{ width: `${Math.min(100, Math.max(0, item.score * 100))}%` }} />
              <div className="score-bar-cutoff" style={{ left: `${Math.min(100, Math.max(0, item.threshold * 100))}%` }} title={`Threshold ${(item.threshold * 100).toFixed(1)}%`} />
            </div>
            <small>
              {item.scope === "clip" ? "Clip score" : "Mean frame score"} · Cutoff {(item.threshold * 100).toFixed(1)}%
            </small>
            {item.baseline_accuracy != null && item.baseline_auc != null && (
              <small>FF++ ref: {(item.baseline_accuracy * 100).toFixed(1)}% acc · AUC {item.baseline_auc.toFixed(3)}</small>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}

function QualityChecks({
  quality,
  isAiMode,
  provenanceNote,
}: {
  quality: NonNullable<Analysis["quality"]>;
  isAiMode: boolean;
  provenanceNote?: string | null;
}) {
  const missingFaces = !isAiMode && quality.checks.some((c) => c.code === "few_faces");
  const isPhoto = isAiMode && quality.duration_seconds === 0;
  return (
    <section className="subpanel" aria-label="Media quality checks">
      <div className="subpanel-head">
        <div>
          <strong>{isPhoto ? "Photo quality & reliability" : "Clip quality & reliability"}</strong>
          <small>{quality.note}</small>
        </div>
        <span className={`pill-tag ${quality.checks.length || quality.possible_distribution_shift ? "warn" : ""}`}>
          {quality.possible_distribution_shift ? "Possible shift" : quality.checks.length === 0 ? "Clear" : `${quality.checks.length} warning${quality.checks.length === 1 ? "" : "s"}`}
        </span>
      </div>

      <div className="facts-row">
        {isPhoto ? (
          <span>Still photo</span>
        ) : (
          <span>{quality.duration_seconds.toFixed(1)}s</span>
        )}
        <span>{quality.resolution.width}×{quality.resolution.height}</span>
        {!isPhoto && <span>~{Math.round(quality.estimated_bitrate_kbps)} kb/s</span>}
        {isAiMode ? (
          <span>{isPhoto ? "Full scene analyzed" : `${quality.sampled_frames} full scenes analyzed`}</span>
        ) : (
          <span>{quality.usable_faces}/{quality.sampled_frames} faces detected</span>
        )}
        {provenanceNote && <span>{provenanceNote}</span>}
      </div>

      {quality.checks.length > 0 && (
        <ul className="check-list">
          {quality.checks.map((check) => (
            <li className={check.severity} key={check.code}>
              <strong>{check.title}</strong>
              <span>{check.detail}</span>
            </li>
          ))}
        </ul>
      )}

      {quality.inconclusive_reasons.length > 0 && (
        <div className="inline-error">
          <strong>Marked inconclusive:</strong> {quality.inconclusive_reasons.join(" · ")}
        </div>
      )}

      {missingFaces && (
        <div className="notice-actions" style={{ marginTop: 10 }}>
          <a className="secondary-btn" href="/ai-detector">
            <Sparkles size={13} /> Check on AI Videos &amp; Photos instead <ArrowUpRight size={13} />
          </a>
        </div>
      )}
    </section>
  );
}

function RobustnessLab({ robustness }: { robustness: NonNullable<Analysis["robustness"]> }) {
  const flipped = robustness.results.some((item) => item.decision_changed);

  return (
    <section className="subpanel" aria-label="Robustness stress tests">
      <div className="subpanel-head">
        <div>
          <strong>Robustness stress tests</strong>
          <small>{robustness.model} re-scored after simulated compression, scaling, and blur.</small>
        </div>
        <span className={`pill-tag ${flipped ? "warn" : ""}`}>{flipped ? "Label sensitive" : "Stable"}</span>
      </div>

      <div className="stress-list">
        {robustness.results.map((item) => (
          <div className={`stress-item ${item.decision_changed ? "changed" : ""}`} key={item.name}>
            <span>{item.name}</span>
            <strong>
              {(item.score * 100).toFixed(1)}% ({item.delta >= 0 ? "+" : ""}{(item.delta * 100).toFixed(1)} pp · {item.label})
            </strong>
          </div>
        ))}
      </div>
    </section>
  );
}

export function MediaAnalyzer({ mode }: { mode: AnalyzerMode }) {
  const isAiDetectorPage = mode === "ai_media";
  const { user } = useAuth();
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState(isAiDetectorPage ? "AI Video Detector" : "EfficientNet-B0");
  const [busy, setBusy] = useState(false);
  const [progressLabel, setProgressLabel] = useState("");
  const [result, setResult] = useState<Analysis | null>(null);
  const [isSamplePreview, setIsSamplePreview] = useState(false);
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [selectedEvidenceIndex, setSelectedEvidenceIndex] = useState(0);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [browserModelsReady, setBrowserModelsReady] = useState<boolean | null>(null);
  const [processingMode, setProcessingMode] = useState<"browser" | "configured" | "local_only">("browser");
  const [retentionPolicy, setRetentionPolicy] = useState<RetentionPolicy>("15-minutes");
  const [runRobustness, setRunRobustness] = useState(false);

  const isImageFile = Boolean(file?.type.startsWith("image/"));
  const preview = useMemo(() => (file ? URL.createObjectURL(file) : ""), [file]);
  const inferenceReady = Boolean(
    processingMode === "browser"
      ? browserModelsReady
      : processingMode === "local_only"
        ? health?.localOnlyAvailable
        : health?.remoteInferenceAvailable
  );
  const capabilitiesLoaded = health !== null && browserModelsReady !== null;

  useEffect(() => {
    let active = true;
    Promise.all([
      fetch("/api/health")
        .then((response) => response.json() as Promise<HealthStatus>)
        .catch(
          (): HealthStatus => ({
            inferenceConfigured: false,
            localOnlyAvailable: false,
            remoteInferenceAvailable: false,
            uploadRetention: "unknown",
          })
        ),
      checkBrowserModelsReady().catch(() => ({ ready: false, meta: null, missing: [] })),
    ]).then(([status, browserStatus]) => {
      if (!active) return;
      setHealth(status);
      setBrowserModelsReady(browserStatus.ready);
      if (browserStatus.ready) {
        setProcessingMode("browser");
        setModel(isAiDetectorPage ? "AI Video Detector" : "EfficientNet-B0");
      } else if (status.remoteInferenceAvailable) {
        setProcessingMode("configured");
      } else if (status.localOnlyAvailable) {
        setProcessingMode("local_only");
      } else {
        setProcessingMode("browser");
      }
    });
    return () => {
      active = false;
    };
  }, [isAiDetectorPage]);

  useEffect(() => {
    if (!preview) return;
    const revokePreview = () => URL.revokeObjectURL(preview);
    window.addEventListener("pagehide", revokePreview);
    return () => {
      window.removeEventListener("pagehide", revokePreview);
      revokePreview();
    };
  }, [preview]);

  useEffect(() => {
    if (!preview || retentionPolicy === "tab-session") return;
    if (retentionPolicy === "after-analysis") {
      if (!result || isSamplePreview || busy) return;
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      return;
    }
    const timer = window.setTimeout(() => {
      setFile(null);
      setResult(null);
      setIsSamplePreview(false);
      setError("");
      setSelectedEvidenceIndex(0);
      if (inputRef.current) inputRef.current.value = "";
    }, 15 * 60 * 1000);
    return () => window.clearTimeout(timer);
  }, [preview, retentionPolicy, result, isSamplePreview, busy]);

  function choose(candidate?: File) {
    setError("");
    if (isSamplePreview) {
      setResult(null);
      setIsSamplePreview(false);
    }
    if (!candidate) return;
    if (isAiDetectorPage) {
      if (!candidate.type.startsWith("video/") && !candidate.type.startsWith("image/")) {
        setError("Please select a valid video (MP4, MOV, WebM) or photo (JPG, PNG, WebP).");
        return;
      }
    } else if (!candidate.type.startsWith("video/")) {
      setError("Please select a valid video file (MP4, MOV, or AVI).");
      return;
    }
    if (candidate.size > 500 * 1024 * 1024) {
      setError("File must be smaller than 500 MB.");
      return;
    }
    setFile(candidate);
  }

  function clearSessionData() {
    setFile(null);
    setResult(null);
    setIsSamplePreview(false);
    setError("");
    setSelectedEvidenceIndex(0);
    if (inputRef.current) inputRef.current.value = "";
  }

  function loadSampleReport() {
    setError("");
    setIsSamplePreview(true);
    setResult(SAMPLE_REPORT);
    setSelectedEvidenceIndex(SAMPLE_REPORT.selected_evidence_index ?? 0);
  }

  function exportReport() {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = isSamplePreview ? "framecheck-sample-report.json" : "framecheck-report.json";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function analyze() {
    if (!file || !inferenceReady) return;
    const activeModel = isAiDetectorPage ? "AI Video Detector" : model;
    setBusy(true);
    setProgressLabel("");
    setError("");
    setResult(null);
    setIsSamplePreview(false);
    try {
      if (processingMode === "browser") {
        const payload = await analyzeVideoInBrowser(file, {
          robustness: runRobustness,
          modelChoice: activeModel,
          onProgress: setProgressLabel,
        });
        setResult(payload);
        setSelectedEvidenceIndex(payload.selected_evidence_index ?? 0);
        return;
      }

      const data = new FormData();
      data.append("video", file);
      data.append("model", activeModel);
      data.append("robustness", String(runRobustness));
      const useDirectUpload =
        processingMode === "configured" &&
        Boolean(health?.directUploadUrl);
      const endpoint = useDirectUpload ? `${health!.directUploadUrl}/analyze` : "/api/analyze";
      const headers: Record<string, string> = useDirectUpload
        ? {}
        : { "x-framecheck-processing-mode": processingMode };
      if (user) {
        headers.authorization = `Bearer ${await user.getIdToken()}`;
      }
      const response = await fetch(endpoint, { method: "POST", body: data, headers });
      const rawText = await response.text();
      let payload: (Analysis & { error?: string; detail?: string }) | null = null;
      try {
        payload = rawText ? (JSON.parse(rawText) as Analysis & { error?: string; detail?: string }) : null;
      } catch {
        payload = null;
      }
      if (!response.ok || !payload) {
        throw new Error(payload?.error ?? payload?.detail ?? (rawText || "Analysis failed."));
      }
      setResult(payload);
      setSelectedEvidenceIndex(payload.selected_evidence_index ?? 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed.");
    } finally {
      setBusy(false);
      setProgressLabel("");
    }
  }

  const activeEvidence = result?.evidence?.[selectedEvidenceIndex];
  const isAiResult = Boolean(
    isAiDetectorPage ||
      result?.evidence?.[0]?.score_kind === "ai_frame_score" ||
      result?.model.includes("ai_video_vit") ||
      result?.label === "AI-generated" ||
      result?.label === "Likely real"
  );
  const verdictTone = result?.inconclusive
    ? "uncertain"
    : result?.label.toLowerCase().includes("fake") ||
        result?.label.toLowerCase().includes("manip") ||
        result?.label.toLowerCase().includes("ai-generated")
      ? "fake"
      : "real";

  return (
    <>
      <SiteHeader active={isAiDetectorPage ? "ai-detector" : "analyze"} />
      <main className="page-main">
        <div className="page-intro">
          <div>
            <h1>
              {isAiDetectorPage
                ? "Detect AI-generated videos and photos"
                : "Check a video for face manipulation"}
            </h1>
            <p>
              {isAiDetectorPage
                ? "Upload any video or photo to check whether it was generated by AI (Sora, Veo, Runway, Kling, Midjourney, Flux, Stable Diffusion) or captured from a real camera — no face required."
                : "Upload a clip to inspect face frames across spatial and temporal models, check video quality warnings, and review confidence limits."}
            </p>
          </div>
          <div className="status-pill" title={inferenceReady ? (processingMode === "browser" ? "Models run directly inside your browser" : "Connected to inference backend") : "Scanning engine not yet loaded"}>
            <span className={`status-dot ${inferenceReady ? "ready" : ""}`} />
            <span>
              {!capabilitiesLoaded
                ? "Checking models…"
                : inferenceReady
                  ? processingMode === "browser"
                    ? "Ready on this device"
                    : "Backend connected"
                  : "Scanning offline"}
            </span>
          </div>
        </div>

        <div className="workspace-grid">
          <section className="card" aria-labelledby="upload-panel-heading">
            <div className="card-head">
              <h2 id="upload-panel-heading">
                {isAiDetectorPage ? "Upload video or photo & settings" : "Upload video & settings"}
              </h2>
              <span className="card-meta">
                {isAiDetectorPage ? "MP4, MOV, WebM, JPG, PNG up to 500 MB" : "MP4, MOV, AVI up to 500 MB"}
              </span>
            </div>

            {!file ? (
              <div
                className={`dropzone ${drag ? "dragging" : ""}`}
                onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
                onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]); }}
                onClick={() => inputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inputRef.current?.click(); } }}
              >
                <input
                  ref={inputRef}
                  type="file"
                  accept={isAiDetectorPage ? "video/*,image/*" : "video/*"}
                  hidden
                  onChange={(e) => choose(e.target.files?.[0])}
                />
                <div className="upload-badge"><Upload size={19} /></div>
                <strong>{isAiDetectorPage ? "Drop a video or photo here" : "Drop a video here"}</strong>
                <span>or <u>browse from your device</u></span>
                <small>
                  <LockKeyhole size={12} />{" "}
                  {processingMode === "browser"
                    ? "Analyzed privately in your browser — your file never leaves this device"
                    : "Stays in temporary memory and is not saved to your browser"}
                </small>
              </div>
            ) : (
              <div className="video-preview-card">
                {isImageFile ? <img src={preview} alt={file.name} /> : <video ref={videoRef} src={preview} controls />}
                <div className="video-meta-bar">
                  {isImageFile ? <ImageIcon size={18} /> : <FileVideo2 size={18} />}
                  <div className="video-meta-text">
                    <strong>{file.name}</strong>
                    <small>{(file.size / 1024 / 1024).toFixed(1)} MB ready</small>
                  </div>
                  <button type="button" className="icon-btn" aria-label="Remove file" onClick={clearSessionData}>
                    <X size={16} />
                  </button>
                </div>
              </div>
            )}

            {error && <div className="inline-error">{error}</div>}

            <div className="controls-stack">
              {isAiDetectorPage ? (
                <div className="control-row">
                  <div className="control-copy">
                    <strong>AI content detector</strong>
                    <span>Custom-trained Framecheck AI ViT checks full frames, scenes, and textures without needing faces</span>
                  </div>
                  <select className="select-control" value="AI Video Detector" disabled aria-label="AI content model">
                    <option value="AI Video Detector">Framecheck AI ViT (Ready)</option>
                  </select>
                </div>
              ) : (
                <label className="control-row">
                  <div className="control-copy">
                    <strong>Detection model</strong>
                    <span>
                      {processingMode === "browser"
                        ? "EfficientNet-B0 runs locally on your device"
                        : "Compare all three detectors or run a single model"}
                    </span>
                  </div>
                  <select className="select-control" value={model} onChange={(e) => setModel(e.target.value)}>
                    {FACE_MODELS.map((item) => {
                      const serverOnly = processingMode === "browser" && item !== "EfficientNet-B0" && item !== "Compare all three";
                      return (
                        <option key={item} value={item} disabled={serverOnly}>
                          {serverOnly ? `${item} (Server only)` : item === "EfficientNet-B0" && processingMode === "browser" ? "EfficientNet-B0 (Ready)" : item}
                        </option>
                      );
                    })}
                  </select>
                </label>
              )}

              <label className={`checkbox-row ${!isAiDetectorPage && model === "Compare all three" ? "disabled" : ""}`}>
                <input
                  type="checkbox"
                  checked={runRobustness}
                  disabled={!isAiDetectorPage && model === "Compare all three"}
                  onChange={(e) => setRunRobustness(e.target.checked)}
                />
                <div className="control-copy">
                  <strong>Run robustness stress tests</strong>
                  <span>
                    {!isAiDetectorPage && model === "Compare all three"
                      ? "Choose a single model above (such as EfficientNet-B0) to test score stability under compression and blur."
                      : "Adds extra passes testing JPEG compression, resizing, blur, and sparser sampling."}
                  </span>
                </div>
              </label>

              <div className="privacy-box">
                <div className="privacy-header">
                  <LockKeyhole size={14} /> Privacy &amp; retention
                </div>

                <label className="control-row">
                  <div className="control-copy">
                    <strong>Processing engine</strong>
                    <span>{isAiDetectorPage ? "Where media frames are analyzed" : "Where video frames are analyzed"}</span>
                  </div>
                  <select
                    className="select-control"
                    value={processingMode}
                    onChange={(e) => {
                      const next = e.target.value as "browser" | "configured" | "local_only";
                      setProcessingMode(next);
                      if (!isAiDetectorPage && next === "browser" && model !== "EfficientNet-B0" && model !== "Compare all three") {
                        setModel("EfficientNet-B0");
                      }
                      if (next === "configured" && health?.directUploadUrl) {
                        fetch(`${health.directUploadUrl}/health`).catch(() => {});
                      }
                    }}
                  >
                    <option value="browser" disabled={!browserModelsReady}>
                      {browserModelsReady ? "In-browser AI (Private, on this device)" : "In-browser AI (Model file pending)"}
                    </option>
                    <option value="configured" disabled={!health?.remoteInferenceAvailable}>
                      {health?.remoteInferenceAvailable ? "Configured backend service" : "Hosted backend (not connected)"}
                    </option>
                    <option value="local_only" disabled={!health?.localOnlyAvailable}>
                      {health?.localOnlyAvailable ? "Local computer only" : "Local computer (unavailable)"}
                    </option>
                  </select>
                </label>

                <label className="control-row">
                  <div className="control-copy">
                    <strong>Keep in memory</strong>
                    <span>When to clear your file and report</span>
                  </div>
                  <select
                    className="select-control"
                    value={retentionPolicy}
                    onChange={(e) => setRetentionPolicy(e.target.value as RetentionPolicy)}
                  >
                    <option value="after-analysis">Clear source file right after analysis</option>
                    <option value="15-minutes">Auto-clear after 15 minutes</option>
                    <option value="tab-session">Keep until this tab closes</option>
                  </select>
                </label>

                <p className="privacy-note">
                  {processingMode === "browser"
                    ? "Files stay strictly inside your browser memory and are processed locally with WebAssembly—nothing is uploaded to a server."
                    : "Files stay in page memory only. Uploads are not stored in browser storage, and temporary copies on the inference server are removed when a scan ends."}
                </p>

                {(file || result) && (
                  <button type="button" className="danger-btn" onClick={clearSessionData}>
                    <X size={14} /> Clear upload and report now
                  </button>
                )}
              </div>
            </div>

            {capabilitiesLoaded && !inferenceReady && (
              <div className="notice-banner warning" role="status">
                <AlertCircle size={17} />
                <div>
                  <strong>Live scanning is currently offline</strong>
                  <p>
                    The browser AI weights have not been published yet and no remote server is attached. You can inspect benchmarks below.
                  </p>
                  <div className="notice-actions">
                    {!isAiDetectorPage && (
                      <button type="button" className="secondary-btn" onClick={loadSampleReport}>
                        <Play size={13} /> Load sample report
                      </button>
                    )}
                    <a className="secondary-btn" href="/evaluation">
                      View benchmarks <ArrowUpRight size={13} />
                    </a>
                  </div>
                </div>
              </div>
            )}

            <div className="action-row">
              <button
                type="button"
                className="primary-btn"
                disabled={!file || busy || !inferenceReady}
                onClick={analyze}
                title={!inferenceReady ? "Live scanning is currently offline" : !file ? "Upload a file first" : isAiDetectorPage ? "Check for AI content" : "Analyze video"}
              >
                {busy ? (
                  <>
                    <span className="spinner" /> {progressLabel || "Analyzing media…"}
                  </>
                ) : (
                  <>
                    {isAiDetectorPage ? "Check AI content" : "Analyze video"} <ArrowUpRight size={16} />
                  </>
                )}
              </button>
            </div>

            <p className="footnote">
              <Shield size={13} /> Model outputs are forensic signals, not definitive proof of authenticity.
            </p>
          </section>

          <section className="card" aria-labelledby="report-panel-heading">
            <div className="card-head">
              <h2 id="report-panel-heading">Analysis report</h2>
              {result && (
                <button type="button" className="secondary-btn" onClick={exportReport}>
                  <ArrowDownToLine size={14} /> Export JSON
                </button>
              )}
            </div>

            {!result ? (
              <div className="empty-report">
                <div className="empty-icon"><Activity size={22} /></div>
                <h3>No report yet</h3>
                <p>
                  {isAiDetectorPage
                    ? "Upload a video or photo to inspect AI synthesis probability, sampled frames, and metadata provenance."
                    : "Upload a video and run a scan to inspect frame-by-frame scores, model agreement, and activation highlights."}
                </p>
                {!inferenceReady && !isAiDetectorPage && (
                  <button type="button" className="secondary-btn" onClick={loadSampleReport}>
                    <Play size={14} /> Preview sample report
                  </button>
                )}
              </div>
            ) : (
              <div>
                {isSamplePreview && (
                  <div className="sample-banner">
                    <span>Sample walkthrough — illustrative scores to preview the layout, not a scan of your file.</span>
                    <button type="button" onClick={() => { setResult(null); setIsSamplePreview(false); }}>
                      Clear sample
                    </button>
                  </div>
                )}

                <div className={`verdict-card ${verdictTone}`}>
                  <div className="verdict-icon">
                    {result.inconclusive ? (
                      <CircleHelp size={20} />
                    ) : verdictTone === "fake" ? (
                      <Fingerprint size={20} />
                    ) : (
                      <BadgeCheck size={20} />
                    )}
                  </div>
                  <div className="verdict-copy">
                    <small>Classification</small>
                    <strong>{result.label}</strong>
                    {result.inconclusive && result.raw_label && <small>Raw model score: {result.raw_label}</small>}
                  </div>
                  <div className="verdict-score">
                    <strong>{(result.confidence * 100).toFixed(1)}%</strong>
                    <small>{result.inconclusive ? "score confidence" : "confidence"}</small>
                  </div>
                </div>

                {(activeEvidence?.activation || result.heatmap) && (
                  <div className="activation-box">
                    <img
                      src={activeEvidence?.activation || result.heatmap}
                      alt={
                        activeEvidence?.score_kind === "ai_frame_score" || isAiResult
                          ? "Sampled full frame inspected by AI-generated media detector"
                          : "Grad-CAM facial activation overlay for selected frame"
                      }
                    />
                    <div className="activation-bar">
                      <span>
                        {activeEvidence?.score_kind === "ai_frame_score" || isAiResult
                          ? "Full-frame input (AI content detector)"
                          : "Grad-CAM facial activation"}
                      </span>
                      <span>
                        {result.evidence && result.evidence.length === 1 && isAiResult
                          ? "Analyzed crop"
                          : activeEvidence
                            ? formatTimestamp(activeEvidence.timestamp)
                            : "Representative frame"}
                      </span>
                    </div>
                  </div>
                )}

                {result.evidence && result.evidence.length > 1 && (
                  <section className="subpanel" aria-label="Frame-by-frame score timeline">
                    <div className="subpanel-head">
                      <div>
                        <strong>Frame score timeline</strong>
                        <small>Click a sample below {file && !isImageFile ? "to jump the video to that timestamp" : "to inspect its score"}</small>
                      </div>
                      <span className="pill-tag">{result.evidence.length} samples</span>
                    </div>

                    <svg className="timeline-svg" viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="Frame scores over clip duration">
                      <polyline
                        points={result.evidence
                          .map((item, idx) => `${result.evidence!.length === 1 ? 500 : (idx / (result.evidence!.length - 1)) * 1000},${90 - item.score * 76}`)
                          .join(" ")}
                      />
                      {result.evidence.map((item, idx) => (
                        <circle
                          key={`${item.frame_number}-${idx}`}
                          cx={result.evidence!.length === 1 ? 500 : (idx / (result.evidence!.length - 1)) * 1000}
                          cy={90 - item.score * 76}
                          r={idx === selectedEvidenceIndex ? 6.5 : 4}
                          className={idx === selectedEvidenceIndex ? "selected" : ""}
                        />
                      ))}
                    </svg>

                    <div className="axis-row">
                      <span>{formatTimestamp(result.evidence[0].timestamp)}</span>
                      <span>
                        {result.evidence[0]?.score_kind === "temporal_influence"
                          ? "Temporal influence"
                          : result.evidence[0]?.score_kind === "ai_frame_score"
                            ? "AI generation score"
                            : "Manipulation score"}
                      </span>
                      <span>{formatTimestamp(result.evidence[result.evidence.length - 1].timestamp)}</span>
                    </div>

                    <div className="sample-strip">
                      {result.evidence.map((item, idx) => (
                        <button
                          type="button"
                          key={`${item.frame_number}-${idx}`}
                          className={`sample-btn ${idx === selectedEvidenceIndex ? "selected" : ""}`}
                          onClick={() => {
                            setSelectedEvidenceIndex(idx);
                            if (videoRef.current) videoRef.current.currentTime = item.timestamp;
                          }}
                        >
                          <time>{formatTimestamp(item.timestamp)}</time>
                          <small>{(item.score * 100).toFixed(0)}% {item.score_kind === "ai_frame_score" ? "AI" : "fake"}</small>
                        </button>
                      ))}
                    </div>
                  </section>
                )}

                {result.quality && (
                  <QualityChecks
                    quality={result.quality}
                    isAiMode={isAiResult}
                    provenanceNote={result.provenance_note}
                  />
                )}
                {result.model_comparison && result.model_comparison.length > 0 && <ModelComparisonView models={result.model_comparison} />}
                {result.robustness && <RobustnessLab robustness={result.robustness} />}

                {result.warning && <div className="inline-error">{result.warning}</div>}

                <div className="report-summary-row">
                  <div>
                    <span>{isAiResult && result.frames_analyzed === 1 ? "Media inspected" : "Frames analyzed"}</span>
                    <strong>{isAiResult && result.frames_analyzed === 1 ? "1 photo" : result.frames_analyzed}</strong>
                  </div>
                  <div>
                    <span>Model selection</span>
                    <strong>{result.model}</strong>
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>

        <section className="reference-section" aria-label="Models and coverage overview">
          <div className="card">
            <div className="card-head">
              <h2>{isAiDetectorPage ? "How AI detection works" : "Models available"}</h2>
              <span className="card-meta">
                {isAiDetectorPage ? "Full-scene generative synthesis detection" : "Spatial & temporal perspectives"}
              </span>
            </div>
            <div className="model-list">
              {isAiDetectorPage ? (
                <>
                  <div className="model-tile">
                    <div className="model-tile-head"><Sparkles size={16} /><strong>Framecheck AI ViT</strong></div>
                    <small>Custom-trained ViT-Small 384 separating AI-generated scenes and photos from real camera footage (98.0% test acc).</small>
                  </div>
                  <div className="model-tile">
                    <div className="model-tile-head"><FileVideo2 size={16} /><strong>Videos without faces</strong></div>
                    <small>Samples full 384×384 center regions across time instead of requiring human faces, catching landscapes, animals, and CGI clips.</small>
                  </div>
                  <div className="model-tile">
                    <div className="model-tile-head"><ImageIcon size={16} /><strong>Photo inspection</strong></div>
                    <small>Supports JPG, PNG, and WebP photos in both In-browser AI and the backend service using identical CLIP/ViT normalization.</small>
                  </div>
                  <div className="model-tile">
                    <div className="model-tile-head"><Shield size={16} /><strong>Metadata provenance</strong></div>
                    <small>Reads container headers and trailers for C2PA, JUMBF, IPTC TrainedAlgorithmicMedia, and generator metadata markers.</small>
                  </div>
                </>
              ) : (
                <>
                  <div className="model-tile">
                    <div className="model-tile-head"><Sparkles size={16} /><strong>EfficientNet-B0</strong></div>
                    <small>Inspects aligned face crops per frame for fine multiscale texture artifacts. Strongest benchmarked model.</small>
                  </div>
                  <div className="model-tile">
                    <div className="model-tile-head"><ScanFace size={16} /><strong>ResNet-50</strong></div>
                    <small>Independent spatial backbone checking blending seams, skin texture, and lighting mismatches.</small>
                  </div>
                  <div className="model-tile">
                    <div className="model-tile-head"><Play size={16} /><strong>3D CNN</strong></div>
                    <small>Scores 16-frame sequences together to surface unnatural motion and frame-to-frame flicker.</small>
                  </div>
                  <div className="model-tile">
                    <div className="model-tile-head"><Gauge size={16} /><strong>Combined check</strong></div>
                    <small>Runs all three face models side by side so disagreements stand out instead of hiding behind one score.</small>
                  </div>
                </>
              )}
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <h2>{isAiDetectorPage ? "Coverage scope" : "Evaluated datasets"}</h2>
              <a className="text-link" href="/evaluation">
                See benchmarks <ArrowUpRight size={14} />
              </a>
            </div>
            <div className="dataset-list">
              {(isAiDetectorPage ? AI_GENERATORS : DATASETS).map((dataset) => (
                <div className="dataset-item" key={dataset.name}>
                  <Check size={15} className="check-icon" />
                  <div>
                    <strong>{dataset.name}</strong>
                    <small>{dataset.summary}</small>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>
    </>
  );
}
