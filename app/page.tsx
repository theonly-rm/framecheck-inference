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
  LockKeyhole,
  Play,
  ScanFace,
  Shield,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { useAuth } from "./components/AuthContext";
import { SiteHeader } from "./components/SiteHeader";
import { analyzeVideoInBrowser, checkBrowserModelsReady } from "./_lib/browserInference";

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

const models = ["Compare all three", "EfficientNet-B0", "ResNet-50", "3D CNN"];
const datasets = [
  { name: "FaceForensics++", summary: "Face swaps, reenactment, and facial editing across compression levels" },
  { name: "Celeb-DF v2", summary: "High-resolution celebrity face swaps with fewer boundary artifacts" },
  { name: "DFDC", summary: "In-the-wild clips with varied lighting and camera quality" },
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
    heuristic_only: false,
    note: "Face crops met resolution and sharpness thresholds across sampled frames.",
    duration_seconds: 4.2,
    resolution: { width: 1280, height: 720 },
    estimated_bitrate_kbps: 2450,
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
    },
    {
      name: "ResNet-50",
      score: 0.81,
      threshold: 0.65,
      label: "Manipulated",
      scope: "frames",
    },
    {
      name: "3D CNN",
      score: 0.72,
      threshold: 0.68,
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
      { name: "Gaussian blur (subtle)", score: 0.71, delta: -0.18, label: "Real", decision_changed: true, threshold: 0.744 },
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
  onSwitchToAiVideo,
}: {
  quality: NonNullable<Analysis["quality"]>;
  isAiMode: boolean;
  provenanceNote?: string | null;
  onSwitchToAiVideo?: () => void;
}) {
  const missingFaces = !isAiMode && quality.checks.some((c) => c.code === "few_faces");
  return (
    <section className="subpanel" aria-label="Clip quality checks">
      <div className="subpanel-head">
        <div>
          <strong>Clip quality &amp; reliability</strong>
          <small>{quality.note}</small>
        </div>
        <span className={`pill-tag ${quality.checks.length || quality.possible_distribution_shift ? "warn" : ""}`}>
          {quality.possible_distribution_shift ? "Possible shift" : quality.checks.length === 0 ? "Clear" : `${quality.checks.length} warning${quality.checks.length === 1 ? "" : "s"}`}
        </span>
      </div>

      <div className="facts-row">
        <span>{quality.duration_seconds.toFixed(1)}s</span>
        <span>{quality.resolution.width}×{quality.resolution.height}</span>
        <span>~{Math.round(quality.estimated_bitrate_kbps)} kb/s</span>
        {isAiMode ? (
          <span>{quality.sampled_frames} full scenes analyzed</span>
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

      {missingFaces && onSwitchToAiVideo && (
        <div className="notice-actions" style={{ marginTop: 10 }}>
          <button type="button" className="secondary-btn" onClick={onSwitchToAiVideo}>
            <Sparkles size={13} /> Scan as AI-generated video (no face needed)
          </button>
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

export default function Home() {
  const { user } = useAuth();
  const [file, setFile] = useState<File | null>(null);
  const [scanFocus, setScanFocus] = useState<"face_deepfake" | "ai_video">("face_deepfake");
  const [lastFaceModel, setLastFaceModel] = useState("EfficientNet-B0");
  const [model, setModel] = useState("EfficientNet-B0");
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
        setModel("EfficientNet-B0");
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
  }, []);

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
    if (!candidate.type.startsWith("video/")) {
      setError("Please select a valid video file (MP4, MOV, or AVI).");
      return;
    }
    if (candidate.size > 500 * 1024 * 1024) {
      setError("Video must be smaller than 500 MB.");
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
    setBusy(true);
    setProgressLabel("");
    setError("");
    setResult(null);
    setIsSamplePreview(false);
    try {
      if (processingMode === "browser") {
        const payload = await analyzeVideoInBrowser(file, {
          robustness: runRobustness,
          modelChoice: model,
          onProgress: setProgressLabel,
        });
        setResult(payload);
        setSelectedEvidenceIndex(payload.selected_evidence_index ?? 0);
        return;
      }

      const data = new FormData();
      data.append("video", file);
      data.append("model", model);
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
      <SiteHeader active="analyze" />
      <main className="page-main">
        <div className="page-intro">
          <div>
            <h1>Check a video for AI generation or face manipulation</h1>
            <p>
              Detect full-scene AI-generated videos (Sora, Veo, Runway, Kling) or inspect face crops for deepfake manipulation across spatial and temporal models.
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
              <h2 id="upload-panel-heading">Upload video &amp; settings</h2>
              <span className="card-meta">MP4, MOV, AVI up to 500 MB</span>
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
                <input ref={inputRef} type="file" accept="video/*" hidden onChange={(e) => choose(e.target.files?.[0])} />
                <div className="upload-badge"><Upload size={19} /></div>
                <strong>Drop a video here</strong>
                <span>or <u>browse from your device</u></span>
                <small>
                  <LockKeyhole size={12} />{" "}
                  {processingMode === "browser"
                    ? "Analyzed privately in your browser — your video never leaves this device"
                    : "Stays in temporary memory and is not saved to your browser"}
                </small>
              </div>
            ) : (
              <div className="video-preview-card">
                <video ref={videoRef} src={preview} controls />
                <div className="video-meta-bar">
                  <FileVideo2 size={18} />
                  <div className="video-meta-text">
                    <strong>{file.name}</strong>
                    <small>{(file.size / 1024 / 1024).toFixed(1)} MB ready</small>
                  </div>
                  <button type="button" className="icon-btn" aria-label="Remove video" onClick={clearSessionData}>
                    <X size={16} />
                  </button>
                </div>
              </div>
            )}

            {error && <div className="inline-error">{error}</div>}

            <div className="controls-stack">
              <div className="scan-mode-tabs" role="tablist" aria-label="Detection focus">
                <button
                  type="button"
                  role="tab"
                  aria-selected={scanFocus === "face_deepfake"}
                  className={`scan-mode-tab ${scanFocus === "face_deepfake" ? "active" : ""}`}
                  onClick={() => {
                    setScanFocus("face_deepfake");
                    setModel(lastFaceModel);
                  }}
                >
                  <ScanFace size={15} /> Face manipulation
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={scanFocus === "ai_video"}
                  className={`scan-mode-tab ${scanFocus === "ai_video" ? "active" : ""}`}
                  onClick={() => {
                    if (model !== "AI Video Detector") setLastFaceModel(model);
                    setScanFocus("ai_video");
                    setModel("AI Video Detector");
                  }}
                >
                  <Sparkles size={15} /> AI-generated video
                </button>
              </div>

              {scanFocus === "ai_video" ? (
                <div className="control-row">
                  <div className="control-copy">
                    <strong>AI video detector</strong>
                    <span>Full-frame CommunityForensics ViT (works with or without faces; checks scenes, textures, and synthesis artifacts)</span>
                  </div>
                  <select className="select-control" value="AI Video Detector" disabled aria-label="AI video model">
                    <option value="AI Video Detector">CommunityForensics ViT (Ready)</option>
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
                  <select
                    className="select-control"
                    value={model}
                    onChange={(e) => {
                      setModel(e.target.value);
                      setLastFaceModel(e.target.value);
                    }}
                  >
                    {models.map((item) => {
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

              <label className={`checkbox-row ${model === "Compare all three" ? "disabled" : ""}`}>
                <input
                  type="checkbox"
                  checked={runRobustness}
                  disabled={model === "Compare all three"}
                  onChange={(e) => setRunRobustness(e.target.checked)}
                />
                <div className="control-copy">
                  <strong>Run robustness stress tests</strong>
                  <span>
                    {model === "Compare all three"
                      ? "Choose a single model above (such as EfficientNet-B0) to test score stability under compression and blur."
                      : "Adds four extra passes testing JPEG compression, resizing, blur, and fewer frames."}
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
                    <span>Where video frames are analyzed</span>
                  </div>
                  <select
                    className="select-control"
                    value={processingMode}
                    onChange={(e) => {
                      const next = e.target.value as "browser" | "configured" | "local_only";
                      setProcessingMode(next);
                      if (next === "browser" && scanFocus === "face_deepfake" && model !== "EfficientNet-B0" && model !== "Compare all three") {
                        setModel("EfficientNet-B0");
                        setLastFaceModel("EfficientNet-B0");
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
                    <option value="after-analysis">Clear source video right after analysis</option>
                    <option value="15-minutes">Auto-clear after 15 minutes</option>
                    <option value="tab-session">Keep until this tab closes</option>
                  </select>
                </label>

                <p className="privacy-note">
                  {processingMode === "browser"
                    ? "Videos stay strictly inside your browser memory and are processed locally with WebAssembly—nothing is uploaded to a server."
                    : "Videos stay in page memory only. Uploaded files are not stored in browser storage, and temporary copies on the inference server are removed when a scan ends."}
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
                    The browser AI weights have not been published yet and no remote server is attached. You can load a sample report or inspect benchmarks below.
                  </p>
                  <div className="notice-actions">
                    <button type="button" className="secondary-btn" onClick={loadSampleReport}>
                      <Play size={13} /> Load sample report
                    </button>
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
                title={!inferenceReady ? "Live scanning is currently offline" : !file ? "Upload a video first" : "Analyze video"}
              >
                {busy ? (
                  <>
                    <span className="spinner" /> {progressLabel || "Analyzing frames…"}
                  </>
                ) : (
                  <>
                    Analyze video <ArrowUpRight size={16} />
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
                  Upload a video and run a scan to inspect frame-by-frame scores, model agreement, and activation highlights.
                </p>
                {!inferenceReady && (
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
                          ? "Sampled full frame inspected by AI-generated video detector"
                          : "Grad-CAM facial activation overlay for selected frame"
                      }
                    />
                    <div className="activation-bar">
                      <span>
                        {activeEvidence?.score_kind === "ai_frame_score" || isAiResult
                          ? "Full-frame input (AI video detector)"
                          : "Grad-CAM facial activation"}
                      </span>
                      <span>{activeEvidence ? formatTimestamp(activeEvidence.timestamp) : "Representative frame"}</span>
                    </div>
                  </div>
                )}

                {result.evidence && result.evidence.length > 0 && (
                  <section className="subpanel" aria-label="Frame-by-frame score timeline">
                    <div className="subpanel-head">
                      <div>
                        <strong>Frame score timeline</strong>
                        <small>Click a sample below {file ? "to jump the video to that timestamp" : "to inspect its score"}</small>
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
                    onSwitchToAiVideo={() => {
                      if (model !== "AI Video Detector") setLastFaceModel(model);
                      setScanFocus("ai_video");
                      setModel("AI Video Detector");
                      setError("");
                    }}
                  />
                )}
                {result.model_comparison && result.model_comparison.length > 0 && <ModelComparisonView models={result.model_comparison} />}
                {result.robustness && <RobustnessLab robustness={result.robustness} />}

                {result.warning && <div className="inline-error">{result.warning}</div>}

                <div className="report-summary-row">
                  <div>
                    <span>Frames analyzed</span>
                    <strong>{result.frames_analyzed}</strong>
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

        <section className="reference-section" aria-label="Models and datasets overview">
          <div className="card">
            <div className="card-head">
              <h2>Models available</h2>
              <span className="card-meta">Spatial &amp; temporal perspectives</span>
            </div>
            <div className="model-list">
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
              <div className="model-tile">
                <div className="model-tile-head"><Sparkles size={16} /><strong>CommunityForensics ViT</strong></div>
                <small>Full-frame AI-generated video detector trained across 4,803 generative models (works with or without faces).</small>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <h2>Benchmarked datasets</h2>
              <a className="text-link-btn" href="/evaluation">Open benchmarks <ArrowUpRight size={13} /></a>
            </div>
            <div className="dataset-stack">
              {datasets.map((item) => (
                <div className="dataset-item" key={item.name}>
                  <div>
                    <strong>{item.name}</strong>
                    <small>{item.summary}</small>
                  </div>
                  <Check size={16} color="#1b4d38" />
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <span>Framecheck — Video authenticity research tool</span>
        <span>Confidence scores are estimates and should be paired with source verification.</span>
      </footer>
    </>
  );
}
