export type BrowserModelMeta = {
  architecture: string;
  name: string;
  input_size: number;
  mean: [number, number, number];
  std: [number, number, number];
  threshold: number;
  cam_weights: number[];
  baseline_accuracy?: number;
  baseline_auc?: number;
  baseline_run?: string;
};

export type BrowserModelStatus = {
  ready: boolean;
  meta: BrowserModelMeta | null;
  missing: string[];
};

export type BrowserAnalysisResult = {
  label: string;
  raw_label: string;
  inconclusive: boolean;
  confidence: number;
  fake_score: number;
  decision_threshold: number;
  frames_analyzed: number;
  model: string;
  heatmap?: string;
  evidence: {
    frame_number: number;
    timestamp: number;
    score: number;
    activation?: string | null;
    score_kind: "frame_score" | "ai_frame_score";
  }[];
  selected_evidence_index: number;
  model_comparison:
    | {
        name: string;
        score: number;
        threshold: number;
        label: string;
        scope: "frames";
        frame_scores: number[];
        baseline_accuracy?: number | null;
        baseline_auc?: number | null;
        baseline_run?: string | null;
      }[]
    | null;
  quality: {
    status: string;
    possible_distribution_shift: boolean;
    heuristic_only: boolean;
    note: string;
    duration_seconds: number;
    resolution: { width: number; height: number };
    estimated_bitrate_kbps: number;
    usable_faces: number;
    sampled_frames: number;
    checks: {
      code: string;
      severity: "warning" | "severe";
      title: string;
      detail: string;
    }[];
    inconclusive_reasons: string[];
  };
  robustness: {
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

type OrtTensor = {
  data: Float32Array;
  dims: readonly number[];
};

type OrtSession = {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
};

type OrtGlobal = {
  env: {
    wasm: {
      wasmPaths: string;
      numThreads: number;
    };
  };
  Tensor: new (type: "float32", data: Float32Array, dims: number[]) => OrtTensor;
  InferenceSession: {
    create(path: string, options?: { executionProviders?: string[] }): Promise<OrtSession>;
  };
};

declare global {
  interface Window {
    ort?: OrtGlobal;
  }
}

const ORT_VERSION = "1.20.1";
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const EFFICIENTNET_URL = "/models/efficientnet_b0.onnx";
const EFFICIENTNET_META_URL = "/models/efficientnet_b0.meta.json";
const YUNET_URL = "/models/face_detection_yunet_2023mar.onnx";
const AI_VIDEO_LOCAL_URL = "/models/ai_video_vit.onnx";
const AI_VIDEO_META_URL = "/models/ai_video_vit.meta.json";
const AI_VIDEO_HF_URL =
  "https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model_uint8.onnx";

const DEFAULT_AI_VIDEO_META: BrowserModelMeta = {
  architecture: "ai_video_vit",
  name: "CommunityForensics ViT",
  input_size: 384,
  mean: [0.48145466, 0.4578275, 0.40821073],
  std: [0.26862954, 0.26130258, 0.27577711],
  threshold: 0.5,
  cam_weights: [],
  baseline_run: "CVPR 2025 Community Forensics (4,803 generative models)",
};

let ortPromise: Promise<OrtGlobal> | null = null;
let yunetPromise: Promise<OrtSession> | null = null;
let classifierPromise: Promise<OrtSession> | null = null;
let aiVideoSessionPromise: Promise<OrtSession> | null = null;
let cachedStatus: BrowserModelStatus | null = null;

function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, 0));
}

async function assetExists(url: string): Promise<boolean> {
  try {
    const response = await fetch(url, { method: "HEAD", cache: "no-store" });
    return response.ok;
  } catch {
    return false;
  }
}

export async function checkBrowserModelsReady(forceRefresh = false): Promise<BrowserModelStatus> {
  if (cachedStatus && !forceRefresh) return cachedStatus;

  const missing: string[] = [];
  let meta: BrowserModelMeta | null = null;

  try {
    const metaResp = await fetch(EFFICIENTNET_META_URL, { cache: "no-store" });
    if (metaResp.ok) {
      meta = (await metaResp.json()) as BrowserModelMeta;
    } else {
      missing.push(EFFICIENTNET_META_URL);
    }
  } catch {
    missing.push(EFFICIENTNET_META_URL);
  }

  const [hasClassifier, hasYunet] = await Promise.all([
    assetExists(EFFICIENTNET_URL),
    assetExists(YUNET_URL),
  ]);
  if (!hasClassifier) missing.push(EFFICIENTNET_URL);
  if (!hasYunet) missing.push(YUNET_URL);

  cachedStatus = {
    ready: Boolean(meta) && hasClassifier && hasYunet,
    meta,
    missing,
  };
  return cachedStatus;
}

async function loadOrt(): Promise<OrtGlobal> {
  if (typeof window === "undefined") {
    throw new Error("In-browser inference can run only in a browser tab.");
  }
  if (window.ort) return window.ort;
  if (!ortPromise) {
    ortPromise = new Promise<OrtGlobal>((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `${ORT_CDN_BASE}ort.min.js`;
      script.async = true;
      script.onload = () => {
        if (!window.ort) {
          ortPromise = null;
          reject(new Error("ONNX Runtime failed to initialize."));
          return;
        }
        window.ort.env.wasm.wasmPaths = ORT_CDN_BASE;
        window.ort.env.wasm.numThreads = 1;
        resolve(window.ort);
      };
      script.onerror = () => {
        ortPromise = null;
        reject(new Error("Could not load ONNX Runtime WebAssembly runtime."));
      };
      document.head.appendChild(script);
    });
  }
  return ortPromise;
}

async function getSessions(ort: OrtGlobal): Promise<{ yunet: OrtSession; classifier: OrtSession }> {
  if (!yunetPromise) {
    yunetPromise = ort.InferenceSession.create(YUNET_URL, { executionProviders: ["wasm"] }).catch((err) => {
      yunetPromise = null;
      throw err;
    });
  }
  if (!classifierPromise) {
    classifierPromise = ort.InferenceSession.create(EFFICIENTNET_URL, { executionProviders: ["wasm"] }).catch((err) => {
      classifierPromise = null;
      throw err;
    });
  }
  const [yunet, classifier] = await Promise.all([yunetPromise, classifierPromise]);
  return { yunet, classifier };
}

async function getAiVideoMeta(): Promise<BrowserModelMeta & { resize_short_edge?: number }> {
  try {
    const resp = await fetch(AI_VIDEO_META_URL, { cache: "no-store" });
    if (resp.ok) {
      return (await resp.json()) as BrowserModelMeta & { resize_short_edge?: number };
    }
  } catch {
    // Fall back to embedded CommunityForensics ViT metadata.
  }
  return { ...DEFAULT_AI_VIDEO_META, resize_short_edge: 440 };
}

async function getAiVideoSession(ort: OrtGlobal): Promise<OrtSession> {
  if (!aiVideoSessionPromise) {
    aiVideoSessionPromise = ort.InferenceSession.create(AI_VIDEO_LOCAL_URL, { executionProviders: ["wasm"] }).catch(
      async () => {
        try {
          return await ort.InferenceSession.create(AI_VIDEO_HF_URL, { executionProviders: ["wasm"] });
        } catch (err) {
          aiVideoSessionPromise = null;
          throw err;
        }
      }
    );
  }
  return aiVideoSessionPromise;
}

type FaceDetection = {
  x: number;
  y: number;
  w: number;
  h: number;
  leftEye: [number, number];
  rightEye: [number, number];
  score: number;
};

function computeIou(a: FaceDetection, b: FaceDetection): number {
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w);
  const y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  if (inter <= 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function nms(detections: FaceDetection[], iouThreshold = 0.3): FaceDetection[] {
  const sorted = [...detections].sort((a, b) => b.score - a.score);
  const kept: FaceDetection[] = [];
  for (const det of sorted) {
    if (kept.every((existing) => computeIou(det, existing) < iouThreshold)) {
      kept.push(det);
    }
  }
  return kept;
}

function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function decodeYunetOutputs(
  outputs: Record<string, OrtTensor>,
  padW: number,
  padH: number,
  scale: number,
  scoreThreshold = 0.7
): FaceDetection[] {
  const candidates: FaceDetection[] = [];
  const strides = [8, 16, 32] as const;

  for (const stride of strides) {
    const clsTensor = outputs[`cls_${stride}`];
    const objTensor = outputs[`obj_${stride}`];
    const bboxTensor = outputs[`bbox_${stride}`];
    const kpsTensor = outputs[`kps_${stride}`];
    if (!clsTensor || !objTensor || !bboxTensor || !kpsTensor) continue;

    const cols = padW / stride;
    const rows = padH / stride;
    const cls = clsTensor.data;
    const obj = objTensor.data;
    const bbox = bboxTensor.data;
    const kps = kpsTensor.data;

    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const idx = r * cols + c;
        const score = Math.sqrt(clamp01(cls[idx]) * clamp01(obj[idx]));
        if (score < scoreThreshold) continue;

        const cx = (c + bbox[idx * 4 + 0]) * stride;
        const cy = (r + bbox[idx * 4 + 1]) * stride;
        const bw = Math.exp(bbox[idx * 4 + 2]) * stride;
        const bh = Math.exp(bbox[idx * 4 + 3]) * stride;
        const x = (cx - bw / 2) / scale;
        const y = (cy - bh / 2) / scale;
        const w = bw / scale;
        const h = bh / scale;

        let eye0x = ((kps[idx * 10 + 0] + c) * stride) / scale;
        let eye0y = ((kps[idx * 10 + 1] + r) * stride) / scale;
        let eye1x = ((kps[idx * 10 + 2] + c) * stride) / scale;
        let eye1y = ((kps[idx * 10 + 3] + r) * stride) / scale;
        if (eye0x > eye1x) {
          [eye0x, eye1x] = [eye1x, eye0x];
          [eye0y, eye1y] = [eye1y, eye0y];
        }

        candidates.push({
          x,
          y,
          w,
          h,
          leftEye: [eye0x, eye0y],
          rightEye: [eye1x, eye1y],
          score,
        });
      }
    }
  }

  return nms(candidates, 0.3);
}

function makeCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

async function detectAlignedFaceCrop(
  frameCanvas: HTMLCanvasElement,
  yunet: OrtSession,
  ort: OrtGlobal,
  targetSize = 224,
  margin = 0.12
): Promise<{ canvas: HTMLCanvasElement; detected: boolean }> {
  const width = frameCanvas.width;
  const height = frameCanvas.height;
  // face_detection_yunet_2023mar.onnx expects a fixed [1, 3, 640, 640] BGR tensor.
  const padW = 640;
  const padH = 640;
  const scale = Math.min(padW / width, padH / height);
  const smallW = Math.max(1, Math.round(width * scale));
  const smallH = Math.max(1, Math.round(height * scale));

  const detCanvas = makeCanvas(padW, padH);
  const detCtx = detCanvas.getContext("2d", { willReadFrequently: true });
  if (!detCtx) throw new Error("Canvas 2D context unavailable.");
  detCtx.fillStyle = "#000";
  detCtx.fillRect(0, 0, padW, padH);
  detCtx.drawImage(frameCanvas, 0, 0, smallW, smallH);
  const pixels = detCtx.getImageData(0, 0, padW, padH).data;

  const planeSize = padW * padH;
  const inputData = new Float32Array(3 * planeSize);
  for (let y = 0; y < smallH; y += 1) {
    for (let x = 0; x < smallW; x += 1) {
      const idx = y * padW + x;
      const px = idx * 4;
      inputData[idx] = pixels[px + 2]; // B
      inputData[planeSize + idx] = pixels[px + 1]; // G
      inputData[planeSize * 2 + idx] = pixels[px]; // R
    }
  }

  const inputName = yunet.inputNames[0];
  const outputs = await yunet.run({
    [inputName]: new ort.Tensor("float32", inputData, [1, 3, padH, padW]),
  });
  const faces = decodeYunetOutputs(outputs, padW, padH, scale, 0.7);

  const outCanvas = makeCanvas(targetSize, targetSize);
  const outCtx = outCanvas.getContext("2d", { willReadFrequently: true });
  if (!outCtx) throw new Error("Canvas 2D context unavailable.");

  if (faces.length === 0) {
    const side = Math.min(width, height);
    const sx = (width - side) / 2;
    const sy = (height - side) / 2;
    outCtx.drawImage(frameCanvas, sx, sy, side, side, 0, 0, targetSize, targetSize);
    return { canvas: outCanvas, detected: false };
  }

  const best = faces.reduce((prev, cur) =>
    cur.w * cur.h * cur.score > prev.w * prev.h * prev.score ? cur : prev
  );
  const pad = margin * Math.max(best.w, best.h);
  const x0 = Math.max(0, Math.floor(best.x - pad));
  const y0 = Math.max(0, Math.floor(best.y - pad));
  const x1 = Math.min(width, Math.ceil(best.x + best.w + pad));
  const y1 = Math.min(height, Math.ceil(best.y + best.h + pad));
  const cw = Math.max(1, x1 - x0);
  const ch = Math.max(1, y1 - y0);

  const angle = Math.atan2(
    best.rightEye[1] - best.leftEye[1],
    best.rightEye[0] - best.leftEye[0]
  );

  // Align and scale directly from the full frame so rotated corners pull real image context.
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  outCtx.save();
  outCtx.translate(targetSize / 2, targetSize / 2);
  outCtx.scale(targetSize / cw, targetSize / ch);
  outCtx.rotate(-angle);
  outCtx.translate(-cx, -cy);
  outCtx.drawImage(frameCanvas, 0, 0);
  outCtx.restore();
  return { canvas: outCanvas, detected: true };
}

function laplacianVariance(canvas: HTMLCanvasElement): number {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return 0;
  const { width, height, data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i += 1) {
    const p = i * 4;
    gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += 1) {
    const row = y * width;
    for (let x = 1; x < width - 1; x += 1) {
      const i = row + x;
      const lap = gray[i - width] + gray[i + width] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      sum += lap;
      sumSq += lap * lap;
      count += 1;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return sumSq / count - mean * mean;
}

function imageDataToTensorData(
  imageData: ImageData,
  mean: [number, number, number],
  std: [number, number, number]
): Float32Array {
  const { width, height, data } = imageData;
  const planeSize = width * height;
  const tensor = new Float32Array(3 * planeSize);
  for (let i = 0; i < planeSize; i += 1) {
    const p = i * 4;
    tensor[i] = (data[p] / 255 - mean[0]) / std[0];
    tensor[planeSize + i] = (data[p + 1] / 255 - mean[1]) / std[1];
    tensor[planeSize * 2 + i] = (data[p + 2] / 255 - mean[2]) / std[2];
  }
  return tensor;
}

function turboColor(t: number): [number, number, number] {
  const x = clamp01(t);
  const r = clamp01(
    0.13572138 +
      x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
  );
  const g = clamp01(
    0.09140261 +
      x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
  );
  const b = clamp01(
    0.1066733 +
      x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
  );
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

function buildCamOverlay(
  cropCanvas: HTMLCanvasElement,
  features: Float32Array,
  featDims: readonly number[],
  camWeights: number[]
): string | null {
  const channels = featDims[1] ?? 1280;
  const fh = featDims[2] ?? 7;
  const fw = featDims[3] ?? 7;
  const spatial = fh * fw;
  const grid = new Float32Array(spatial);

  for (let i = 0; i < spatial; i += 1) {
    let val = 0;
    for (let c = 0; c < channels; c += 1) {
      val += (camWeights[c] ?? 0) * features[c * spatial + i];
    }
    grid[i] = val > 0 ? val : 0;
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < spatial; i += 1) {
    if (grid[i] < minVal) minVal = grid[i];
    if (grid[i] > maxVal) maxVal = grid[i];
  }
  const range = maxVal - minVal + 1e-8;

  const size = cropCanvas.width;
  const overlay = makeCanvas(size, size);
  const ctx = overlay.getContext("2d", { willReadFrequently: true });
  const srcCtx = cropCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx || !srcCtx) return null;

  const srcData = srcCtx.getImageData(0, 0, size, size).data;
  const outImage = ctx.createImageData(size, size);
  const out = outImage.data;

  // Bilinearly upsample 7x7 CAM to crop resolution and blend with the face crop.
  for (let y = 0; y < size; y += 1) {
    const gy = ((y + 0.5) * fh) / size - 0.5;
    const y0 = Math.max(0, Math.min(fh - 1, Math.floor(gy)));
    const y1 = Math.max(0, Math.min(fh - 1, y0 + 1));
    const wy = Math.max(0, Math.min(1, gy - y0));
    for (let x = 0; x < size; x += 1) {
      const gx = ((x + 0.5) * fw) / size - 0.5;
      const x0 = Math.max(0, Math.min(fw - 1, Math.floor(gx)));
      const x1 = Math.max(0, Math.min(fw - 1, x0 + 1));
      const wx = Math.max(0, Math.min(1, gx - x0));

      const top = grid[y0 * fw + x0] * (1 - wx) + grid[y0 * fw + x1] * wx;
      const bot = grid[y1 * fw + x0] * (1 - wx) + grid[y1 * fw + x1] * wx;
      const raw = top * (1 - wy) + bot * wy;
      const norm = (raw - minVal) / range;
      const [cr, cg, cb] = turboColor(norm);

      const p = (y * size + x) * 4;
      out[p] = Math.round(srcData[p] * 0.58 + cr * 0.42);
      out[p + 1] = Math.round(srcData[p + 1] * 0.58 + cg * 0.42);
      out[p + 2] = Math.round(srcData[p + 2] * 0.58 + cb * 0.42);
      out[p + 3] = 255;
    }
  }

  ctx.putImageData(outImage, 0, 0);
  return overlay.toDataURL("image/jpeg", 0.78);
}

async function scoreCrop(
  cropCanvas: HTMLCanvasElement,
  classifier: OrtSession,
  ort: OrtGlobal,
  meta: BrowserModelMeta,
  withCam: boolean
): Promise<{ prob: number; activation: string | null }> {
  const ctx = cropCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  const size = meta.input_size || 224;
  const img = ctx.getImageData(0, 0, size, size);
  const inputData = imageDataToTensorData(img, meta.mean, meta.std);

  const inputName = classifier.inputNames[0];
  const outputs = await classifier.run({
    [inputName]: new ort.Tensor("float32", inputData, [1, 3, size, size]),
  });

  const logitsTensor = outputs.logits ?? outputs[classifier.outputNames[0]];
  const l0 = logitsTensor.data[0];
  const l1 = logitsTensor.data[1];
  const maxLogit = Math.max(l0, l1);
  const e0 = Math.exp(l0 - maxLogit);
  const e1 = Math.exp(l1 - maxLogit);
  const prob = e1 / (e0 + e1);

  let activation: string | null = null;
  if (withCam) {
    const featTensor = outputs.features ?? outputs[classifier.outputNames[1]];
    if (featTensor) {
      activation = buildCamOverlay(cropCanvas, featTensor.data, featTensor.dims, meta.cam_weights);
    }
  }
  return { prob, activation };
}

const AI_PROVENANCE_PATTERNS: [RegExp, string][] = [
  [/\bc2pa\b/, "C2PA Content Credentials box detected"],
  [/jumbc2pa/, "JUMBF C2PA provenance container detected"],
  [/\b(?:openai\s+)?sora\b/, "Sora metadata reference found"],
  [/\bopenai\b/, "OpenAI metadata tag found"],
  [/\brunway(?:ml|\s+gen[- ]?\d)?\b/, "Runway metadata tag found"],
  [/\bkling(?:\s*ai|ai\.com)?\b/, "Kling metadata tag found"],
  [/\bluma(?:\s*labs|\s*dream\s*machine)\b/, "Luma Dream Machine metadata tag found"],
  [/\bpika\.art\b/, "Pika metadata tag found"],
  [/\bhailuo\b/, "Hailuo metadata tag found"],
  [/\bminimax\b/, "MiniMax metadata tag found"],
  [/\b(?:google\s+)?veo[- ]?[23]?\b/, "Veo metadata tag found"],
  [/\bgoogle deepmind\b/, "Google DeepMind metadata tag found"],
  [/\bsynthid\b/, "SynthID metadata reference found"],
  [/\bcomfyui\b/, "ComfyUI metadata tag found"],
  [/\bstable diffusion\b/, "Stable Diffusion metadata tag found"],
  [/\bmidjourney\b/, "Midjourney metadata tag found"],
  [/\bmade with ai\b/, "AI generation metadata flag found"],
  [/trainedalgorithmicmedia/, "IPTC TrainedAlgorithmicMedia tag found"],
];

async function scanBrowserContainerProvenance(file: File): Promise<string | null> {
  try {
    const chunk = 262_144;
    const headBuf = await file.slice(0, chunk).arrayBuffer();
    const tailBuf = file.size > chunk ? await file.slice(Math.max(0, file.size - chunk), file.size).arrayBuffer() : new ArrayBuffer(0);
    const decoder = new TextDecoder("latin1");
    const combined = `${decoder.decode(headBuf)}\n${decoder.decode(tailBuf)}`.toLowerCase();
    const hits = new Set<string>();
    for (const [pattern, label] of AI_PROVENANCE_PATTERNS) {
      if (pattern.test(combined)) hits.add(label);
    }
    return hits.size > 0 ? Array.from(hits).join("; ") : null;
  } catch {
    return null;
  }
}

function prepareAiVideoCrop(frameCanvas: HTMLCanvasElement, shortEdge = 440, cropSize = 384): HTMLCanvasElement {
  const w = frameCanvas.width;
  const h = frameCanvas.height;
  const scale = shortEdge / Math.max(1, Math.min(w, h));
  const nw = Math.max(cropSize, Math.round(w * scale));
  const nh = Math.max(cropSize, Math.round(h * scale));
  const scaled = makeCanvas(nw, nh);
  const sCtx = scaled.getContext("2d", { willReadFrequently: true });
  const cropped = makeCanvas(cropSize, cropSize);
  const cCtx = cropped.getContext("2d", { willReadFrequently: true });
  if (!sCtx || !cCtx) return cropped;
  sCtx.imageSmoothingEnabled = true;
  sCtx.imageSmoothingQuality = "high";
  sCtx.drawImage(frameCanvas, 0, 0, nw, nh);
  const left = Math.max(0, Math.floor((nw - cropSize) / 2));
  const top = Math.max(0, Math.floor((nh - cropSize) / 2));
  cCtx.drawImage(scaled, left, top, cropSize, cropSize, 0, 0, cropSize, cropSize);
  return cropped;
}

async function scoreAiVideoCrop(
  cropCanvas: HTMLCanvasElement,
  session: OrtSession,
  ort: OrtGlobal,
  meta: BrowserModelMeta,
  withPreview: boolean
): Promise<{ prob: number; activation: string | null }> {
  const ctx = cropCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  const size = meta.input_size || 384;
  const img = ctx.getImageData(0, 0, size, size);
  const inputData = imageDataToTensorData(img, meta.mean, meta.std);
  const inputName = session.inputNames[0];
  const outputs = await session.run({
    [inputName]: new ort.Tensor("float32", inputData, [1, 3, size, size]),
  });
  const logitsTensor = outputs.logits ?? outputs[session.outputNames[0]];
  const logit = Math.max(-40, Math.min(40, logitsTensor.data[0]));
  const prob = 1 / (1 + Math.exp(-logit));
  const activation = withPreview ? cropCanvas.toDataURL("image/jpeg", 0.78) : null;
  return { prob, activation };
}

async function reencodeJpegCanvas(source: HTMLCanvasElement, quality: number): Promise<HTMLCanvasElement> {
  const dataUrl = source.toDataURL("image/jpeg", quality);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const copy = makeCanvas(source.width, source.height);
      const ctx = copy.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        reject(new Error("Canvas context unavailable."));
        return;
      }
      ctx.drawImage(img, 0, 0, source.width, source.height);
      resolve(copy);
    };
    img.onerror = () => reject(new Error("JPEG transform failed."));
    img.src = dataUrl;
  });
}

function resizeBounceCanvas(source: HTMLCanvasElement, midSize = 112): HTMLCanvasElement {
  const small = makeCanvas(midSize, midSize);
  const sCtx = small.getContext("2d");
  const out = makeCanvas(source.width, source.height);
  const oCtx = out.getContext("2d", { willReadFrequently: true });
  if (!sCtx || !oCtx) return source;
  sCtx.drawImage(source, 0, 0, midSize, midSize);
  oCtx.drawImage(small, 0, 0, source.width, source.height);
  return out;
}

function blurCanvas(source: HTMLCanvasElement, radiusPx = 1.6): HTMLCanvasElement {
  const out = makeCanvas(source.width, source.height);
  const ctx = out.getContext("2d", { willReadFrequently: true });
  if (!ctx) return source;
  ctx.filter = `blur(${radiusPx}px)`;
  ctx.drawImage(source, 0, 0);
  ctx.filter = "none";
  return out;
}

function seekVideo(video: HTMLVideoElement, timestamp: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      video.onseeked = null;
      reject(new Error("Timed out decoding video frame."));
    }, 8000);
    video.onseeked = () => {
      window.clearTimeout(timer);
      video.onseeked = null;
      resolve();
    };
    video.currentTime = timestamp;
  });
}

function loadVideoElement(url: string): Promise<HTMLVideoElement> {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.preload = "auto";
    video.muted = true;
    video.playsInline = true;
    const timer = window.setTimeout(() => {
      reject(new Error("Timed out loading video metadata."));
    }, 15000);
    video.onloadeddata = () => {
      window.clearTimeout(timer);
      resolve(video);
    };
    video.onerror = () => {
      window.clearTimeout(timer);
      reject(new Error("Could not decode this video format in the browser. Try an H.264 MP4 clip."));
    };
    video.src = url;
  });
}

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode this image format in the browser. Try JPG, PNG, or WebP."));
    img.src = url;
  });
}

function buildQualitySummary(
  fileSizeBytes: number,
  duration: number,
  width: number,
  height: number,
  sampledFrames: number,
  detectedFaces: number,
  blurScores: number[],
  score: number,
  threshold: number,
  robustness: BrowserAnalysisResult["robustness"],
  aiMode = false,
  isImage = false
): BrowserAnalysisResult["quality"] {
  const bitrateKbps = !isImage && duration > 0 ? (fileSizeBytes * 8) / 1000 / duration : 0;
  const checks: BrowserAnalysisResult["quality"]["checks"] = [];
  const addCheck = (code: string, severity: "warning" | "severe", title: string, detail: string) => {
    checks.push({ code, severity, title, detail });
  };

  if (!isImage) {
    if (duration < 1.5) {
      addCheck("short_clip", "severe", "Clip is very short", `Decoded duration is ${duration.toFixed(2)} seconds; temporal evidence may be insufficient.`);
    } else if (duration < 3) {
      addCheck("short_clip", "warning", "Short clip", `Clip duration is ${duration.toFixed(2)} seconds.`);
    }
  }

  const minSide = Math.min(width, height);
  if (minSide < 160) {
    addCheck("low_resolution", "severe", "Very low resolution", `Media dimensions are ${width}×${height}.`);
  } else if (minSide < 320) {
    addCheck("low_resolution", "warning", "Low resolution", `Media dimensions are ${width}×${height}; subtle synthesis artifacts may be lost.`);
  }

  if (!isImage) {
    if (bitrateKbps > 0 && bitrateKbps < 90) {
      addCheck("compression", "severe", "Likely heavy compression", `Estimated bitrate is ${Math.round(bitrateKbps)} kb/s; this is a rough file-size proxy.`);
    } else if (bitrateKbps >= 90 && bitrateKbps < 220) {
      addCheck("compression", "warning", "Possible heavy compression", `Estimated bitrate is ${Math.round(bitrateKbps)} kb/s; this is a rough quality proxy.`);
    }
  }

  const needed = Math.max(3, Math.min(5, Math.ceil(sampledFrames * 0.35)));
  if (!aiMode) {
    if (detectedFaces < needed) {
      addCheck("few_faces", "severe", "Too few usable faces", `YuNet detected ${detectedFaces} usable faces in ${sampledFrames} sampled frames; at least ${needed} are recommended.`);
    } else if (detectedFaces < sampledFrames * 0.65) {
      addCheck("face_coverage", "warning", "Limited face coverage", `Usable faces were found in ${detectedFaces} of ${sampledFrames} sampled frames; center crops filled the rest.`);
    }
  }

  if (blurScores.length > 0) {
    const sorted = [...blurScores].sort((a, b) => a - b);
    const medianBlur = sorted[Math.floor(sorted.length / 2)];
    if (medianBlur < 8) {
      addCheck("blur", "severe", "Faces are heavily blurred", `Median Laplacian variance is ${medianBlur.toFixed(1)}.`);
    } else if (medianBlur < 25) {
      addCheck("blur", "warning", "Faces may be blurred", `Median Laplacian variance is ${medianBlur.toFixed(1)}.`);
    }
  }

  const nearThreshold = Math.abs(score - threshold) < 0.04;
  if (nearThreshold) {
    addCheck("threshold_margin", "warning", "Score is near the decision boundary", "A small shift in score could change the classification label.");
  }

  if (robustness) {
    const flipped = robustness.results.some((r) => r.decision_changed);
    const maxDelta = Math.max(...robustness.results.map((r) => Math.abs(r.delta)), 0);
    if (flipped) {
      addCheck("robustness_flip", "severe", "Result changes under quality transform", "At least one compression, resize, blur, or sparse-sampling variant crosses the decision threshold.");
    } else if (maxDelta > 0.15) {
      addCheck("robustness_swing", "warning", "Result is sensitive to video quality", `Tested transforms shift the fake score by up to ${(maxDelta * 100).toFixed(1)} pp.`);
    }
  }

  const shiftCodes = new Set(["low_resolution", "compression", "blur", "robustness_flip", "robustness_swing"]);
  const possibleShift = checks.some((c) => shiftCodes.has(c.code));
  const inconclusiveReasons = checks.filter((c) => c.severity === "severe").map((c) => c.title);
  if (nearThreshold) inconclusiveReasons.push("score near decision boundary");

  return {
    status: checks.length ? "warning" : "good",
    possible_distribution_shift: possibleShift,
    heuristic_only: true,
    note: "Input quality and stability heuristics measured locally in your browser.",
    duration_seconds: duration,
    resolution: { width, height },
    estimated_bitrate_kbps: bitrateKbps,
    usable_faces: detectedFaces,
    sampled_frames: sampledFrames,
    checks,
    inconclusive_reasons: inconclusiveReasons,
  };
}

export async function analyzeVideoInBrowser(
  file: File,
  options: {
    robustness?: boolean;
    modelChoice?: string;
    onProgress?: (status: string) => void;
  }
): Promise<BrowserAnalysisResult> {
  const notify = options.onProgress ?? (() => {});
  const isAiMode =
    options.modelChoice === "AI Video Detector" ||
    options.modelChoice === "CommunityForensics ViT";

  const isImage = file.type.startsWith("image/");
  if (isImage && !isAiMode) {
    throw new Error("Photo uploads are supported on the AI Videos & Photos tab.");
  }

  if (isAiMode) {
    notify("Loading AI detector into browser…");
    const ort = await loadOrt();
    const [aiMeta, aiSession, provenanceNote] = await Promise.all([
      getAiVideoMeta(),
      getAiVideoSession(ort),
      scanBrowserContainerProvenance(file),
    ]);

    const objectUrl = URL.createObjectURL(file);
    const crops: HTMLCanvasElement[] = [];
    const evidence: BrowserAnalysisResult["evidence"] = [];
    const scores: number[] = [];
    const blurScores: number[] = [];
    let duration = 0;
    let width = 0;
    let height = 0;

    try {
      if (isImage) {
        notify("Inspecting photo…");
        const img = await loadImageElement(objectUrl);
        width = img.naturalWidth || img.width || 384;
        height = img.naturalHeight || img.height || 384;
        const frameCanvas = makeCanvas(width, height);
        const frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });
        if (!frameCtx) throw new Error("Canvas 2D context unavailable.");
        frameCtx.drawImage(img, 0, 0, width, height);

        const crop = prepareAiVideoCrop(frameCanvas, aiMeta.resize_short_edge ?? 440, aiMeta.input_size || 384);
        blurScores.push(laplacianVariance(crop));
        const { prob, activation } = await scoreAiVideoCrop(crop, aiSession, ort, aiMeta, true);
        crops.push(crop);
        scores.push(prob);
        evidence.push({
          frame_number: 1,
          timestamp: 0,
          score: prob,
          activation,
          score_kind: "ai_frame_score",
        });
      } else {
        notify("Reading full video frames…");
        const video = await loadVideoElement(objectUrl);
        duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
        width = video.videoWidth || 384;
        height = video.videoHeight || 384;

        const sampleCount = 12;
        const frameCanvas = makeCanvas(width, height);
        const frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });
        if (!frameCtx) throw new Error("Canvas 2D context unavailable.");

        const startT = Math.min(0.08, duration * 0.03);
        const endT = Math.max(startT, duration * 0.96);

        for (let i = 0; i < sampleCount; i += 1) {
          notify(`Scanning scene frame ${i + 1} of ${sampleCount}…`);
          const t = startT + ((endT - startT) * i) / (sampleCount - 1);
          await seekVideo(video, t);
          frameCtx.drawImage(video, 0, 0, width, height);

          const crop = prepareAiVideoCrop(frameCanvas, aiMeta.resize_short_edge ?? 440, aiMeta.input_size || 384);
          blurScores.push(laplacianVariance(crop));

          const { prob, activation } = await scoreAiVideoCrop(crop, aiSession, ort, aiMeta, true);
          crops.push(crop);
          scores.push(prob);
          evidence.push({
            frame_number: Math.max(1, Math.round(t * 30)),
            timestamp: Number(t.toFixed(2)),
            score: prob,
            activation,
            score_kind: "ai_frame_score",
          });
          await yieldToBrowser();
        }
      }
    } finally {
      URL.revokeObjectURL(objectUrl);
    }

    if (scores.length === 0) {
      throw new Error(isImage ? "Could not decode this photo." : "No decodable frames were found in this video.");
    }

    const meanScore = scores.reduce((acc, v) => acc + v, 0) / scores.length;
    const threshold = aiMeta.threshold ?? 0.5;
    const rawLabel = meanScore >= threshold ? "AI-generated" : "Likely real";

    let robustness: BrowserAnalysisResult["robustness"] = null;
    if (options.robustness) {
      const scoreVariant = async (variantCrops: HTMLCanvasElement[]) => {
        const vals: number[] = [];
        for (const crop of variantCrops) {
          const res = await scoreAiVideoCrop(crop, aiSession, ort, aiMeta, false);
          vals.push(res.prob);
        }
        return vals.reduce((a, b) => a + b, 0) / vals.length;
      };

      const results: NonNullable<BrowserAnalysisResult["robustness"]>["results"] = [];
      const pushVariant = (name: string, score: number) => {
        results.push({
          name,
          score,
          delta: score - meanScore,
          label: score >= threshold ? "AI-generated" : "Likely real",
          decision_changed: (score >= threshold) !== (meanScore >= threshold),
          threshold,
        });
      };

      notify("Testing JPEG recompression stability…");
      const jpegCrops = await Promise.all(crops.map((c) => reencodeJpegCanvas(c, 0.4)));
      pushVariant("JPEG quality 40", await scoreVariant(jpegCrops));

      notify("Testing downscale stability…");
      pushVariant("Half-size then upscaled", await scoreVariant(crops.map((c) => resizeBounceCanvas(c, 192))));

      notify("Testing Gaussian blur stability…");
      pushVariant("Gaussian blur", await scoreVariant(crops.map((c) => blurCanvas(c, 1.6))));

      if (scores.length > 1) {
        const sparse = scores.filter((_, idx) => idx % 2 === 0);
        pushVariant("Sparse frame sampling", sparse.reduce((a, b) => a + b, 0) / Math.max(1, sparse.length));
      }

      robustness = {
        model: aiMeta.name,
        baseline_score: meanScore,
        results,
      };
    }

    const quality = buildQualitySummary(
      file.size,
      duration,
      width,
      height,
      scores.length,
      0,
      blurScores,
      meanScore,
      threshold,
      robustness,
      true,
      isImage
    );
    const inconclusive = quality.inconclusive_reasons.length > 0;
    const label = inconclusive ? "Inconclusive" : rawLabel;

    let selectedIndex = 0;
    let minDiff = Infinity;
    evidence.forEach((item, idx) => {
      const diff = Math.abs(item.score - meanScore);
      if (diff < minDiff) {
        minDiff = diff;
        selectedIndex = idx;
      }
    });

    return {
      label,
      raw_label: rawLabel,
      inconclusive,
      confidence: meanScore >= 0.5 ? meanScore : 1 - meanScore,
      fake_score: meanScore,
      decision_threshold: threshold,
      frames_analyzed: scores.length,
      model: `${aiMeta.architecture} (in-browser)`,
      heatmap: evidence[selectedIndex]?.activation ?? undefined,
      evidence,
      selected_evidence_index: selectedIndex,
      model_comparison: null,
      quality,
      robustness,
      provenance_note: provenanceNote,
    };
  }

  notify("Loading AI models into browser…");

  const status = await checkBrowserModelsReady();
  if (!status.ready || !status.meta) {
    throw new Error(`Browser model files missing (${status.missing.join(", ")}).`);
  }
  const meta = status.meta;
  const ort = await loadOrt();
  const sessions = await getSessions(ort);

  const objectUrl = URL.createObjectURL(file);
  const crops: HTMLCanvasElement[] = [];
  const evidence: BrowserAnalysisResult["evidence"] = [];
  const scores: number[] = [];
  const blurScores: number[] = [];
  let detectedFaces = 0;
  let duration = 0;
  let width = 0;
  let height = 0;

  try {
    notify("Reading video frames…");
    const video = await loadVideoElement(objectUrl);
    duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
    width = video.videoWidth || 224;
    height = video.videoHeight || 224;

    const sampleCount = 16;
    const frameCanvas = makeCanvas(width, height);
    const frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });
    if (!frameCtx) throw new Error("Canvas 2D context unavailable.");

    const startT = Math.min(0.08, duration * 0.03);
    const endT = Math.max(startT, duration * 0.96);

    for (let i = 0; i < sampleCount; i += 1) {
      notify(`Scanning frame ${i + 1} of ${sampleCount}…`);
      const t = startT + ((endT - startT) * i) / (sampleCount - 1);
      await seekVideo(video, t);
      frameCtx.drawImage(video, 0, 0, width, height);

      const { canvas: crop, detected } = await detectAlignedFaceCrop(frameCanvas, sessions.yunet, ort, meta.input_size);
      if (detected) {
        detectedFaces += 1;
        blurScores.push(laplacianVariance(crop));
      }

      const { prob, activation } = await scoreCrop(crop, sessions.classifier, ort, meta, true);
      crops.push(crop);
      scores.push(prob);
      evidence.push({
        frame_number: Math.max(1, Math.round(t * 30)),
        timestamp: Number(t.toFixed(2)),
        score: prob,
        activation,
        score_kind: "frame_score",
      });
      await yieldToBrowser();
    }
  } finally {
    URL.revokeObjectURL(objectUrl);
  }

  if (scores.length === 0) {
    throw new Error("No decodable frames were found in this video.");
  }

  const meanScore = scores.reduce((acc, v) => acc + v, 0) / scores.length;
  const threshold = meta.threshold;
  const rawLabel = meanScore >= threshold ? "Manipulated" : "Likely authentic";

  let robustness: BrowserAnalysisResult["robustness"] = null;
  if (options.robustness) {
    const scoreVariant = async (variantCrops: HTMLCanvasElement[]) => {
      const vals: number[] = [];
      for (const crop of variantCrops) {
        const res = await scoreCrop(crop, sessions.classifier, ort, meta, false);
        vals.push(res.prob);
      }
      return vals.reduce((a, b) => a + b, 0) / vals.length;
    };

    const results: NonNullable<BrowserAnalysisResult["robustness"]>["results"] = [];
    const pushVariant = (name: string, score: number) => {
      results.push({
        name,
        score,
        delta: score - meanScore,
        label: score >= threshold ? "Manipulated" : "Likely authentic",
        decision_changed: (score >= threshold) !== (meanScore >= threshold),
        threshold,
      });
    };

    notify("Testing JPEG recompression stability…");
    const jpegCrops = await Promise.all(crops.map((c) => reencodeJpegCanvas(c, 0.4)));
    pushVariant("JPEG quality 40", await scoreVariant(jpegCrops));

    notify("Testing downscale stability…");
    pushVariant("Half-size then upscaled", await scoreVariant(crops.map((c) => resizeBounceCanvas(c, 112))));

    notify("Testing Gaussian blur stability…");
    pushVariant("Gaussian blur", await scoreVariant(crops.map((c) => blurCanvas(c, 1.6))));

    const sparse = scores.filter((_, idx) => idx % 2 === 0);
    const sparseScore = sparse.reduce((a, b) => a + b, 0) / Math.max(1, sparse.length);
    pushVariant("Sparse 8-frame sampling", sparseScore);

    robustness = {
      model: meta.name,
      baseline_score: meanScore,
      results,
    };
  }

  const quality = buildQualitySummary(
    file.size,
    duration,
    width,
    height,
    scores.length,
    detectedFaces,
    blurScores,
    meanScore,
    threshold,
    robustness
  );
  const inconclusive = quality.inconclusive_reasons.length > 0;
  const label = inconclusive ? "Inconclusive" : rawLabel;

  let selectedIndex = 0;
  let minDiff = Infinity;
  evidence.forEach((item, idx) => {
    const diff = Math.abs(item.score - meanScore);
    if (diff < minDiff) {
      minDiff = diff;
      selectedIndex = idx;
    }
  });

  const isCompare = options.modelChoice === "Compare all three" || options.modelChoice === "Ensemble";
  const warnings: string[] = [];
  if (detectedFaces < scores.length) {
    warnings.push("Face detection missed some sampled frames; center crops were used.");
  }
  if (isCompare) {
    warnings.push("In-browser mode runs EfficientNet-B0 locally on your device (ResNet-50 and 3D CNN require a Python backend server).");
  }

  return {
    label,
    raw_label: rawLabel,
    inconclusive,
    confidence: meanScore >= 0.5 ? meanScore : 1 - meanScore,
    fake_score: meanScore,
    decision_threshold: threshold,
    frames_analyzed: scores.length,
    model: `${meta.architecture} (in-browser)`,
    heatmap: evidence[selectedIndex]?.activation ?? undefined,
    evidence,
    selected_evidence_index: selectedIndex,
    model_comparison: isCompare
      ? [
          {
            name: meta.name,
            score: meanScore,
            threshold,
            label: rawLabel,
            scope: "frames",
            frame_scores: scores,
            baseline_accuracy: meta.baseline_accuracy ?? null,
            baseline_auc: meta.baseline_auc ?? null,
            baseline_run: meta.baseline_run ?? null,
          },
        ]
      : null,
    quality,
    robustness,
    warning: warnings.length > 0 ? warnings.join(" ") : undefined,
  };
}
