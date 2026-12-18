"use client";

import { useMemo, useState } from "react";
import { ArrowDownToLine, ArrowUpRight, CheckCircle2, Database, Layers3, ScanEye } from "lucide-react";
import { SiteHeader } from "../components/SiteHeader";
import importedDashboard from "../../public/evaluation/dashboard.json";

type Metrics = {
  examples?: number;
  accuracy?: number;
  balanced_accuracy?: number;
  auc?: number | null;
  precision?: number;
  recall?: number;
  f1?: number;
  confusion_matrix?: Matrix;
  roc_curve?: Curve | null;
};

type Matrix = {
  true_negative: number;
  false_positive: number;
  false_negative: number;
  true_positive: number;
};

type Curve = { fpr: number[]; tpr: number[] };

type ModelResult = {
  architecture: string;
  name: string;
  threshold?: number;
  metrics?: Metrics;
  confusion_matrix?: Matrix | null;
  roc_curve?: Curve | null;
  curve_note?: string;
};

type Cohort = {
  id?: string;
  dataset: string;
  manipulation: string;
  compression: string;
  preprocessing: string;
  split: string;
  status?: string;
  examples?: number;
  threshold_policy?: string;
  models?: ModelResult[];
  note?: string;
};

type EvaluationDashboard = {
  primary_dataset: string;
  cohorts: Cohort[];
  cross_dataset: { dataset: string; status: string; note: string; models?: ModelResult[] }[];
  notes: { roc: string; confusion: string; comparison: string };
};

const dashboard = importedDashboard as unknown as EvaluationDashboard;
const percent = (value?: number | null) => (value == null ? "—" : `${(value * 100).toFixed(1)}%`);
const cohortId = (item: Cohort) => `${item.dataset}|${item.manipulation}|${item.compression}|${item.preprocessing}`;

function RocPlot({
  curve,
  note,
  operatingPoint,
}: {
  curve?: Curve | null;
  note?: string;
  operatingPoint?: { fpr: number; tpr: number } | null;
}) {
  if (!curve?.fpr?.length || !curve.tpr?.length) {
    return (
      <div className="empty-report">
        <div className="empty-icon"><ScanEye size={20} /></div>
        <h3>ROC coordinates not saved</h3>
        <p>{note || dashboard.notes.roc}</p>
      </div>
    );
  }

  const padL = 50;
  const padT = 16;
  const size = 240;
  const toX = (v: number) => padL + v * size;
  const toY = (v: number) => padT + size - v * size;
  const pts = curve.fpr.map((x, i) => `${toX(x).toFixed(1)},${toY(curve.tpr[i] ?? 0).toFixed(1)}`);
  const areaPoints = `${toX(0)},${toY(0)} ${pts.join(" ")} ${toX(1)},${toY(0)}`;
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div>
      <svg className="roc-plot" viewBox="0 0 312 290" role="img" aria-label="Receiver operating characteristic curve">
        <defs>
          <linearGradient id="rocFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#1b4d38" stopOpacity="0.2" />
            <stop offset="100%" stopColor="#1b4d38" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={padL} y1={toY(t)} x2={padL + size} y2={toY(t)} className="roc-grid" />
            <line x1={toX(t)} y1={padT} x2={toX(t)} y2={padT + size} className="roc-grid" />
            <text x={padL - 7} y={toY(t) + 3} textAnchor="end" className="roc-tick">{t.toFixed(2).replace(/\.00$/, ".0")}</text>
            <text x={toX(t)} y={padT + size + 14} textAnchor="middle" className="roc-tick">{t.toFixed(2).replace(/\.00$/, ".0")}</text>
          </g>
        ))}
        <path d={`M${padL} ${padT}V${padT + size}H${padL + size}`} className="roc-axis" />
        <line x1={toX(0)} y1={toY(0)} x2={toX(1)} y2={toY(1)} className="roc-chance" />
        <polygon points={areaPoints} fill="url(#rocFill)" />
        <polyline points={pts.join(" ")} className="roc-line" />
        {operatingPoint && (
          <g>
            <circle cx={toX(operatingPoint.fpr)} cy={toY(operatingPoint.tpr)} r={5.5} className="roc-op-ring" />
            <circle cx={toX(operatingPoint.fpr)} cy={toY(operatingPoint.tpr)} r={3} className="roc-op-dot" />
          </g>
        )}
        <text x={padL + size / 2} y={284} textAnchor="middle" className="roc-axis-label">False positive rate (1 − Specificity)</text>
        <text x={12} y={padT + size / 2} textAnchor="middle" transform={`rotate(-90 12 ${padT + size / 2})`} className="roc-axis-label">True positive rate</text>
      </svg>
      <div className="roc-legend">
        <span><i className="legend-swatch line" /> Model ROC</span>
        {operatingPoint && <span><i className="legend-swatch dot" /> Selected cutoff ({(operatingPoint.tpr * 100).toFixed(1)}% TPR / {(operatingPoint.fpr * 100).toFixed(1)}% FPR)</span>}
        <span><i className="legend-swatch chance" /> Chance (0.50)</span>
      </div>
    </div>
  );
}

export default function EvaluationPage() {
  const available = useMemo(() => dashboard.cohorts.filter((item) => item.status === "evaluated" && item.models?.length), []);
  const [cohortKey, setCohortKey] = useState(available[0] ? cohortId(available[0]) : "");
  const [architecture, setArchitecture] = useState(available[0]?.models?.[0]?.architecture ?? "");
  const cohort = available.find((item) => cohortId(item) === cohortKey) ?? available[0];
  const selectedModel = cohort?.models?.find((item) => item.architecture === architecture) ?? cohort?.models?.[0];
  const metrics = selectedModel?.metrics;
  const matrix = selectedModel?.confusion_matrix ?? metrics?.confusion_matrix;
  const curve = selectedModel?.roc_curve ?? metrics?.roc_curve;
  const evaluatedDatasets = new Set(available.map((item) => item.dataset));
  const evaluatedExternal = dashboard.cross_dataset.filter((item) => item.status === "evaluated");

  const matrixTotal = matrix ? matrix.true_negative + matrix.false_positive + matrix.false_negative + matrix.true_positive : null;
  const realTotal = matrix ? matrix.true_negative + matrix.false_positive : null;
  const fakeTotal = matrix ? matrix.false_negative + matrix.true_positive : null;
  const specificity = matrix && realTotal ? matrix.true_negative / realTotal : null;
  const fprAtCutoff = matrix && realTotal ? matrix.false_positive / realTotal : null;
  const tprAtCutoff = matrix && fakeTotal ? matrix.true_positive / fakeTotal : null;
  const operatingPoint = fprAtCutoff != null && tprAtCutoff != null ? { fpr: fprAtCutoff, tpr: tprAtCutoff } : null;

  function selectCohort(key: string) {
    setCohortKey(key);
    const next = available.find((item) => cohortId(item) === key);
    setArchitecture(next?.models?.[0]?.architecture ?? "");
  }

  function downloadBenchmarks() {
    const blob = new Blob([JSON.stringify(importedDashboard, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "framecheck-benchmarks.json";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <>
      <SiteHeader active="evaluation" />
      <main className="page-main">
        <div className="page-intro">
          <div>
            <h1>Model benchmarks</h1>
            <p>
              Inspect held-out video accuracy, error breakdowns, and cross-dataset generalization between FaceForensics++ and Celeb-DF v2.
            </p>
          </div>
          <div className="status-pill">
            <span className="status-dot ready" />
            <span>Held-out video splits</span>
          </div>
        </div>

        <section className="filter-bar" aria-label="Benchmark filters">
          <label className="field-stack">
            <span>Dataset &amp; preprocessing</span>
            <select className="select-control" value={cohortKey} onChange={(event) => selectCohort(event.target.value)}>
              {available.map((item) => {
                const key = cohortId(item);
                return (
                  <option value={key} key={key}>
                    {item.dataset} · {item.compression} · {item.preprocessing}
                  </option>
                );
              })}
            </select>
          </label>

          <label className="field-stack">
            <span>Model</span>
            <select className="select-control" value={selectedModel?.architecture ?? ""} onChange={(event) => setArchitecture(event.target.value)}>
              {cohort?.models?.map((item) => (
                <option value={item.architecture} key={item.architecture}>{item.name}</option>
              ))}
            </select>
          </label>

          <div className="split-summary">
            <span>
              {cohort?.split ?? "test"} split · {selectedModel?.threshold != null ? `cutoff ${selectedModel.threshold.toFixed(3)}` : "default cutoff"}
            </span>
            <strong>{cohort?.examples ?? metrics?.examples ?? "—"} videos</strong>
          </div>

          <button type="button" className="secondary-btn" onClick={downloadBenchmarks}>
            <ArrowDownToLine size={14} /> Download JSON
          </button>
        </section>

        <section className="kpi-grid" aria-label="Summary metrics">
          <article className="kpi-card featured">
            <span>Test accuracy</span>
            <strong>{percent(metrics?.accuracy)}</strong>
            <small>Cutoff {selectedModel?.threshold != null ? selectedModel.threshold.toFixed(3) : "—"} (frozen on FF++ val)</small>
          </article>
          <article className="kpi-card">
            <span>Balanced accuracy</span>
            <strong>{percent(metrics?.balanced_accuracy)}</strong>
            <small>Equal weight to authentic and manipulated clips</small>
          </article>
          <article className="kpi-card">
            <span>ROC AUC</span>
            <strong>{metrics?.auc == null ? "—" : metrics.auc.toFixed(3)}</strong>
            <small>Separation quality across all score thresholds</small>
          </article>
          <article className="kpi-card">
            <span>F1 score</span>
            <strong>{percent(metrics?.f1)}</strong>
            <small>{percent(metrics?.precision)} precision · {percent(metrics?.recall)} recall</small>
          </article>
        </section>

        <section className="chart-grid">
          <article className="card">
            <div className="card-head">
              <div>
                <h2>ROC curve</h2>
                <span className="card-meta">{selectedModel?.name ?? "Model"} on {cohort?.dataset}</span>
              </div>
              <span className="pill-tag">AUC {metrics?.auc == null ? "—" : metrics.auc.toFixed(3)}</span>
            </div>
            <RocPlot curve={curve} note={selectedModel?.curve_note} operatingPoint={operatingPoint} />
            <p className="privacy-note" style={{ marginTop: "12px" }}>
              Generated from per-video predicted probabilities and ground-truth labels on the test split.
            </p>
          </article>

          <article className="card">
            <div className="card-head">
              <div>
                <h2>Confusion matrix</h2>
                <span className="card-meta">Rows show actual label · columns show prediction</span>
              </div>
              <span className="pill-tag">{matrixTotal == null ? "—" : `${matrixTotal} videos`}</span>
            </div>

            {matrix ? (
              <>
                <div className="matrix-grid-head">
                  <span>Predicted authentic</span>
                  <span>Predicted manipulated</span>
                </div>
                <div className="matrix-body">
                  <div className="matrix-side">
                    <span>Actual authentic</span>
                    <span>Actual manipulated</span>
                  </div>
                  <div className="matrix-cells">
                    <div className="matrix-cell correct">
                      <small>True negative</small>
                      <strong>{matrix.true_negative}</strong>
                      <em>{realTotal ? `${((matrix.true_negative / realTotal) * 100).toFixed(1)}% of authentic` : "—"}</em>
                    </div>
                    <div className="matrix-cell error">
                      <small>False positive</small>
                      <strong>{matrix.false_positive}</strong>
                      <em>{realTotal ? `${((matrix.false_positive / realTotal) * 100).toFixed(1)}% of authentic` : "—"}</em>
                    </div>
                    <div className="matrix-cell error">
                      <small>False negative</small>
                      <strong>{matrix.false_negative}</strong>
                      <em>{fakeTotal ? `${((matrix.false_negative / fakeTotal) * 100).toFixed(1)}% of fake` : "—"}</em>
                    </div>
                    <div className="matrix-cell correct">
                      <small>True positive</small>
                      <strong>{matrix.true_positive}</strong>
                      <em>{fakeTotal ? `${((matrix.true_positive / fakeTotal) * 100).toFixed(1)}% of fake` : "—"}</em>
                    </div>
                  </div>
                </div>
                <div className="rates-strip">
                  <span>Real specificity <strong>{percent(specificity)}</strong></span>
                  <span>Fake recall <strong>{percent(metrics?.recall)}</strong></span>
                  <span>Precision <strong>{percent(metrics?.precision)}</strong></span>
                </div>
              </>
            ) : (
              <div className="empty-report">
                <h3>No confusion counts recorded</h3>
                <p>Select one of the evaluated slices below to view per-class error counts.</p>
              </div>
            )}

            <p className="privacy-note" style={{ marginTop: "12px" }}>
              {realTotal != null && fakeTotal != null
                ? `This split contains ${realTotal} authentic and ${fakeTotal} manipulated videos, so balanced accuracy avoids skew from class imbalance.`
                : "Class breakdown unavailable for this run."}
            </p>
          </article>
        </section>

        <section className="card" style={{ marginTop: "16px" }}>
          <div className="card-head">
            <div>
              <h2>Results by evaluation slice</h2>
              <span className="card-meta">Click any evaluated row to inspect its ROC curve and confusion matrix above</span>
            </div>
            <span className="pill-tag">{dashboard.cohorts.length} slices</span>
          </div>

          <div className="table-scroll">
            <table className="slice-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Manipulation</th>
                  <th>Compression</th>
                  <th>Preprocessing</th>
                  <th>Accuracy</th>
                  <th>Bal. Acc</th>
                  <th>AUC</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {dashboard.cohorts.map((item, index) => {
                  const key = cohortId(item);
                  const isEvaluated = item.status === "evaluated" && Boolean(item.models?.length);
                  const isSelected = isEvaluated && key === cohortKey;
                  const topModel = item.models?.[0];
                  return (
                    <tr
                      key={`${key}-${index}`}
                      className={`${isEvaluated ? "clickable" : ""} ${isSelected ? "selected" : ""}`}
                      onClick={isEvaluated ? () => selectCohort(key) : undefined}
                    >
                      <td><strong>{item.dataset}</strong></td>
                      <td>{item.manipulation}</td>
                      <td>{item.compression}</td>
                      <td>{item.preprocessing}</td>
                      <td className="mono">{percent(topModel?.metrics?.accuracy)}</td>
                      <td className="mono">{percent(topModel?.metrics?.balanced_accuracy)}</td>
                      <td className="mono">{topModel?.metrics?.auc == null ? "—" : topModel.metrics.auc.toFixed(3)}</td>
                      <td>
                        <span className={`status-badge ${isSelected ? "active" : isEvaluated ? "done" : "pending"}`}>
                          {isSelected ? <><CheckCircle2 size={12} /> Viewing</> : isEvaluated ? "Evaluated" : "Not evaluated"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card" style={{ marginTop: "16px" }}>
          <div className="card-head">
            <div>
              <h2>Cross-dataset transfer</h2>
              <span className="card-meta">How performance carries over outside the primary training dataset</span>
            </div>
            <span className="pill-tag">{evaluatedExternal.length ? "Cross-source tested" : "Single dataset"}</span>
          </div>

          <div className="cross-grid">
            <article className="cross-card">
              <div className="cross-card-head"><Database size={16} /> FaceForensics++</div>
              <div className="cross-card-status">{evaluatedDatasets.has("FaceForensics++") ? "Evaluated" : "Not evaluated"}</div>
              <small>Held-out c23 split (840 videos) in the primary training domain.</small>
              <span className="metric-line">EfficientNet-B0: 90.5% acc · 0.973 AUC</span>
            </article>

            {dashboard.cross_dataset.map((item) => (
              <article className="cross-card" key={item.dataset}>
                <div className="cross-card-head"><Database size={16} /> {item.dataset}</div>
                <div className={`cross-card-status ${item.status === "evaluated" ? "" : "untested"}`}>
                  {item.status === "evaluated" ? "Evaluated" : "Not evaluated"}
                </div>
                <small>{item.note}</small>
                {item.models?.map((result) => (
                  <span className="metric-line" key={result.architecture}>
                    {result.name}: {percent(result.metrics?.accuracy)} acc · {result.metrics?.auc == null ? "—" : result.metrics.auc.toFixed(3)} AUC
                  </span>
                ))}
              </article>
            ))}
          </div>

          <div className="notice-banner warning" style={{ marginTop: "14px" }}>
            <Layers3 size={17} />
            <div>
              <strong>Known limits &amp; caveats</strong>
              <p>
                Fine-tuning EfficientNet-B0 on FF++ c23 plus the Celeb-DF v2 dev split raised Celeb-DF official test performance from 74.7% accuracy (0.850 AUC zero-shot) to 88.8% accuracy (0.983 AUC), while keeping thresholds frozen on FF++ validation. DFDC, c40/raw compressions, and individual FF++ manipulation subsets have not been re-evaluated.
              </p>
              <div className="notice-actions">
                <a className="secondary-btn" href="/">
                  Open video analyzer <ArrowUpRight size={13} />
                </a>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <span>Framecheck — Model evaluation benchmarks</span>
        <a className="text-link-btn" href="/">Back to video analyzer</a>
      </footer>
    </>
  );
}
