"use client";

import { useEffect, useState } from "react";
import { Activity, CircleHelp, ScanFace, Sparkles, X } from "lucide-react";
import { AccountChip } from "./AuthContext";

type SiteHeaderProps = {
  active: "analyze" | "ai-detector" | "evaluation";
};

export function SiteHeader({ active }: SiteHeaderProps) {
  const [helpOpen, setHelpOpen] = useState(false);

  useEffect(() => {
    if (!helpOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setHelpOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [helpOpen]);

  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <a className="brand" href="/">
            <span className="brand-mark" aria-hidden="true">
              <ScanFace size={18} />
            </span>
            <span className="brand-name">Framecheck</span>
          </a>

          <nav className="primary-nav" aria-label="Primary navigation">
            <a className={`nav-tab ${active === "analyze" ? "active" : ""}`} href="/">
              <ScanFace size={15} />
              <span>Deepfakes</span>
            </a>
            <a className={`nav-tab ${active === "ai-detector" ? "active" : ""}`} href="/ai-detector">
              <Sparkles size={15} />
              <span>AI Videos</span>
            </a>
            <a className={`nav-tab ${active === "evaluation" ? "active" : ""}`} href="/evaluation">
              <Activity size={15} />
              <span>Benchmarks</span>
            </a>
          </nav>

          <div className="header-actions">
            <button
              type="button"
              className={`ghost-btn ${helpOpen ? "active" : ""}`}
              onClick={() => setHelpOpen((open) => !open)}
              aria-expanded={helpOpen}
              aria-controls="how-it-works-drawer"
            >
              <CircleHelp size={15} />
              <span className="btn-label-hide-xs">How it works</span>
            </button>
            <AccountChip />
          </div>
        </div>

        {helpOpen && (
          <div className="help-drawer-wrap" id="how-it-works-drawer" role="region" aria-label="How Framecheck works">
            <div className="help-drawer">
              <div className="help-steps">
                <div>
                  <strong>1. Deepfakes vs. AI Videos</strong>
                  <p>Use Deepfakes for face swaps (EfficientNet-B0, ResNet-50, 3D CNN), or AI Videos to check whole scenes and photos.</p>
                </div>
                <div>
                  <strong>2. Private browser or backend</strong>
                  <p>Run ONNX models directly inside your browser (private, on-device) or via the hosted FastAPI service.</p>
                </div>
                <div>
                  <strong>3. Reliability &amp; provenance</strong>
                  <p>Inspect frame-by-frame scores, robustness stress tests, quality warnings, and container metadata markers.</p>
                </div>
              </div>
              <button type="button" className="icon-btn" onClick={() => setHelpOpen(false)} aria-label="Close guide">
                <X size={16} />
              </button>
            </div>
          </div>
        )}
      </header>
    </>
  );
}
