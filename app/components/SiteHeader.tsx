"use client";

import { useEffect, useState } from "react";
import { Activity, CircleHelp, ScanFace, X } from "lucide-react";
import { AccountChip } from "./AuthContext";

type SiteHeaderProps = {
  active: "analyze" | "evaluation";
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
              <span>Analyze</span>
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
                  <strong>1. Sample &amp; align faces</strong>
                  <p>Extracts frames across the clip and crops faces with OpenCV YuNet before scoring.</p>
                </div>
                <div>
                  <strong>2. Compare spatial &amp; temporal models</strong>
                  <p>Scores individual frames with EfficientNet-B0 and ResNet-50, and 16-frame sequences with a 3D CNN.</p>
                </div>
                <div>
                  <strong>3. Flag uncertainty</strong>
                  <p>Marks blurry, heavily compressed, or borderline clips as inconclusive rather than guessing.</p>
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
