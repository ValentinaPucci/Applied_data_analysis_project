"use client";

import React from "react";
// comment

const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "/ada-2025-project-merlot";
const withBase = (p: string) => `${BASE}${p.startsWith("/") ? p : `/${p}`}`;

type Brain3DProps = {
  width: number | string;
  height: number | string;
  onPickLabel?: (label: string, concept?: string) => void;
  onHoverLabel?: (label: string, concept?: string) => void;
};

/**
 * Brain3D
 * --------
 * Displays the exact Plotly-generated Hebbian brain visualization
 * exported from the analysis notebook.
 *
 * This component intentionally does NOT re-render the brain using Three.js,
 * to guarantee visual and scientific fidelity with the notebook.
 */
export default function Brain3D({ width, height }: Brain3DProps) {
  return (
    <div
      style={{
        width,
        height,
        minHeight: height,
        backgroundColor: "black",
        borderRadius: "12px",
        overflow: "hidden",
        position: "relative",
        zIndex: 10,
      }}
    >
      <iframe
        src={withBase("/hebbian_brain.html")}
        title="Hebbian Brain Visualization"
        style={{
          width: "100%",
          height: "100%",
          border: "none",
          display: "block", 
        }}
      />
    </div>
  );
}
