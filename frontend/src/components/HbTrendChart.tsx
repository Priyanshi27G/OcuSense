import React from "react";
import type { TrendPoint } from "../types/api";

interface HbTrendChartProps {
  points: TrendPoint[];
  cutoff?: number;
}

export function HbTrendChart({ points, cutoff = 12.0 }: HbTrendChartProps): React.ReactElement {
  if (points.length === 0) {
    return <p className="hint-text">No historical Hb readings recorded yet for this patient.</p>;
  }

  const W = 520;
  const H = 190;
  const padL = 42;
  const padR = 18;
  const padT = 18;
  const padB = 34;

  const ys = points.flatMap((p) => [p.hb_low ?? p.hb_pred, p.hb_high ?? p.hb_pred]);
  const minHb = Math.min(5.5, ...ys, cutoff - 1.0);
  const maxHb = Math.max(16.0, ...ys, cutoff + 1.0);

  const xScale = (i: number) =>
    points.length === 1
      ? padL + (W - padL - padR) / 2
      : padL + (i / (points.length - 1)) * (W - padL - padR);
  const yScale = (val: number) =>
    padT + ((maxHb - val) / Math.max(0.1, maxHb - minHb)) * (H - padT - padB);

  const polyPts = points.map((p, i) => `${xScale(i)},${yScale(p.hb_pred)}`).join(" ");
  const cutoffY = yScale(cutoff);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="trend-svg">
      <line x1={padL} y1={cutoffY} x2={W - padR} y2={cutoffY} stroke="#e11d48" strokeDasharray="4 4" strokeWidth="1.5" />
      <text x={W - padR - 4} y={cutoffY - 5} textAnchor="end" fontSize="10" fill="#e11d48">
        WHO Cutoff ({cutoff.toFixed(1)} g/dL)
      </text>

      {points.map((p, i) => {
        const x = xScale(i);
        const yLo = yScale(p.hb_low ?? p.hb_pred);
        const yHi = yScale(p.hb_high ?? p.hb_pred);
        return (
          <line key={p.screening_id} x1={x} y1={yLo} x2={x} y2={yHi} stroke="#7dd3fc" strokeWidth="5" strokeLinecap="round" />
        );
      })}

      {points.length > 1 && (
        <polyline fill="none" stroke="#0284c7" strokeWidth="2.5" points={polyPts} />
      )}

      {points.map((p, i) => {
        const x = xScale(i);
        const y = yScale(p.hb_pred);
        const dateStr = (p.captured_at || "").slice(5, 10);
        return (
          <g key={p.screening_id}>
            <circle cx={x} cy={y} r="5" fill="#0e4e71" stroke="#fff" strokeWidth="1.5" />
            <text x={x} y={y - 9} textAnchor="middle" fontSize="10" fontWeight="bold" fill="#0f172a">
              {p.hb_pred.toFixed(1)}
            </text>
            <text x={x} y={H - 10} textAnchor="middle" fontSize="9.5" fill="#475569">
              {dateStr}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
