"use client";

import { useEffect, useMemo, useState } from "react";
import { apiRequest, type BenchmarkCurvePoint, type PublicBenchmark } from "@/lib/api";

function buildPath(points: BenchmarkCurvePoint[], key: "far" | "frr", w: number, h: number, pad: number): string {
  if (points.length === 0) return "";
  const minT = points[0].threshold;
  const maxT = points[points.length - 1].threshold;
  const spanT = Math.max(0.001, maxT - minT);

  return points
    .map((pt, i) => {
      const x = pad + ((pt.threshold - minT) / spanT) * (w - pad * 2);
      const y = h - pad - pt[key] * (h - pad * 2);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export default function BenchmarkPage() {
  const [data, setData] = useState<PublicBenchmark | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [model, setModel] = useState<"v2" | "v1">("v2");
  const [threshold, setThreshold] = useState(0.363);

  useEffect(() => {
    apiRequest<PublicBenchmark>("/v1/metrics/benchmark")
      .then((res) => {
        setData(res);
        setThreshold(res.v2_sface_cosine.default_threshold);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load benchmark."));
  }, []);

  const active = useMemo(() => {
    if (!data) return null;
    return model === "v2" ? data.v2_sface_cosine : data.v1_raw_pixels_cosine;
  }, [data, model]);

  const nearest = useMemo(() => {
    if (!active || active.curve.length === 0) return null;
    return active.curve.reduce((best, cur) =>
      Math.abs(cur.threshold - threshold) < Math.abs(best.threshold - threshold) ? cur : best
    );
  }, [active, threshold]);

  if (error) {
    return (
      <div className="card p-8 text-center text-sm text-rose-300">
        {error} Run <code>python ml/evaluation/benchmark.py</code> to generate metrics.
      </div>
    );
  }
  if (!data || !active) {
    return <div className="py-16 text-center text-sm text-slate-400">Loading benchmark data…</div>;
  }

  const w = 680;
  const h = 300;
  const pad = 40;
  const minT = active.curve[0]?.threshold ?? -0.2;
  const maxT = active.curve[active.curve.length - 1]?.threshold ?? 1.0;
  const markerX = pad + ((threshold - minT) / Math.max(0.001, maxT - minT)) * (w - pad * 2);

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white">Threshold Lab</h1>
          <p className="mt-1 text-sm text-slate-400">
            Explore how the cosine similarity threshold trades off False Accepts (FAR) vs
            False Rejects (FRR).
          </p>
        </div>
        <div className="flex rounded-xl border border-slate-800 bg-slate-900/80 p-1">
          <button
            type="button"
            onClick={() => {
              setModel("v2");
              setThreshold(data.v2_sface_cosine.default_threshold);
            }}
            className={`rounded-lg px-3.5 py-1.5 text-sm font-medium ${
              model === "v2" ? "bg-sky-500 text-slate-950" : "text-slate-400"
            }`}
          >
            v2 · SFace 128-D
          </button>
          <button
            type="button"
            onClick={() => {
              setModel("v1");
              setThreshold(data.v1_raw_pixels_cosine.eer_threshold);
            }}
            className={`rounded-lg px-3.5 py-1.5 text-sm font-medium ${
              model === "v1" ? "bg-sky-500 text-slate-950" : "text-slate-400"
            }`}
          >
            v1 · Raw Pixels
          </button>
        </div>
      </div>

      {/* KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="card p-5">
          <div className="text-xs uppercase tracking-wider text-slate-400">Equal Error Rate (EER)</div>
          <div className="mt-2 text-2xl font-bold text-emerald-400">
            {(active.eer * 100).toFixed(2)}%
          </div>
          <div className="mt-1 text-xs text-slate-500">at threshold {active.eer_threshold.toFixed(3)}</div>
        </div>
        <div className="card p-5">
          <div className="text-xs uppercase tracking-wider text-slate-400">FAR at slider</div>
          <div className="mt-2 text-2xl font-bold text-rose-400">
            {nearest ? (nearest.far * 100).toFixed(2) : "—"}%
          </div>
          <div className="mt-1 text-xs text-slate-500">Impostors accepted</div>
        </div>
        <div className="card p-5">
          <div className="text-xs uppercase tracking-wider text-slate-400">FRR at slider</div>
          <div className="mt-2 text-2xl font-bold text-amber-400">
            {nearest ? (nearest.frr * 100).toFixed(2) : "—"}%
          </div>
          <div className="mt-1 text-xs text-slate-500">Real users rejected</div>
        </div>
        <div className="card p-5">
          <div className="text-xs uppercase tracking-wider text-slate-400">Latency p50 / p95</div>
          <div className="mt-2 text-2xl font-bold text-sky-300">
            {data.latency_ms.p50.toFixed(1)} ms
          </div>
          <div className="mt-1 text-xs text-slate-500">p95: {data.latency_ms.p95.toFixed(1)} ms (CPU)</div>
        </div>
      </div>

      {/* Interactive Chart */}
      <div className="card p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="text-sm font-semibold text-white">
            FAR vs FRR Curve ({model === "v2" ? "SFace 128-D cosine" : "64×64 raw grayscale pixels"})
          </div>
          <div className="flex items-center gap-4 text-xs">
            <span className="flex items-center gap-1.5 text-rose-300">
              <span className="h-2 w-4 rounded bg-rose-400" /> FAR (impostors)
            </span>
            <span className="flex items-center gap-1.5 text-sky-300">
              <span className="h-2 w-4 rounded bg-sky-400" /> FRR (genuine)
            </span>
          </div>
        </div>

        <svg viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
          {[0, 0.25, 0.5, 0.75, 1].map((yVal) => {
            const y = h - pad - yVal * (h - pad * 2);
            return (
              <g key={yVal}>
                <line x1={pad} x2={w - pad} y1={y} y2={y} stroke="#1e293b" strokeWidth={1} />
                <text x={pad - 8} y={y + 4} textAnchor="end" fontSize={10} fill="#64748b">
                  {Math.round(yVal * 100)}%
                </text>
              </g>
            );
          })}
          <path d={buildPath(active.curve, "far", w, h, pad)} fill="none" stroke="#fb7185" strokeWidth={2.5} />
          <path d={buildPath(active.curve, "frr", w, h, pad)} fill="none" stroke="#38bdf8" strokeWidth={2.5} />
          <line
            x1={markerX}
            x2={markerX}
            y1={pad}
            y2={h - pad}
            stroke="#10b981"
            strokeDasharray="4 4"
            strokeWidth={2}
          />
          <text x={markerX} y={pad - 8} textAnchor="middle" fontSize={11} fill="#34d399">
            τ = {threshold.toFixed(3)}
          </text>
        </svg>

        <div className="space-y-2">
          <div className="flex justify-between text-xs text-slate-400">
            <span>More permissive ({minT.toFixed(2)})</span>
            <span className="font-mono text-emerald-300">Threshold τ = {threshold.toFixed(3)}</span>
            <span>Stricter ({maxT.toFixed(2)})</span>
          </div>
          <input
            type="range"
            min={minT}
            max={maxT}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="w-full accent-emerald-400"
          />
        </div>
      </div>

      <div className="card p-5 text-xs leading-relaxed text-slate-400">
        <strong className="text-slate-200">Dataset summary:</strong> {data.identities} identities ·{" "}
        {data.valid_images}/{data.total_images} valid detections · {active.genuine_pairs} genuine
        pairs &amp; {active.impostor_pairs} impostor pairs. {data.note}
      </div>
    </div>
  );
}
