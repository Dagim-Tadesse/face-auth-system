import Link from "next/link";
import {
  Activity,
  ArrowRight,
  Lock,
  ScanFace,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";

const PILLARS = [
  {
    icon: ScanFace,
    title: "1:1 Deep Verification",
    desc: "YuNet detection (MIT) + SFace 128-D embeddings (Apache 2.0) compared only to the claimed user's templates via cosine similarity.",
  },
  {
    icon: ShieldAlert,
    title: "Layered Liveness Checks",
    desc: "Passive MiniFASNetV2 anti-spoofing combined with an active random head-turn challenge and cross-frame identity consistency.",
  },
  {
    icon: Lock,
    title: "Encrypted Biometric Vault",
    desc: "Raw face images are never saved. Embeddings are encrypted with AES-256-GCM bound to user ID, model version, and pose.",
  },
  {
    icon: Activity,
    title: "Audited & Rate-Limited",
    desc: "Redis-backed one-time challenges, per-IP and per-account rate limits, temporary lockouts, Argon2 passwords, and structured audit logs.",
  },
];

export default function LandingPage() {
  return (
    <div className="space-y-16">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-800/80 bg-gradient-to-br from-slate-900 via-slate-950 to-sky-950/30 px-6 py-16 sm:px-12 sm:py-20">
        <div className="max-w-3xl space-y-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            v2 Rebuild · Benchmarked · Privacy-First
          </div>
          <h1 className="text-4xl font-bold tracking-tight text-white sm:text-5xl">
            API-first face verification built with security and real metrics.
          </h1>
          <p className="text-lg leading-relaxed text-slate-300">
            FaceGate replaces a raw-pixel KNN prototype with a self-hosted verification
            service featuring anti-spoofing, AES-256-GCM encrypted templates, server-side
            rate limiting, real HTTP-only sessions, and an audited recognition pipeline.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <Link href="/signup" className="btn-primary">
              Create Account & Enroll <ArrowRight className="h-4 w-4" />
            </Link>
            <Link href="/login" className="btn-secondary">
              Try Face Login
            </Link>
            <Link href="/benchmark" className="btn-secondary">
              Open Threshold Lab
            </Link>
          </div>
        </div>
      </section>

      {/* Architecture flow */}
      <section className="space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-semibold text-white">Verification pipeline</h2>
            <p className="text-sm text-slate-400">
              The browser never decides the outcome and never sends pre-computed embeddings.
            </p>
          </div>
        </div>
        <div className="card grid gap-4 p-6 md:grid-cols-5">
          {[
            ["1. Challenge", "Email → one-time random head-turn instruction (45s TTL)."],
            ["2. Capture", "Browser webcam captures multi-frame burst in sequence."],
            ["3. Quality & Pose", "Single face, sharpness, lighting, framing, same-face check."],
            ["4. Anti-Spoof", "MiniFASNetV2 passive score + head-turn movement check."],
            ["5. 1:1 Match", "Decrypt user's templates → cosine similarity → session cookie."],
          ].map(([title, body]) => (
            <div
              key={title}
              className="rounded-xl border border-slate-800 bg-slate-950/70 p-4"
            >
              <div className="text-sm font-semibold text-sky-300">{title}</div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Feature Pillars */}
      <section className="grid gap-5 md:grid-cols-2">
        {PILLARS.map(({ icon: Icon, title, desc }) => (
          <div key={title} className="card p-6">
            <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/10 text-sky-400 ring-1 ring-sky-500/20">
              <Icon className="h-5 w-5" />
            </span>
            <h3 className="mt-4 text-lg font-semibold text-white">{title}</h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-400">{desc}</p>
          </div>
        ))}
      </section>

      {/* v1 vs v2 measured comparison */}
      <section className="card overflow-hidden">
        <div className="border-b border-slate-800 px-6 py-5">
          <h2 className="text-xl font-semibold text-white">v1 → v2 measured comparison</h2>
          <p className="mt-1 text-sm text-slate-400">
            Evaluated on the same local 5-identity dataset (100 images) using identical
            enrollment/probe splits. Full interactive curves available in the{" "}
            <Link href="/benchmark" className="text-sky-400 underline hover:text-sky-300">
              Threshold Lab
            </Link>
            .
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-950/80 text-xs uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-6 py-3">Pipeline</th>
                <th className="px-6 py-3">Equal Error Rate (EER)</th>
                <th className="px-6 py-3">Latency p50 / p95</th>
                <th className="px-6 py-3">Anti-Spoofing</th>
                <th className="px-6 py-3">Storage</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              <tr className="text-slate-400">
                <td className="px-6 py-4 font-medium text-slate-300">
                  v1 (64×64 raw pixels + KNN)
                </td>
                <td className="px-6 py-4">18.17%</td>
                <td className="px-6 py-4">—</td>
                <td className="px-6 py-4">None</td>
                <td className="px-6 py-4">Plaintext .pkl in Git</td>
              </tr>
              <tr className="bg-sky-500/5 text-slate-200">
                <td className="px-6 py-4 font-semibold text-sky-300">
                  v2 (YuNet + SFace 128-D)
                </td>
                <td className="px-6 py-4 font-semibold text-emerald-400">1.50%</td>
                <td className="px-6 py-4">28.45 ms / 36.85 ms</td>
                <td className="px-6 py-4">MiniFASNetV2 + head turn</td>
                <td className="px-6 py-4">AES-256-GCM in PostgreSQL</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="border-t border-slate-800 bg-slate-950/40 px-6 py-3 text-xs text-slate-500">
          Honest limitation: small local benchmark (5 identities). Passive + active liveness
          raises the bar against printed photos and screen replays, but does not stop injected
          virtual-camera video or deepfakes.
        </div>
      </section>
    </div>
  );
}
