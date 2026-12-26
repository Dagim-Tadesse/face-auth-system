"use client";

import { useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { CheckCircle2, KeyRound, ScanFace, ShieldAlert } from "lucide-react";
import { CameraCapture, type CameraHandle } from "@/components/CameraCapture";
import {
  apiRequest,
  formatReason,
  type AuthResponse,
  type ChallengeResponse,
  type VerifyResponse,
} from "@/lib/api";

export default function LoginPage() {
  const router = useRouter();
  const cameraRef = useRef<CameraHandle | null>(null);
  const [mode, setMode] = useState<"face" | "password">("face");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [challenge, setChallenge] = useState<ChallengeResponse | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [verifyResult, setVerifyResult] = useState<VerifyResponse | null>(null);

  async function startChallenge(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setVerifyResult(null);
    setBusy(true);
    try {
      const ch = await apiRequest<ChallengeResponse>("/v1/face/challenge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email }),
      });
      setChallenge(ch);
      setStatusMsg(ch.instruction_text);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start challenge.");
    } finally {
      setBusy(false);
    }
  }

  async function runVerification() {
    if (!challenge || !cameraRef.current) return;
    setError(null);
    setVerifyResult(null);
    setBusy(true);
    setStatusMsg("Capturing frames — follow the head-turn instruction now…");
    try {
      const blobs = await cameraRef.current.captureBurst(6, 380);
      if (blobs.length < challenge.min_frames) {
        throw new Error("Could not capture enough frames from webcam.");
      }
      setStatusMsg("Verifying liveness, movement, and identity…");
      const form = new FormData();
      form.append("challenge_id", challenge.challenge_id);
      blobs.forEach((blob, idx) => form.append("frames", blob, `verify_${idx}.jpg`));

      const res = await apiRequest<VerifyResponse>("/v1/face/verify", {
        method: "POST",
        body: form,
      });
      setVerifyResult(res);
      setChallenge(null);
      if (res.verified) {
        setTimeout(() => router.push("/account"), 900);
      }
    } catch (err) {
      const typed = err as Error & { payload?: VerifyResponse };
      if (typed.payload && typeof typed.payload === "object" && "reason" in typed.payload) {
        setVerifyResult(typed.payload);
        setError(formatReason(typed.payload.reason));
      } else {
        setError(err instanceof Error ? err.message : "Verification failed.");
      }
      setChallenge(null);
    } finally {
      setBusy(false);
    }
  }

  async function loginPassword(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await apiRequest<AuthResponse>("/v1/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      router.push("/account");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div className="text-center">
        <h1 className="text-3xl font-bold text-white">Sign in to FaceGate</h1>
        <p className="mt-2 text-sm text-slate-400">
          1:1 verification against your email — no public directory of users.
        </p>
      </div>

      {/* Mode toggle */}
      <div className="mx-auto flex w-fit rounded-xl border border-slate-800 bg-slate-900/80 p-1">
        <button
          type="button"
          onClick={() => {
            setMode("face");
            setError(null);
          }}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
            mode === "face"
              ? "bg-sky-500 text-slate-950"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <ScanFace className="h-4 w-4" /> Face Login
        </button>
        <button
          type="button"
          onClick={() => {
            setMode("password");
            setChallenge(null);
            setError(null);
          }}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
            mode === "password"
              ? "bg-sky-500 text-slate-950"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <KeyRound className="h-4 w-4" /> Password Fallback
        </button>
      </div>

      {mode === "password" ? (
        <form onSubmit={loginPassword} className="card space-y-4 p-6 sm:p-8">
          <div>
            <label className="mb-1.5 block text-sm font-medium text-slate-200">Email</label>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="alex@example.com"
              className="input"
            />
          </div>
          <div>
            <label className="mb-1.5 block text-sm font-medium text-slate-200">Password</label>
            <input
              type="password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••••"
              className="input"
            />
          </div>
          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-300">
              {error}
            </div>
          )}
          <button type="submit" disabled={busy} className="btn-primary w-full">
            {busy ? "Signing in…" : "Sign in with Password"}
          </button>
        </form>
      ) : (
        <div className="card space-y-5 p-6 sm:p-8">
          {!challenge ? (
            <form onSubmit={startChallenge} className="space-y-4">
              <div>
                <label className="mb-1.5 block text-sm font-medium text-slate-200">
                  Account email
                </label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="alex@example.com"
                  className="input"
                />
                <p className="mt-1.5 text-xs text-slate-500">
                  We return the same one-time challenge shape for unknown emails to prevent
                  account enumeration.
                </p>
              </div>
              <button type="submit" disabled={busy} className="btn-primary w-full">
                {busy ? "Creating challenge…" : "Start Face Verification"}
              </button>
            </form>
          ) : (
            <div className="space-y-4">
              <div className="rounded-xl border border-sky-500/40 bg-sky-500/10 px-4 py-3 text-sm text-sky-200">
                <div className="font-semibold">
                  Challenge: {challenge.instruction === "turn_left" ? "Turn Left ←" : "Turn Right →"}
                </div>
                <p className="mt-0.5 text-xs text-sky-100/80">{challenge.instruction_text}</p>
              </div>

              <CameraCapture
                ref={cameraRef}
                active={Boolean(challenge)}
                onStatusChange={setCameraReady}
                hint={statusMsg || challenge.instruction_text}
              />

              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={() => void runVerification()}
                  disabled={!cameraReady || busy}
                  className="btn-primary flex-1"
                >
                  {busy ? "Verifying…" : "Verify Now (2.2s capture)"}
                </button>
                <button
                  type="button"
                  onClick={() => setChallenge(null)}
                  disabled={busy}
                  className="btn-secondary"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              <div>{error}</div>
            </div>
          )}

          {verifyResult?.verified && (
            <div className="flex items-start gap-2.5 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                Verified! Similarity: {verifyResult.similarity?.toFixed(3)} · Liveness:{" "}
                {verifyResult.liveness_score?.toFixed(2) ?? "n/a"} ·{" "}
                {verifyResult.latency_ms.toFixed(0)} ms
              </div>
            </div>
          )}
        </div>
      )}

      <p className="text-center text-xs text-slate-500">
        New here?{" "}
        <Link href="/signup" className="text-sky-400 hover:underline">
          Create an account
        </Link>
      </p>
    </div>
  );
}
