"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { CheckCircle2, Camera, Trash2, AlertCircle } from "lucide-react";
import { CameraCapture, type CameraHandle } from "@/components/CameraCapture";
import {
  apiRequest,
  formatReason,
  type EnrollmentResponse,
  type UserProfile,
} from "@/lib/api";

const STEPS = [
  { key: "front", title: "Front view", hint: "Look straight into the camera inside the oval." },
  { key: "left", title: "Turn slightly left", hint: "Slowly turn your head slightly to your left." },
  { key: "right", title: "Turn slightly right", hint: "Slowly turn your head slightly to your right." },
] as const;

export default function EnrollPage() {
  const cameraRef = useRef<CameraHandle | null>(null);
  const [user, setUser] = useState<UserProfile | null>(null);
  const [loadingUser, setLoadingUser] = useState(true);
  const [cameraReady, setCameraReady] = useState(false);
  const [captured, setCaptured] = useState<Array<{ key: string; blob: Blob; url: string }>>([]);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<EnrollmentResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiRequest<UserProfile>("/v1/me")
      .then((u) => setUser(u))
      .catch(() => setUser(null))
      .finally(() => setLoadingUser(false));
  }, []);

  useEffect(() => {
    return () => {
      captured.forEach((c) => URL.revokeObjectURL(c.url));
    };
  }, [captured]);

  const currentStepIdx = Math.min(captured.length, STEPS.length - 1);
  const allCaptured = captured.length >= STEPS.length;

  async function captureNext() {
    setError(null);
    const blob = await cameraRef.current?.captureBlob();
    if (!blob) {
      setError("Camera not ready yet. Please allow camera access.");
      return;
    }
    const step = STEPS[captured.length] || STEPS[0];
    const url = URL.createObjectURL(blob);
    setCaptured((prev) => [...prev, { key: step.key, blob, url }]);
  }

  function resetCaptures() {
    captured.forEach((c) => URL.revokeObjectURL(c.url));
    setCaptured([]);
    setResult(null);
    setError(null);
  }

  async function submitEnrollment() {
    setError(null);
    setSubmitting(true);
    try {
      const form = new FormData();
      captured.forEach((item, idx) => {
        form.append("frames", item.blob, `enroll_${idx}_${item.key}.jpg`);
      });
      const res = await apiRequest<EnrollmentResponse>("/v1/enrollment", {
        method: "POST",
        body: form,
      });
      setResult(res);
      const updated = await apiRequest<UserProfile>("/v1/me");
      setUser(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Enrollment failed.");
    } finally {
      setSubmitting(false);
    }
  }

  if (loadingUser) {
    return <div className="py-16 text-center text-sm text-slate-400">Checking session…</div>;
  }

  if (!user) {
    return (
      <div className="card mx-auto max-w-lg space-y-4 p-8 text-center">
        <AlertCircle className="mx-auto h-10 w-10 text-amber-400" />
        <h1 className="text-2xl font-semibold text-white">Sign in required</h1>
        <p className="text-sm text-slate-400">
          Enrollment requires an active authenticated session (within the last 10 minutes).
        </p>
        <div className="flex justify-center gap-3 pt-2">
          <Link href="/signup" className="btn-primary">
            Create Account
          </Link>
          <Link href="/login" className="btn-secondary">
            Sign In
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-bold text-white">Guided face enrollment</h1>
        <p className="mt-1 text-sm text-slate-400">
          Enrolling for <span className="font-medium text-slate-200">{user.email}</span>. Raw
          frames are discarded after encrypted 128-D embeddings are created.
        </p>
      </div>

      <div className="grid gap-8 lg:grid-cols-5">
        <div className="lg:col-span-3 space-y-4">
          <CameraCapture
            ref={cameraRef}
            onStatusChange={setCameraReady}
            hint={
              allCaptured
                ? "All 3 poses captured — submit to save encrypted templates."
                : STEPS[currentStepIdx].hint
            }
          />
          <div className="flex flex-wrap gap-3">
            {!allCaptured ? (
              <button
                type="button"
                onClick={() => void captureNext()}
                disabled={!cameraReady}
                className="btn-primary"
              >
                <Camera className="h-4 w-4" />
                Capture {STEPS[currentStepIdx].title} ({captured.length + 1}/{STEPS.length})
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void submitEnrollment()}
                disabled={submitting}
                className="btn-primary"
              >
                {submitting ? "Encrypting & saving…" : "Submit Enrollment"}
              </button>
            )}
            {captured.length > 0 && (
              <button type="button" onClick={resetCaptures} className="btn-secondary">
                <Trash2 className="h-4 w-4" /> Retake
              </button>
            )}
          </div>
        </div>

        <div className="lg:col-span-2 space-y-4">
          <div className="card p-5 space-y-3">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Capture checklist
            </h2>
            {STEPS.map((step, idx) => {
              const done = idx < captured.length;
              return (
                <div
                  key={step.key}
                  className={`flex items-center justify-between rounded-xl border px-3.5 py-2.5 text-sm ${
                    done
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                      : idx === currentStepIdx
                        ? "border-sky-500/40 bg-sky-500/10 text-sky-200"
                        : "border-slate-800 bg-slate-950/40 text-slate-400"
                  }`}
                >
                  <span>
                    {idx + 1}. {step.title}
                  </span>
                  {done && <CheckCircle2 className="h-4 w-4 text-emerald-400" />}
                </div>
              );
            })}

            {captured.length > 0 && (
              <div className="grid grid-cols-3 gap-2 pt-2">
                {captured.map((item) => (
                  <div
                    key={item.url}
                    className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950"
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={item.url}
                      alt={item.key}
                      className="aspect-square w-full -scale-x-100 object-cover"
                    />
                  </div>
                ))}
              </div>
            )}
          </div>

          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
              {formatReason(error)}
            </div>
          )}

          {result && (
            <div className="card space-y-3 border-emerald-500/40 bg-emerald-500/5 p-5">
              <div className="flex items-center gap-2 font-semibold text-emerald-300">
                <CheckCircle2 className="h-5 w-5" /> Enrollment saved!
              </div>
              <p className="text-xs text-slate-300">
                Stored {result.enrolled_count} encrypted templates ({result.model_version}).
                Poses: {result.poses.join(", ")}.
              </p>
              <div className="flex gap-2 pt-1">
                <Link href="/account" className="btn-secondary !text-xs">
                  View My Account
                </Link>
                <Link href="/login" className="btn-primary !text-xs">
                  Test Face Login
                </Link>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
