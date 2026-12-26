"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AlertCircle, LogOut, RefreshCw, ShieldCheck, Trash2 } from "lucide-react";
import {
  apiRequest,
  formatReason,
  type AttemptItem,
  type UserProfile,
} from "@/lib/api";

export default function AccountPage() {
  const router = useRouter();
  const [user, setUser] = useState<UserProfile | null>(null);
  const [attempts, setAttempts] = useState<AttemptItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const me = await apiRequest<UserProfile>("/v1/me");
      setUser(me);
      const history = await apiRequest<AttemptItem[]>("/v1/me/attempts?limit=30");
      setAttempts(history);
    } catch {
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function deleteFaceData() {
    if (!confirm("Permanently delete your encrypted face templates? You can still sign in with your password.")) {
      return;
    }
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await apiRequest<{ deleted_templates: number }>("/v1/enrollment", {
        method: "DELETE",
      });
      setMessage(`Deleted ${res.deleted_templates} encrypted face template(s).`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete face data.");
    } finally {
      setBusy(false);
    }
  }

  async function logout() {
    setBusy(true);
    try {
      await apiRequest<void>("/v1/auth/logout", { method: "POST" });
      router.push("/");
    } catch {
      setUser(null);
    } finally {
      setBusy(false);
    }
  }

  if (loading) {
    return <div className="py-16 text-center text-sm text-slate-400">Loading account…</div>;
  }

  if (!user) {
    return (
      <div className="card mx-auto max-w-lg space-y-4 p-8 text-center">
        <AlertCircle className="mx-auto h-10 w-10 text-amber-400" />
        <h1 className="text-2xl font-semibold text-white">Not signed in</h1>
        <p className="text-sm text-slate-400">
          Sign in with your face or password to view your authentication history and biometric controls.
        </p>
        <div className="flex justify-center gap-3 pt-2">
          <Link href="/login" className="btn-primary">
            Sign In
          </Link>
          <Link href="/signup" className="btn-secondary">
            Create Account
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white">{user.display_name}</h1>
          <p className="mt-1 text-sm text-slate-400">
            {user.email} · Role: <span className="capitalize text-slate-200">{user.role}</span> ·
            Consent v{user.consent_version || "n/a"}
          </p>
        </div>
        <button type="button" onClick={() => void logout()} disabled={busy} className="btn-secondary">
          <LogOut className="h-4 w-4" /> Sign Out
        </button>
      </div>

      {/* Biometric Status Card */}
      <div className="card flex flex-wrap items-center justify-between gap-6 p-6">
        <div className="space-y-1.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldCheck
              className={`h-5 w-5 ${user.has_face_enrolled ? "text-emerald-400" : "text-amber-400"}`}
            />
            {user.has_face_enrolled ? "Face verification active" : "No face templates enrolled"}
          </div>
          <p className="text-xs text-slate-400">
            {user.has_face_enrolled
              ? `Encrypted poses stored: ${user.enrolled_poses.join(", ")} (AES-256-GCM)`
              : "Enroll your face to enable 1:1 biometric login with liveness checks."}
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <Link href="/enroll" className="btn-primary !text-xs">
            <RefreshCw className="h-4 w-4" />
            {user.has_face_enrolled ? "Re-enroll Face" : "Enroll Face"}
          </Link>
          {user.has_face_enrolled && (
            <button
              type="button"
              onClick={() => void deleteFaceData()}
              disabled={busy}
              className="btn-danger !text-xs"
            >
              <Trash2 className="h-4 w-4" /> Delete My Face Data
            </button>
          )}
        </div>
      </div>

      {message && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      {/* Login History */}
      <div className="card overflow-hidden">
        <div className="border-b border-slate-800 px-6 py-4">
          <h2 className="text-lg font-semibold text-white">Recent sign-in history</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-950/70 text-xs uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-6 py-3">Time</th>
                <th className="px-6 py-3">Method</th>
                <th className="px-6 py-3">Result</th>
                <th className="px-6 py-3">Details</th>
                <th className="px-6 py-3">Similarity</th>
                <th className="px-6 py-3">Liveness</th>
                <th className="px-6 py-3">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {attempts.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-6 py-8 text-center text-slate-500">
                    No authentication attempts recorded yet.
                  </td>
                </tr>
              ) : (
                attempts.map((a) => (
                  <tr key={a.id} className="text-slate-300">
                    <td className="whitespace-nowrap px-6 py-3 text-xs text-slate-400">
                      {new Date(a.created_at).toLocaleString()}
                    </td>
                    <td className="px-6 py-3 capitalize">{a.method}</td>
                    <td className="px-6 py-3">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
                          a.result === "success"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : a.result === "spoof"
                              ? "bg-amber-500/15 text-amber-300"
                              : "bg-rose-500/15 text-rose-300"
                        }`}
                      >
                        {a.result}
                      </span>
                    </td>
                    <td className="px-6 py-3 text-xs text-slate-400">{formatReason(a.reason)}</td>
                    <td className="px-6 py-3 text-xs">
                      {a.similarity !== null ? a.similarity.toFixed(3) : "—"}
                    </td>
                    <td className="px-6 py-3 text-xs">
                      {a.liveness_score !== null ? a.liveness_score.toFixed(2) : "—"}
                    </td>
                    <td className="px-6 py-3 text-xs">
                      {a.latency_ms !== null ? `${a.latency_ms.toFixed(0)} ms` : "—"}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
