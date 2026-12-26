"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ShieldCheck } from "lucide-react";
import { apiRequest, type AuthResponse } from "@/lib/api";

export default function SignupPage() {
  const router = useRouter();
  const [displayName, setDisplayName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [consent, setConsent] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (!consent) {
      setError("Please confirm biometric consent to continue.");
      return;
    }
    setLoading(true);
    try {
      await apiRequest<AuthResponse>("/v1/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          display_name: displayName,
          email,
          password,
          consent_accepted: consent,
          consent_version: "1.0",
        }),
      });
      router.push("/enroll");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Registration failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-lg space-y-6">
      <div className="text-center">
        <h1 className="text-3xl font-bold text-white">Create your account</h1>
        <p className="mt-2 text-sm text-slate-400">
          Set up a fallback password first, review what is stored, then enroll your face.
        </p>
      </div>

      <form onSubmit={onSubmit} className="card space-y-5 p-6 sm:p-8">
        <div>
          <label className="mb-1.5 block text-sm font-medium text-slate-200">
            Display name
          </label>
          <input
            type="text"
            required
            minLength={2}
            value={displayName}
            onChange={(e) => setDisplayName(e.target.value)}
            placeholder="Alex Rivera"
            className="input"
          />
        </div>

        <div>
          <label className="mb-1.5 block text-sm font-medium text-slate-200">
            Email address
          </label>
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
          <label className="mb-1.5 block text-sm font-medium text-slate-200">
            Fallback password
          </label>
          <input
            type="password"
            required
            minLength={10}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="At least 10 characters"
            className="input"
          />
          <p className="mt-1 text-xs text-slate-500">
            Hashed with Argon2id. Always available if camera login fails.
          </p>
        </div>

        <div className="rounded-xl border border-sky-500/20 bg-sky-500/5 p-4 text-xs leading-relaxed text-slate-300">
          <div className="mb-1.5 flex items-center gap-1.5 font-semibold text-sky-300">
            <ShieldCheck className="h-4 w-4" /> Plain-language biometric consent (v1.0)
          </div>
          <ul className="list-disc space-y-1 pl-4 text-slate-400">
            <li>We extract numerical 128-D face vectors (embeddings) for login verification.</li>
            <li>Raw camera images are processed in memory and immediately discarded.</li>
            <li>Templates are encrypted with AES-256-GCM before being stored in the database.</li>
            <li>You can permanently delete your face templates anytime from My Account.</li>
          </ul>
          <label className="mt-3 flex cursor-pointer items-start gap-2.5 text-slate-200">
            <input
              type="checkbox"
              checked={consent}
              onChange={(e) => setConsent(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 text-sky-500"
            />
            <span>I consent to encrypted processing and storage of my face templates.</span>
          </label>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-300">
            {error}
          </div>
        )}

        <button type="submit" disabled={loading} className="btn-primary w-full">
          {loading ? "Creating account…" : "Create Account & Continue"}
        </button>

        <p className="text-center text-xs text-slate-400">
          Already registered?{" "}
          <Link href="/login" className="text-sky-400 hover:underline">
            Sign in here
          </Link>
        </p>
      </form>
    </div>
  );
}
