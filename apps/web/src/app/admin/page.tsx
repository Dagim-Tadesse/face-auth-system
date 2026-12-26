"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ShieldAlert, RefreshCw } from "lucide-react";
import { apiRequest, formatReason, type AdminMetrics } from "@/lib/api";

export default function AdminPage() {
  const [metrics, setMetrics] = useState<AdminMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const data = await apiRequest<AdminMetrics>("/v1/admin/metrics");
      setMetrics(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Admin access required.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
  }, []);

  if (loading) {
    return <div className="py-16 text-center text-sm text-slate-400">Loading admin dashboard…</div>;
  }

  if (error || !metrics) {
    return (
      <div className="card mx-auto max-w-lg space-y-4 p-8 text-center">
        <ShieldAlert className="mx-auto h-10 w-10 text-rose-400" />
        <h1 className="text-2xl font-semibold text-white">Admin access required</h1>
        <p className="text-sm text-slate-400">
          {error || "Sign in with an administrator account to view telemetry and audit logs."}
        </p>
        <p className="text-xs text-slate-500">
          Tip: configure <code>BOOTSTRAP_ADMIN_EMAIL</code> and{" "}
          <code>BOOTSTRAP_ADMIN_PASSWORD</code> in <code>.env</code> to seed an admin account.
        </p>
        <Link href="/login" className="btn-primary inline-flex">
          Sign In
        </Link>
      </div>
    );
  }

  const cards = [
    ["Total Users", metrics.total_users, `${metrics.enrolled_users} enrolled`],
    ["Auth Attempts", metrics.total_attempts, `${metrics.successful_attempts} succeeded`],
    ["Spoof Rejections", metrics.spoof_rejections, "MiniFASNetV2 + challenge"],
    ["Lockouts", metrics.lockouts, `${metrics.failed_attempts} failed attempts`],
    [
      "Latency p50 / p95",
      metrics.latency_p50_ms !== null ? `${metrics.latency_p50_ms.toFixed(0)} ms` : "—",
      metrics.latency_p95_ms !== null ? `p95: ${metrics.latency_p95_ms.toFixed(0)} ms` : "No samples",
    ],
  ];

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white">Admin Dashboard</h1>
          <p className="mt-1 text-sm text-slate-400">
            Live verification telemetry, spoof rejections, lockouts, and immutable audit trail.
          </p>
        </div>
        <button type="button" onClick={() => void load()} className="btn-secondary !text-xs">
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {cards.map(([label, val, sub]) => (
          <div key={String(label)} className="card p-5">
            <div className="text-xs uppercase tracking-wider text-slate-400">{label}</div>
            <div className="mt-2 text-2xl font-bold text-white">{val}</div>
            <div className="mt-1 text-xs text-slate-500">{sub}</div>
          </div>
        ))}
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Recent Attempts */}
        <div className="card overflow-hidden">
          <div className="border-b border-slate-800 px-5 py-4">
            <h2 className="font-semibold text-white">Recent auth attempts</h2>
          </div>
          <div className="max-h-96 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/80 uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Result</th>
                  <th className="px-4 py-2.5">Method</th>
                  <th className="px-4 py-2.5">Reason</th>
                  <th className="px-4 py-2.5">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {metrics.recent_attempts.map((a) => (
                  <tr key={a.id} className="text-slate-300">
                    <td className="px-4 py-2.5 font-medium">{a.result}</td>
                    <td className="px-4 py-2.5 capitalize">{a.method}</td>
                    <td className="px-4 py-2.5 text-slate-400">{formatReason(a.reason)}</td>
                    <td className="whitespace-nowrap px-4 py-2.5 text-slate-500">
                      {new Date(a.created_at).toLocaleTimeString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Audit Events */}
        <div className="card overflow-hidden">
          <div className="border-b border-slate-800 px-5 py-4">
            <h2 className="font-semibold text-white">Audit log</h2>
          </div>
          <div className="max-h-96 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/80 uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Action</th>
                  <th className="px-4 py-2.5">Details</th>
                  <th className="px-4 py-2.5">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {metrics.recent_audit_events.map((e) => (
                  <tr key={e.id} className="text-slate-300">
                    <td className="px-4 py-2.5 font-mono text-sky-300">{e.action}</td>
                    <td className="px-4 py-2.5 text-slate-400">{e.details || "—"}</td>
                    <td className="whitespace-nowrap px-4 py-2.5 text-slate-500">
                      {new Date(e.created_at).toLocaleTimeString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Users Table */}
      <div className="card overflow-hidden">
        <div className="border-b border-slate-800 px-5 py-4">
          <h2 className="font-semibold text-white">Registered accounts (no biometrics exposed)</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-950/80 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-5 py-3">User</th>
                <th className="px-5 py-3">Email</th>
                <th className="px-5 py-3">Role</th>
                <th className="px-5 py-3">Templates</th>
                <th className="px-5 py-3">Joined</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {metrics.users.map((u) => (
                <tr key={u.id} className="text-slate-300">
                  <td className="px-5 py-3 font-medium text-white">{u.display_name}</td>
                  <td className="px-5 py-3 text-slate-400">{u.email}</td>
                  <td className="px-5 py-3 capitalize">{u.role}</td>
                  <td className="px-5 py-3">{u.template_count}</td>
                  <td className="px-5 py-3 text-xs text-slate-500">
                    {new Date(u.created_at).toLocaleDateString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
