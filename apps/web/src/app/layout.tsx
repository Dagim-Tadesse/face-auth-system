import type { Metadata } from "next";
import { Navbar } from "@/components/Navbar";
import "./globals.css";

export const metadata: Metadata = {
  title: "FaceGate — Face Verification Platform",
  description:
    "API-first face verification with anti-spoofing, encrypted biometric storage, audit logs, and a benchmarked recognition pipeline.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <Navbar />
        <main className="mx-auto max-w-6xl px-4 py-10 sm:px-6">{children}</main>
        <footer className="border-t border-slate-900 py-8 text-center text-xs text-slate-500">
          FaceGate v2 — Self-hosted face verification learning platform. Not bank-grade biometric security.
        </footer>
      </body>
    </html>
  );
}
