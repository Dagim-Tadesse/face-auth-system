"use client";

import { useCallback, useEffect, useImperativeHandle, useRef, useState, forwardRef } from "react";
import { Camera, CameraOff } from "lucide-react";

export interface CameraHandle {
  captureBlob: () => Promise<Blob | null>;
  captureBurst: (count: number, intervalMs: number) => Promise<Blob[]>;
  isReady: boolean;
}

interface CameraCaptureProps {
  hint?: string;
  active?: boolean;
  onStatusChange?: (ready: boolean) => void;
}

export const CameraCapture = forwardRef<CameraHandle, CameraCaptureProps>(
  function CameraCapture({ hint, active = true, onStatusChange }, ref) {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const streamRef = useRef<MediaStream | null>(null);
    const [ready, setReady] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const stopStream = useCallback(() => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      setReady(false);
      onStatusChange?.(false);
    }, [onStatusChange]);

    const startStream = useCallback(async () => {
      setError(null);
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        setError("Camera API unavailable in this browser. Use HTTPS or localhost.");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setReady(true);
        onStatusChange?.(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Could not access camera.";
        setError(`Camera permission denied or unavailable: ${msg}`);
        setReady(false);
        onStatusChange?.(false);
      }
    }, [onStatusChange]);

    useEffect(() => {
      if (active) {
        void startStream();
      } else {
        stopStream();
      }
      return () => stopStream();
    }, [active, startStream, stopStream]);

    const captureBlob = useCallback(async (): Promise<Blob | null> => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < 2) return null;
      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      // Draw unmirrored frame so server landmark yaw direction stays consistent
      ctx.drawImage(video, 0, 0, w, h);
      return await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.9)
      );
    }, []);

    const captureBurst = useCallback(
      async (count: number, intervalMs: number): Promise<Blob[]> => {
        const blobs: Blob[] = [];
        for (let i = 0; i < count; i++) {
          const blob = await captureBlob();
          if (blob) blobs.push(blob);
          if (i < count - 1) {
            await new Promise((r) => setTimeout(r, intervalMs));
          }
        }
        return blobs;
      },
      [captureBlob]
    );

    useImperativeHandle(
      ref,
      () => ({
        captureBlob,
        captureBurst,
        isReady: ready,
      }),
      [captureBlob, captureBurst, ready]
    );

    return (
      <div className="relative overflow-hidden rounded-2xl border border-slate-800 bg-slate-950">
        <div className="relative aspect-[4/3] w-full">
          <video
            ref={videoRef}
            playsInline
            muted
            className="h-full w-full -scale-x-100 object-cover"
          />

          {/* Face alignment oval overlay */}
          {ready && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="h-[68%] w-[44%] rounded-[50%] border-2 border-dashed border-sky-400/80 shadow-[0_0_0_9999px_rgba(7,11,20,0.45)]" />
            </div>
          )}

          {!ready && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center text-slate-400">
              {error ? (
                <>
                  <CameraOff className="h-10 w-10 text-rose-400" />
                  <p className="max-w-xs text-sm text-rose-300">{error}</p>
                  <button type="button" onClick={() => void startStream()} className="btn-secondary !text-xs">
                    Retry Camera
                  </button>
                </>
              ) : (
                <>
                  <Camera className="h-10 w-10 animate-pulse text-sky-400" />
                  <p className="text-sm">Starting browser camera…</p>
                </>
              )}
            </div>
          )}

          {hint && ready && (
            <div className="pointer-events-none absolute inset-x-4 bottom-4 rounded-xl border border-slate-700/70 bg-slate-950/85 px-4 py-2 text-center text-sm font-medium text-sky-200 backdrop-blur">
              {hint}
            </div>
          )}
        </div>
        <canvas ref={canvasRef} className="hidden" />
      </div>
    );
  }
);
