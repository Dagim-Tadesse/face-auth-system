export const API_BASE = "/api-proxy";

export interface UserProfile {
  id: string;
  email: string;
  display_name: string;
  role: "user" | "admin";
  has_face_enrolled: boolean;
  enrolled_poses: string[];
  consent_version: string | null;
  created_at: string;
}

export interface AuthResponse {
  user: UserProfile;
  csrf_token: string;
}

export interface AttemptItem {
  id: string;
  method: string;
  result: string;
  reason: string;
  similarity: number | null;
  liveness_score: number | null;
  latency_ms: number | null;
  ip_address: string | null;
  created_at: string;
}

export interface ChallengeResponse {
  challenge_id: string;
  instruction: "turn_left" | "turn_right";
  instruction_text: string;
  expires_in_seconds: number;
  min_frames: number;
  max_frames: number;
}

export interface VerifyResponse {
  verified: boolean;
  reason: string;
  similarity: number | null;
  liveness_score: number | null;
  latency_ms: number;
  user: UserProfile | null;
  csrf_token: string | null;
}

export interface FrameQualityFeedback {
  index: number;
  ok: boolean;
  pose: string | null;
  reason: string | null;
  sharpness?: number | null;
  brightness?: number | null;
  contrast?: number | null;
  face_area_ratio?: number | null;
}

export interface EnrollmentResponse {
  enrolled_count: number;
  model_version: string;
  poses: string[];
  frames: FrameQualityFeedback[];
}

export interface AdminMetrics {
  total_users: number;
  enrolled_users: number;
  total_attempts: number;
  successful_attempts: number;
  failed_attempts: number;
  spoof_rejections: number;
  lockouts: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  recent_attempts: Array<AttemptItem & { user_id: string | null }>;
  recent_audit_events: Array<{
    id: string;
    actor_id: string | null;
    action: string;
    target: string | null;
    details: string | null;
    ip_address: string | null;
    created_at: string;
  }>;
  users: Array<{
    id: string;
    email: string;
    display_name: string;
    role: string;
    is_active: boolean;
    has_face_enrolled: boolean;
    template_count: number;
    created_at: string;
  }>;
}

export interface BenchmarkCurvePoint {
  threshold: number;
  far: number;
  frr: number;
}

export interface BenchmarkModelMetrics {
  eer: number;
  eer_threshold: number;
  default_threshold: number;
  far_at_default: number;
  frr_at_default: number;
  genuine_pairs: number;
  impostor_pairs: number;
  genuine_mean: number;
  genuine_std: number;
  impostor_mean: number;
  impostor_std: number;
  curve: BenchmarkCurvePoint[];
}

export interface PublicBenchmark {
  identities: number;
  total_images: number;
  valid_images: number;
  skipped_images: number;
  latency_ms: { p50: number; p95: number; mean: number };
  v2_sface_cosine: BenchmarkModelMetrics;
  v1_raw_pixels_cosine: BenchmarkModelMetrics;
  note: string;
}

export function getCsrfCookie(): string {
  if (typeof document === "undefined") return "";
  const match = document.cookie.match(/(?:^|; )facegate_csrf=([^;]*)/);
  return match ? decodeURIComponent(match[1]) : "";
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const method = (options.method || "GET").toUpperCase();
  const headers = new Headers(options.headers || {});
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    const csrf = getCsrfCookie();
    if (csrf && !headers.has("X-CSRF-Token")) {
      headers.set("X-CSRF-Token", csrf);
    }
  }
  const resp = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    credentials: "include",
    cache: "no-store",
  });

  if (resp.status === 204) {
    return undefined as T;
  }

  const text = await resp.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }

  if (!resp.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data
        ? (data as { detail: unknown }).detail
        : `Request failed (${resp.status})`;
    const message =
      typeof detail === "string"
        ? detail
        : detail && typeof detail === "object" && "message" in detail
          ? String((detail as { message: unknown }).message)
          : JSON.stringify(detail);
    const err = new Error(message) as Error & { status?: number; payload?: unknown };
    err.status = resp.status;
    err.payload = data;
    throw err;
  }

  return data as T;
}

export function formatReason(reason: string): string {
  const map: Record<string, string> = {
    verified: "Identity & liveness verified",
    spoof_detected: "Blocked by passive anti-spoof check",
    challenge_failed: "Head-turn challenge movement not detected",
    inconsistent_face_across_frames: "Different face detected across submitted frames",
    no_face_detected: "No face detected in frame",
    multiple_faces_detected: "Multiple faces detected — keep only one face in view",
    too_blurry: "Frame too blurry — hold steady and improve lighting",
    too_dark: "Lighting too dark",
    too_bright: "Lighting too bright / overexposed",
    low_contrast: "Image contrast too low",
    face_too_small: "Move closer to the camera",
    face_out_of_frame: "Keep your full face inside the guide oval",
    verification_failed: "Face did not match the claimed account",
    similarity_below_threshold: "Face did not match the claimed account",
    password_verified: "Password login succeeded",
    invalid_credentials: "Invalid email or password",
    account_locked: "Temporarily locked due to failed attempts",
  };
  return map[reason] || reason.replaceAll("_", " ");
}
