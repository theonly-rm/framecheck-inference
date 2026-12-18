import { createHash, createHmac, randomInt, timingSafeEqual } from "node:crypto";
import { cookies } from "next/headers";

export type SessionUser = {
  id: string;
  email: string;
  name: string | null;
  picture: string | null;
  provider: "google" | "email";
};

type SessionPayload = SessionUser & {
  exp: number;
};

type EmailChallengePayload = {
  email: string;
  name: string | null;
  codeHash: string;
  exp: number;
};

type OAuthStatePayload = {
  state: string;
  codeVerifier: string;
  redirectTo: string;
  exp: number;
};

export const SESSION_COOKIE = "framecheck_session";
export const OAUTH_STATE_COOKIE = "framecheck_oauth_state";
export const EMAIL_CHALLENGE_COOKIE = "framecheck_email_challenge";

const SESSION_TTL_SECONDS = 60 * 60 * 24 * 7; // 7 days
const CHALLENGE_TTL_SECONDS = 60 * 10; // 10 minutes

export function authConfigStatus() {
  const authSecret = Boolean(process.env.AUTH_SECRET?.trim());
  const googleClientId = Boolean(process.env.GOOGLE_CLIENT_ID?.trim());
  const googleClientSecret = Boolean(process.env.GOOGLE_CLIENT_SECRET?.trim());
  const resendApiKey = Boolean(process.env.RESEND_API_KEY?.trim());

  const googleMissing: string[] = [];
  if (!authSecret) googleMissing.push("AUTH_SECRET");
  if (!googleClientId) googleMissing.push("GOOGLE_CLIENT_ID");
  if (!googleClientSecret) googleMissing.push("GOOGLE_CLIENT_SECRET");

  const emailMissing: string[] = [];
  if (!authSecret) emailMissing.push("AUTH_SECRET");
  if (!resendApiKey) emailMissing.push("RESEND_API_KEY");

  return {
    googleConfigured: googleMissing.length === 0,
    emailConfigured: emailMissing.length === 0,
    googleMissing,
    emailMissing,
  };
}

function getAuthSecret(): string | null {
  const secret = process.env.AUTH_SECRET?.trim();
  return secret || null;
}

export function cookieOptions(maxAge: number) {
  return {
    httpOnly: true,
    sameSite: "lax" as const,
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge,
  };
}

function signData(data: object, secret: string): string {
  const encoded = Buffer.from(JSON.stringify(data), "utf8").toString("base64url");
  const sig = createHmac("sha256", secret).update(encoded).digest("base64url");
  return `${encoded}.${sig}`;
}

function verifyData<T extends { exp: number }>(token: string | undefined, secret: string): T | null {
  if (!token) return null;
  const parts = token.split(".");
  if (parts.length !== 2) return null;
  const [encoded, sig] = parts;
  if (!encoded || !sig) return null;
  const expected = createHmac("sha256", secret).update(encoded).digest("base64url");
  const actualBuf = Buffer.from(sig, "utf8");
  const expectedBuf = Buffer.from(expected, "utf8");
  if (actualBuf.length !== expectedBuf.length || !timingSafeEqual(actualBuf, expectedBuf)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(encoded, "base64url").toString("utf8")) as T;
    if (typeof parsed.exp !== "number" || Date.now() > parsed.exp) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function createSessionToken(user: SessionUser): string | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  const payload: SessionPayload = {
    ...user,
    exp: Date.now() + SESSION_TTL_SECONDS * 1000,
  };
  return signData(payload, secret);
}

export function verifySessionToken(token: string | undefined): SessionUser | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  const payload = verifyData<SessionPayload>(token, secret);
  if (!payload) return null;
  return {
    id: payload.id,
    email: payload.email,
    name: payload.name,
    picture: payload.picture,
    provider: payload.provider,
  };
}

export async function getServerSession(): Promise<SessionUser | null> {
  const store = await cookies();
  return verifySessionToken(store.get(SESSION_COOKIE)?.value);
}

export function createOAuthStateToken(state: string, codeVerifier: string, redirectTo: string): string | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  const payload: OAuthStatePayload = {
    state,
    codeVerifier,
    redirectTo,
    exp: Date.now() + CHALLENGE_TTL_SECONDS * 1000,
  };
  return signData(payload, secret);
}

export function verifyOAuthStateToken(token: string | undefined): OAuthStatePayload | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  return verifyData<OAuthStatePayload>(token, secret);
}

export function generateEmailCode(): string {
  return String(randomInt(0, 1_000_000)).padStart(6, "0");
}

function hashOtpCode(email: string, code: string, secret: string): string {
  return createHmac("sha256", secret).update(`${email.toLowerCase()}:${code}`).digest("hex");
}

export function createEmailChallengeToken(email: string, name: string | null, code: string): string | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  const payload: EmailChallengePayload = {
    email: email.toLowerCase(),
    name,
    codeHash: hashOtpCode(email, code, secret),
    exp: Date.now() + CHALLENGE_TTL_SECONDS * 1000,
  };
  return signData(payload, secret);
}

export function verifyEmailChallengeToken(
  token: string | undefined,
  email: string,
  code: string
): { valid: boolean; name: string | null; email: string } | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  const payload = verifyData<EmailChallengePayload>(token, secret);
  if (!payload || payload.email !== email.trim().toLowerCase()) return null;
  const actualHash = Buffer.from(hashOtpCode(payload.email, code.trim(), secret), "utf8");
  const expectedHash = Buffer.from(payload.codeHash, "utf8");
  if (actualHash.length !== expectedHash.length || !timingSafeEqual(actualHash, expectedHash)) {
    return { valid: false, name: payload.name, email: payload.email };
  }
  return { valid: true, name: payload.name, email: payload.email };
}

export function pkceChallenge(verifier: string): string {
  return createHash("sha256").update(verifier).digest("base64url");
}

export function requestOrigin(request: Request): string {
  const url = new URL(request.url);
  const proto = request.headers.get("x-forwarded-proto")?.split(",")[0].trim() || url.protocol.replace(":", "");
  const host = request.headers.get("x-forwarded-host")?.split(",")[0].trim() || request.headers.get("host") || url.host;
  return `${proto}://${host}`;
}
