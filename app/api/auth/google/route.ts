import { randomBytes } from "node:crypto";
import { NextResponse } from "next/server";
import {
  authConfigStatus,
  cookieOptions,
  createOAuthStateToken,
  OAUTH_STATE_COOKIE,
  pkceChallenge,
  requestOrigin,
} from "../../../../lib/auth";

export const dynamic = "force-dynamic";

function safeNextPath(raw: string | null): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//")) return "/";
  return raw;
}

export async function GET(request: Request) {
  const origin = requestOrigin(request);
  const status = authConfigStatus();
  const nextPath = safeNextPath(new URL(request.url).searchParams.get("next"));

  if (!status.googleConfigured) {
    const errUrl = new URL(nextPath, origin);
    errUrl.searchParams.set("auth_error", `Google OAuth requires ${status.googleMissing.join(", ")} on the server.`);
    return NextResponse.redirect(errUrl);
  }

  const state = randomBytes(24).toString("base64url");
  const codeVerifier = randomBytes(32).toString("base64url");
  const stateToken = createOAuthStateToken(state, codeVerifier, nextPath);
  if (!stateToken) {
    const errUrl = new URL(nextPath, origin);
    errUrl.searchParams.set("auth_error", "AUTH_SECRET is missing on the server.");
    return NextResponse.redirect(errUrl);
  }

  const googleUrl = new URL("https://accounts.google.com/o/oauth2/v2/auth");
  googleUrl.searchParams.set("client_id", process.env.GOOGLE_CLIENT_ID!.trim());
  googleUrl.searchParams.set("redirect_uri", `${origin}/api/auth/google/callback`);
  googleUrl.searchParams.set("response_type", "code");
  googleUrl.searchParams.set("scope", "openid email profile");
  googleUrl.searchParams.set("state", state);
  googleUrl.searchParams.set("code_challenge", pkceChallenge(codeVerifier));
  googleUrl.searchParams.set("code_challenge_method", "S256");
  googleUrl.searchParams.set("prompt", "select_account");

  const response = NextResponse.redirect(googleUrl);
  response.cookies.set(OAUTH_STATE_COOKIE, stateToken, cookieOptions(60 * 10));
  return response;
}
