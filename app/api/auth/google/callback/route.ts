import { cookies } from "next/headers";
import { NextResponse } from "next/server";
import {
  authConfigStatus,
  cookieOptions,
  createSessionToken,
  OAUTH_STATE_COOKIE,
  requestOrigin,
  SESSION_COOKIE,
  verifyOAuthStateToken,
} from "../../../../../lib/auth";

export const dynamic = "force-dynamic";

function redirectWithError(origin: string, path: string, message: string) {
  const url = new URL(path.startsWith("/") && !path.startsWith("//") ? path : "/", origin);
  url.searchParams.set("auth_error", message);
  const response = NextResponse.redirect(url);
  response.cookies.set(OAUTH_STATE_COOKIE, "", cookieOptions(0));
  return response;
}

export async function GET(request: Request) {
  const origin = requestOrigin(request);
  const url = new URL(request.url);
  const oauthError = url.searchParams.get("error");
  const code = url.searchParams.get("code");
  const returnedState = url.searchParams.get("state");

  const store = await cookies();
  const statePayload = verifyOAuthStateToken(store.get(OAUTH_STATE_COOKIE)?.value);
  const targetPath = statePayload?.redirectTo ?? "/";

  if (oauthError) {
    return redirectWithError(origin, targetPath, `Google sign-in cancelled (${oauthError}).`);
  }
  if (!statePayload || !returnedState || statePayload.state !== returnedState) {
    return redirectWithError(origin, targetPath, "Invalid or expired Google OAuth state. Try signing in again.");
  }
  if (!code) {
    return redirectWithError(origin, targetPath, "Missing authorization code from Google.");
  }

  const status = authConfigStatus();
  if (!status.googleConfigured) {
    return redirectWithError(origin, targetPath, "Google OAuth environment variables are not configured.");
  }

  try {
    const tokenRes = await fetch("https://oauth2.googleapis.com/token", {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        client_id: process.env.GOOGLE_CLIENT_ID!.trim(),
        client_secret: process.env.GOOGLE_CLIENT_SECRET!.trim(),
        code,
        code_verifier: statePayload.codeVerifier,
        grant_type: "authorization_code",
        redirect_uri: `${origin}/api/auth/google/callback`,
      }),
    });

    const tokenJson = (await tokenRes.json()) as { access_token?: string; error_description?: string };
    if (!tokenRes.ok || !tokenJson.access_token) {
      return redirectWithError(origin, targetPath, tokenJson.error_description || "Failed to exchange Google OAuth token.");
    }

    const userRes = await fetch("https://openidconnect.googleapis.com/v1/userinfo", {
      headers: { authorization: `Bearer ${tokenJson.access_token}` },
    });
    const profile = (await userRes.json()) as {
      sub?: string;
      email?: string;
      email_verified?: boolean;
      name?: string;
      picture?: string;
    };

    if (!userRes.ok || !profile.sub || !profile.email) {
      return redirectWithError(origin, targetPath, "Could not fetch verified email profile from Google.");
    }
    if (profile.email_verified === false) {
      return redirectWithError(origin, targetPath, "Your Google email address is not verified.");
    }

    const sessionToken = createSessionToken({
      id: `google:${profile.sub}`,
      email: profile.email,
      name: profile.name ?? null,
      picture: profile.picture ?? null,
      provider: "google",
    });
    if (!sessionToken) {
      return redirectWithError(origin, targetPath, "AUTH_SECRET is missing on the server.");
    }

    const successUrl = new URL(targetPath, origin);
    const response = NextResponse.redirect(successUrl);
    response.cookies.set(OAUTH_STATE_COOKIE, "", cookieOptions(0));
    response.cookies.set(SESSION_COOKIE, sessionToken, cookieOptions(60 * 60 * 24 * 7));
    return response;
  } catch {
    return redirectWithError(origin, targetPath, "Unexpected error while verifying Google sign-in.");
  }
}
