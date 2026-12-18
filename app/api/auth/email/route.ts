import { cookies } from "next/headers";
import { NextResponse } from "next/server";
import {
  authConfigStatus,
  cookieOptions,
  createEmailChallengeToken,
  createSessionToken,
  EMAIL_CHALLENGE_COOKIE,
  generateEmailCode,
  SESSION_COOKIE,
  verifyEmailChallengeToken,
} from "../../../../lib/auth";

export const runtime = "nodejs";

function isValidEmail(email: string): boolean {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

export async function POST(request: Request) {
  const status = authConfigStatus();
  if (!status.emailConfigured) {
    return NextResponse.json(
      { error: `Email auth requires ${status.emailMissing.join(", ")} in environment variables.` },
      { status: 503 }
    );
  }

  let body: { action?: string; email?: string; name?: string; code?: string };
  try {
    body = (await request.json()) as { action?: string; email?: string; name?: string; code?: string };
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const email = (body.email ?? "").trim().toLowerCase();
  if (!isValidEmail(email)) {
    return NextResponse.json({ error: "Enter a valid email address." }, { status: 400 });
  }

  if (body.action === "send_code") {
    const code = generateEmailCode();
    const displayName = (body.name ?? "").trim() || null;
    const challengeToken = createEmailChallengeToken(email, displayName, code);
    if (!challengeToken) {
      return NextResponse.json({ error: "AUTH_SECRET is not configured." }, { status: 503 });
    }

    const from = process.env.AUTH_EMAIL_FROM?.trim() || "Framecheck <onboarding@resend.dev>";
    const resendRes = await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        authorization: `Bearer ${process.env.RESEND_API_KEY!.trim()}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        from,
        to: [email],
        subject: `${code} is your Framecheck sign-in code`,
        text: `Your Framecheck verification code is ${code}. It expires in 10 minutes.\n\nIf you did not request this code, you can ignore this email.`,
      }),
    });

    if (!resendRes.ok) {
      const errBody = await resendRes.text().catch(() => "");
      return NextResponse.json(
        { error: `Could not send verification email (${resendRes.status}). ${errBody.slice(0, 140)}`.trim() },
        { status: 502 }
      );
    }

    const response = NextResponse.json({ sent: true, email });
    response.cookies.set(EMAIL_CHALLENGE_COOKIE, challengeToken, cookieOptions(60 * 10));
    return response;
  }

  if (body.action === "verify_code") {
    const code = (body.code ?? "").trim();
    if (!/^\d{6}$/.test(code)) {
      return NextResponse.json({ error: "Enter the 6-digit code sent to your email." }, { status: 400 });
    }
    const store = await cookies();
    const verification = verifyEmailChallengeToken(store.get(EMAIL_CHALLENGE_COOKIE)?.value, email, code);
    if (!verification) {
      return NextResponse.json({ error: "Verification code expired. Request a new code." }, { status: 400 });
    }
    if (!verification.valid) {
      return NextResponse.json({ error: "Incorrect verification code." }, { status: 400 });
    }

    const user = {
      id: `email:${verification.email}`,
      email: verification.email,
      name: verification.name,
      picture: null,
      provider: "email" as const,
    };
    const sessionToken = createSessionToken(user);
    if (!sessionToken) {
      return NextResponse.json({ error: "AUTH_SECRET is not configured." }, { status: 503 });
    }

    const response = NextResponse.json({ user });
    response.cookies.set(EMAIL_CHALLENGE_COOKIE, "", cookieOptions(0));
    response.cookies.set(SESSION_COOKIE, sessionToken, cookieOptions(60 * 60 * 24 * 7));
    return response;
  }

  return NextResponse.json({ error: "Unsupported email auth action." }, { status: 400 });
}
