import { NextResponse } from "next/server";
import { authConfigStatus, cookieOptions, getServerSession, SESSION_COOKIE } from "../../../../lib/auth";

export const dynamic = "force-dynamic";

export async function GET() {
  const user = await getServerSession();
  const status = authConfigStatus();
  return NextResponse.json({
    user,
    providers: {
      google: status.googleConfigured,
      email: status.emailConfigured,
    },
    missingEnv: {
      google: status.googleMissing,
      email: status.emailMissing,
    },
  });
}

export async function DELETE() {
  const response = NextResponse.json({ ok: true });
  response.cookies.set(SESSION_COOKIE, "", cookieOptions(0));
  return response;
}
