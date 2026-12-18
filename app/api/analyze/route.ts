import { NextResponse } from "next/server";
import { inferenceTargets } from "../_lib/processing";

export const runtime = "nodejs";
export const maxDuration = 60;

export async function POST(request: Request) {
  try {
    const mode = request.headers.get("x-framecheck-processing-mode") === "local_only" ? "local_only" : "configured";
    const targets = inferenceTargets(request);
    if (mode === "local_only" && !targets.local) {
      return NextResponse.json({ error: "Local-only analysis is available only when Framecheck and its inference service run on this computer." }, { status: 403 });
    }
    const service = mode === "local_only" ? targets.local : targets.remote;
    if (!service) {
      return NextResponse.json({ error: "No inference service is configured for this processing mode." }, { status: 503 });
    }
    const form = await request.formData();
    const video = form.get("video");
    if (!(video instanceof File)) return NextResponse.json({ error: "A video file is required." }, { status: 400 });
    if (video.size > 500 * 1024 * 1024) return NextResponse.json({ error: "Video exceeds the 500 MB limit." }, { status: 413 });
    const upstreamHeaders: Record<string, string> = {};
    const authHeader = request.headers.get("authorization");
    if (authHeader) {
      upstreamHeaders.authorization = authHeader;
    }
    const upstream = await fetch(`${service.replace(/\/$/, "")}/analyze`, {
      method: "POST",
      body: form,
      headers: upstreamHeaders,
      signal: AbortSignal.timeout(55_000),
    });
    const body = await upstream.text();
    return new Response(body, { status: upstream.status, headers: {
      "content-type": upstream.headers.get("content-type") ?? "application/json",
      "x-upload-retention": "temporary; deleted when analysis finishes",
    } });
  } catch (error) {
    const message = error instanceof Error && error.name === "TimeoutError" ? "Analysis timed out. Use a smaller video or run the inference service closer to the app." : "Could not reach the inference service.";
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
