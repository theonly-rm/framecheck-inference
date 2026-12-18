import { NextResponse } from "next/server";
import { inferenceTargets } from "../_lib/processing";

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const targets = inferenceTargets(request);
  const directUploadUrl =
    targets.remote && targets.remote.startsWith("https://")
      ? targets.remote.replace(/\/$/, "")
      : null;

  return NextResponse.json({
    app: "Framecheck",
    ...targets,
    directUploadUrl,
    uploadRetention: "temporary; deleted when analysis finishes",
  });
}
