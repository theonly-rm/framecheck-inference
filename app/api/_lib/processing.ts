function isLoopback(url?: string) {
  if (!url) return false;
  try {
    const host = new URL(url).hostname.replace(/^\[|\]$/g, "").toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "::1";
  } catch {
    return false;
  }
}

function isLocalRequest(request: Request) {
  const forwardedHost = request.headers.get("x-forwarded-host")?.split(",")[0].trim();
  const host = forwardedHost ?? request.headers.get("host");
  if (!host) return false;
  try {
    return isLoopback(`http://${host}`);
  } catch {
    return false;
  }
}

export function inferenceTargets(request: Request) {
  const primary = process.env.DEEPFAKE_API_URL;
  const localCandidate = process.env.DEEPFAKE_LOCAL_API_URL ?? (isLoopback(primary) ? primary : undefined);
  const isVercel = Boolean(process.env.VERCEL);
  const local = localCandidate && !isVercel && isLocalRequest(request) && isLoopback(localCandidate) ? localCandidate : undefined;
  const remoteCandidate = process.env.DEEPFAKE_REMOTE_API_URL ?? (!isLoopback(primary) ? primary : undefined);
  const remote = remoteCandidate && !isLoopback(remoteCandidate) ? remoteCandidate : undefined;

  return {
    local,
    remote,
    localOnlyAvailable: Boolean(local),
    remoteInferenceAvailable: Boolean(remote),
    inferenceConfigured: Boolean(local || remote),
  };
}
