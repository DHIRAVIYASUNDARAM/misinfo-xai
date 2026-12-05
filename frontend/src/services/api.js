const DEFAULT_API_BASE =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://127.0.0.1:5000";

export async function fetchHealth(signal) {
  const response = await fetch(`${DEFAULT_API_BASE}/health`, {
    method: "GET",
    signal,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Health check failed (HTTP ${response.status}).`);
  }
  return data;
}

export async function analyzeContent({ claimText = "", imageFile = null, signal } = {}) {
  const trimmedClaim = (claimText || "").trim();
  if (!trimmedClaim && !imageFile) {
    throw new Error("Enter a claim or upload an image before running analysis.");
  }

  const formData = new FormData();
  if (trimmedClaim) {
    formData.append("claim_text", trimmedClaim);
  }
  if (imageFile) {
    formData.append("image", imageFile);
  }

  let response;
  try {
    response = await fetch(`${DEFAULT_API_BASE}/api/analyze`, {
      method: "POST",
      body: formData,
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      throw err;
    }
    throw new Error(
      `Cannot reach Flask backend at ${DEFAULT_API_BASE}. Ensure backend/app.py is running and CORS is enabled.`
    );
  }

  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `Analysis request failed (HTTP ${response.status}).`);
  }

  return payload;
}