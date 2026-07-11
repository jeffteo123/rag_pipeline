// Thin client for the FastAPI backend. Requests are same-origin thanks to the
// Vite dev proxy (see vite.config.js).

export async function getHealth() {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error("health check failed");
  return res.json();
}

export async function listDocuments() {
  const res = await fetch("/api/documents");
  if (!res.ok) throw new Error("failed to list documents");
  return res.json();
}

export async function ingestPdf(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/ingest", { method: "POST", body: form });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(detail.detail || "ingestion failed");
  }
  return res.json();
}

// Streams the answer via SSE-over-fetch. Calls the provided callbacks as
// events arrive. The backend emits `sources`, then many `token`, then `done`.
export async function streamQuery(question, { onSources, onToken, onDone, onError }) {
  try {
    const res = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok || !res.body) throw new Error("query failed");

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE frames are separated by a blank line.
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let event = "message";
        let data = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data += line.slice(5).trim();
        }
        if (!data) continue;
        const payload = JSON.parse(data);
        if (event === "sources") onSources?.(payload);
        else if (event === "token") onToken?.(payload);
        else if (event === "done") onDone?.();
      }
    }
    onDone?.();
  } catch (err) {
    onError?.(err);
  }
}
