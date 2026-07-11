import { useEffect, useRef, useState } from "react";
import { getHealth, listDocuments, ingestPdf, streamQuery } from "./api.js";

function Sources({ sources }) {
  if (!sources?.length) return null;
  return (
    <div className="sources">
      <div className="sources-label">Sources</div>
      <ul>
        {sources.map((s, i) => (
          <li key={i}>
            <span className="chip">
              {s.source} · p.{s.page ?? "?"}
            </span>
            <span className="snippet">{s.snippet}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [docs, setDocs] = useState([]);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");
  const fileRef = useRef(null);
  const endRef = useRef(null);

  async function refresh() {
    try {
      setHealth(await getHealth());
      setDocs(await listDocuments());
    } catch {
      setHealth(null);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadMsg(`Ingesting ${file.name} …`);
    try {
      const res = await ingestPdf(file);
      setUploadMsg(
        `✓ ${res.source}: ${res.num_pages} pages → ${res.indexed} chunks indexed`
      );
      await refresh();
    } catch (err) {
      setUploadMsg(`✗ ${err.message}`);
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function handleAsk(e) {
    e.preventDefault();
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);

    setMessages((m) => [...m, { role: "user", text: question }]);
    const assistantIdx = messages.length + 1;
    setMessages((m) => [...m, { role: "assistant", text: "", sources: [] }]);

    await streamQuery(question, {
      onSources: (sources) =>
        setMessages((m) => {
          const copy = [...m];
          if (copy[assistantIdx]) copy[assistantIdx] = { ...copy[assistantIdx], sources };
          return copy;
        }),
      onToken: (tok) =>
        setMessages((m) => {
          const copy = [...m];
          if (copy[assistantIdx])
            copy[assistantIdx] = { ...copy[assistantIdx], text: copy[assistantIdx].text + tok };
          return copy;
        }),
      onDone: () => setBusy(false),
      onError: (err) =>
        setMessages((m) => {
          const copy = [...m];
          if (copy[assistantIdx])
            copy[assistantIdx] = {
              ...copy[assistantIdx],
              text: `⚠️ ${err.message}. Is the backend running and Ollama up?`,
            };
          return copy;
        }),
    });
    setBusy(false);
  }

  const ollamaDown = health && !health.ollama_reachable;

  return (
    <div className="app">
      <aside className="sidebar">
        <h1>📊 Financial RAG</h1>
        <p className="tagline">Ask questions across your financial PDFs.</p>

        <div className="card">
          <label className="upload-btn">
            {uploading ? "Uploading…" : "＋ Upload PDF"}
            <input
              ref={fileRef}
              type="file"
              accept="application/pdf"
              onChange={handleUpload}
              disabled={uploading}
              hidden
            />
          </label>
          {uploadMsg && <div className="upload-msg">{uploadMsg}</div>}
        </div>

        <div className="card">
          <div className="card-title">Indexed documents ({docs.length})</div>
          {docs.length === 0 && <div className="muted">No documents yet.</div>}
          <ul className="doc-list">
            {docs.map((d) => (
              <li key={d.doc_id}>
                <span className="doc-name">{d.source}</span>
                <span className="doc-pages">{d.num_pages}p</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="card status">
          <div className="card-title">Status</div>
          {health ? (
            <ul className="status-list">
              <li>
                <span className={`dot ${health.ollama_reachable ? "ok" : "bad"}`} />
                Ollama {health.ollama_reachable ? "connected" : "unreachable"}
              </li>
              <li className="muted">LLM: {health.llm_model}</li>
              <li className="muted">Embed: {health.embed_model}</li>
            </ul>
          ) : (
            <div className="muted">Backend offline.</div>
          )}
        </div>
      </aside>

      <main className="chat">
        {ollamaDown && (
          <div className="banner">
            Ollama isn't reachable at <code>{health.ollama_base_url}</code>. Start it with{" "}
            <code>ollama serve</code> and pull the models (see README).
          </div>
        )}

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <h2>Ask about your financial documents</h2>
              <p>e.g. “What was total revenue in FY2024 and how did it change YoY?”</p>
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              <div className="bubble">
                {m.text || (m.role === "assistant" && busy ? <span className="cursor">▋</span> : "")}
              </div>
              {m.role === "assistant" && <Sources sources={m.sources} />}
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <form className="composer" onSubmit={handleAsk}>
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about your financial PDFs…"
            disabled={busy}
          />
          <button type="submit" disabled={busy || !input.trim()}>
            {busy ? "…" : "Ask"}
          </button>
        </form>
      </main>
    </div>
  );
}
