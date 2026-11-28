import os
import time
import logging
import tempfile
from urllib.parse import unquote
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import rag

logging.basicConfig(
    filename="api.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

app = FastAPI(title="Document Q&A Assistant")

PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Document Q&A Assistant</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", Arial, sans-serif; background: #0f172a; color: #e2e8f0; }
  .app { max-width: 820px; margin: 0 auto; height: 100vh; display: flex; flex-direction: column; padding: 16px; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding-bottom: 14px; border-bottom: 1px solid #1e293b; }
  h1 { font-size: 20px; margin: 0; }
  .doc { font-size: 13px; color: #94a3b8; margin-top: 4px; }
  .upload { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 14px; white-space: nowrap; }
  .upload:hover { background: #334155; }
  #chat { flex: 1; overflow-y: auto; padding: 18px 0; display: flex; flex-direction: column; gap: 14px; }
  .empty { margin: auto; text-align: center; color: #64748b; line-height: 1.7; }
  .msg { max-width: 85%; padding: 12px 15px; border-radius: 12px; line-height: 1.6; white-space: pre-wrap; font-size: 15px; }
  .user { align-self: flex-end; background: #2563eb; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; }
  .meta { font-size: 12px; color: #64748b; margin-top: 8px; }
  details { margin-top: 8px; font-size: 13px; color: #94a3b8; }
  summary { cursor: pointer; }
  .src { background: #0f172a; border-radius: 8px; padding: 9px; margin-top: 6px; white-space: pre-wrap; }
  .score { color: #38bdf8; font-weight: 600; }
  .bar { display: flex; gap: 10px; padding-top: 12px; border-top: 1px solid #1e293b; }
  #q { flex: 1; padding: 13px; font-size: 15px; background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 10px; outline: none; }
  #q:focus { border-color: #2563eb; }
  #btn { padding: 0 22px; background: #2563eb; color: #fff; border: 0; border-radius: 10px; font-size: 15px; cursor: pointer; }
  #btn:disabled { background: #475569; cursor: default; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div>
      <h1>Document Q&amp;A Assistant</h1>
      <div class="doc" id="doc">Loading...</div>
    </div>
    <label class="upload">Upload PDF
      <input type="file" id="file" accept="application/pdf" hidden>
    </label>
  </header>
  <div id="chat">
    <div class="empty" id="empty">Ask a question about the loaded document.<br>Answers come only from its content, with sources.</div>
  </div>
  <div class="bar">
    <input id="q" placeholder="Type your question and press Enter">
    <button id="btn">Ask</button>
  </div>
</div>
<script>
  var chat = document.getElementById("chat");
  var btn = document.getElementById("btn");
  var qbox = document.getElementById("q");

  function addMsg(text, who) {
    var empty = document.getElementById("empty");
    if (empty) empty.remove();
    var d = document.createElement("div");
    d.className = "msg " + who;
    d.textContent = text;
    chat.appendChild(d);
    chat.scrollTop = chat.scrollHeight;
    return d;
  }

  async function loadInfo() {
    var r = await fetch("/info");
    var j = await r.json();
    document.getElementById("doc").textContent =
      j.document ? j.document + "  |  " + j.chunks + " chunks  |  " + j.model : "No document loaded. Upload a PDF.";
  }

  async function send() {
    var q = qbox.value.trim();
    if (!q) return;
    qbox.value = "";
    addMsg(q, "user");
    var bot = addMsg("Thinking...", "bot");
    btn.disabled = true;
    var start = Date.now();
    try {
      var res = await fetch("/ask", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({question: q})
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed");
      bot.textContent = data.answer;
      var meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = "Answered in " + ((Date.now() - start) / 1000).toFixed(1) + "s from " + data.sources.length + " retrieved passages";
      bot.appendChild(meta);
      var det = document.createElement("details");
      var sum = document.createElement("summary");
      sum.textContent = "Show sources";
      det.appendChild(sum);
      data.sources.forEach(function(s, i) {
        var d = document.createElement("div");
        d.className = "src";
        var sc = document.createElement("span");
        sc.className = "score";
        sc.textContent = "[" + (i + 1) + "] similarity " + s.score + "  ";
        d.appendChild(sc);
        d.appendChild(document.createTextNode(s.text));
        det.appendChild(d);
      });
      bot.appendChild(det);
    } catch (e) {
      bot.textContent = "Something went wrong: " + e.message;
    }
    btn.disabled = false;
    chat.scrollTop = chat.scrollHeight;
    qbox.focus();
  }

  btn.addEventListener("click", send);
  qbox.addEventListener("keydown", function(e) { if (e.key === "Enter") send(); });

  document.getElementById("file").addEventListener("change", async function(e) {
    var f = e.target.files[0];
    if (!f) return;
    document.getElementById("doc").textContent = "Reading " + f.name + " ...";
    try {
      var res = await fetch("/upload", {
        method: "POST",
        headers: {"X-Filename": encodeURIComponent(f.name)},
        body: f
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      chat.innerHTML = "";
      addMsg("Loaded " + data.document + " (" + data.chunks + " chunks). Ask me anything about it.", "bot");
    } catch (err) {
      addMsg("Upload failed: " + err.message, "bot");
    }
    loadInfo();
    e.target.value = "";
  });

  loadInfo();
</script>
</body>
</html>
"""


class Query(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"document": rag.doc_name, "chunks": len(rag.chunks), "model": rag.MODEL}


@app.post("/upload")
async def upload(request: Request):
    data = await request.body()
    name = unquote(request.headers.get("x-filename", "uploaded.pdf"))
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        tmp.write(data)
        tmp.close()
        n = rag.build_index(tmp.name, name)
        logging.info("uploaded=%r chunks=%d", name, n)
        return {"document": name, "chunks": n}
    except Exception as e:
        logging.exception("Upload failed")
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)


@app.post("/ask")
def ask_endpoint(q: Query):
    if not rag.chunks:
        raise HTTPException(status_code=400, detail="No document loaded. Upload a PDF first.")
    start = time.time()
    try:
        answer, sources = rag.ask(q.question)
        logging.info("question=%r latency=%.2fs top_score=%.2f",
                     q.question, time.time() - start, sources[0]["score"])
        return {"answer": answer, "sources": sources}
    except Exception as e:
        logging.exception("Request failed")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)