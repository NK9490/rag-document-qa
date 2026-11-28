import os
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

DEFAULT_PDF = "document.pdf"

embedder = SentenceTransformer("all-MiniLM-L6-v2")

client = None
MODEL = "Groq LLM"


def get_client():
    """Create the Groq client and pick a model the first time the LLM is needed."""
    global client, MODEL
    if client is None:
        client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=8, max_retries=0)
        skip = ("whisper", "guard", "tts", "playai", "orpheus", "compound", "safeguard", "embed")
        ids = [m.id for m in client.models.list().data if not any(s in m.id.lower() for s in skip)]
        MODEL = ids[0]
        for keyword in ("versatile", "gpt-oss", "llama", "instant"):
            match = [i for i in ids if keyword in i.lower()]
            if match:
                MODEL = match[0]
                break
        print("Using model:", MODEL)
    return client


chunks = []
index = None
doc_name = ""


def load_chunks(path, size=200, overlap=40):
    text = " ".join(page.extract_text() or "" for page in PdfReader(path).pages)
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def build_index(path, name=None):
    """Read a PDF, chunk it, embed the chunks, and build the FAISS index."""
    global chunks, index, doc_name
    new_chunks = load_chunks(path)
    if not new_chunks:
        raise ValueError("No readable text found. The PDF may be a scanned image.")
    emb = embedder.encode(new_chunks, normalize_embeddings=True).astype("float32")
    new_index = faiss.IndexFlatIP(emb.shape[1])
    new_index.add(emb)
    chunks, index, doc_name = new_chunks, new_index, (name or os.path.basename(path))
    print(f"Indexed {len(chunks)} chunks from {doc_name}")
    return len(chunks)


def retrieve(question, k=4):
    q_emb = embedder.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q_emb, min(k, len(chunks)))
    return [{"text": chunks[i], "score": round(float(s), 2)} for s, i in zip(scores[0], ids[0])]


def generate(prompt):
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content


def ask(question, k=4):
    sources = retrieve(question, k)
    context = "\n\n".join(s["text"] for s in sources)
    prompt = (
        "Answer ONLY using the context below, in 3 to 4 simple sentences of plain text "
        "(no tables or markdown). If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    try:
        return generate(prompt), sources
    except Exception as e:
        print("  (LLM unavailable:", str(e)[:80], ")")
        return "[LLM unavailable, showing the top retrieved passage]\n" + sources[0]["text"], sources


if os.path.exists(DEFAULT_PDF):
    build_index(DEFAULT_PDF)