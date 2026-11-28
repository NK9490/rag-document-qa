# Document Q&A Assistant (RAG)

A Retrieval-Augmented Generation (RAG) app that answers questions about a PDF using only the document's content. It shows the source passages and similarity scores behind every answer, so the answers can be checked.

![Chat interface](images/chat-demo.png)

## Features
- Upload any text-based PDF and ask questions about it
- Answers are grounded in retrieved passages; the model is told to say "I don't know" when the answer isn't in the document
- Source passages with similarity scores shown for each answer
- REST API (FastAPI) with `/ask`, `/upload`, `/info` and `/health` endpoints
- Request latency and errors logged to `api.log`
- Graceful fallback: if the LLM times out or is unavailable, the top retrieved passage is returned instead of an error

## How it works
1. The PDF text is split into overlapping chunks of about 200 words (40-word overlap)
2. Each chunk is converted to an embedding with Sentence-Transformers (`all-MiniLM-L6-v2`)
3. The embeddings are stored in a FAISS index (inner product on normalised vectors, i.e. cosine similarity)
4. A question is embedded the same way, and the 4 most similar chunks are retrieved
5. The chunks and the question are sent to an LLM (via the Groq API) with an instruction to answer only from that context
6. The answer is returned together with the source passages and their similarity scores

![Sources view](images/sources-demo.png)

## Evaluation
I tested retrieval on 8 hand-written questions about the loaded paper ("Attention Is All You Need"). A question counts as a hit if one of the top 4 retrieved chunks contains the expected keyword.

**Result: 6 of 8 questions hit (75% at top-4).**

| Question | Result |
|---|---|
| What is multi-head attention? | Pass |
| What is scaled dot-product attention? | Pass |
| Which optimizer was used for training? | Pass |
| How does the model encode word positions? | Fail |
| What regularization was used? | Fail |
| Which dataset was used for English-German translation? | Pass |
| What BLEU score did the model get on English-to-German? | Pass |
| How many parallel attention heads does the base model use? | Pass |

![Evaluation output](images/eval-results.png)

**What I learned from the 2 misses:** the expected keywords ("sine" and "dropout") do appear in the document, so these are real retrieval misses, not bad test keywords. My questions used generic wording ("encode word positions", "regularization") while the paper uses its own terms ("positional encoding", "residual dropout"). A small embedding model ranked other chunks higher, with similarity scores of only about 0.35-0.49.

**Ideas to improve it:** smaller chunks, a larger top-k, query rewriting, or a reranking step.

## Limitations
- The test set is small and the keyword check is a rough proxy, not a benchmark
- Scanned PDFs (images without selectable text) are not supported
- Each question is answered independently; conversation history is not sent to the model
- Only one document is loaded at a time; uploading a new PDF replaces the current one
- Runs locally; not deployed

## Run it yourself
1. Install Python 3.10 or newer
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Get a free API key from https://console.groq.com/keys and set it as an environment variable (never put it in a file):
   - Windows PowerShell: `$env:GROQ_API_KEY="your_key"`
   - Mac/Linux: `export GROQ_API_KEY="your_key"`
4. Start the app:
   ```
   python api.py
   ```
5. Open 127.0.0.1:8000 in your browser,(will only work locally on server),then upload a PDF with the Upload PDF button or use the included document.pdf
6. Optional: run the retrieval evaluation with `python eval.py`

## Project structure
| File | Purpose |
|---|---|
| `rag.py` | Chunking, embeddings, FAISS index, retrieval, LLM call with fallback |
| `api.py` | FastAPI service and chat web page |
| `eval.py` | Retrieval evaluation script |
| `document.pdf` | Sample document (public research paper) |
| `requirements.txt` | Dependencies |

## Tech stack
Python, Sentence-Transformers, FAISS, Groq API, FastAPI, Uvicorn, pypdf

## Security note
The API key is read from an environment variable and is never stored in the code or the repository.
