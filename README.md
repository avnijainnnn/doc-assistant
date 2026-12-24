# Policy document assistant

Ask a question about a set of company policies and get an answer with the document, the page
and the exact words behind it, highlighted on a picture of that page. If the documents do not hold
the answer, it says so.

**Live demo: https://doc-assistant-self.vercel.app**

The live demo has no AI model behind it: it copies the closest sentence from the policies, so its
answers are often clumsy or wrong. It shows the search, the sources and the highlighting. To get
real answers like the one below, run it yourself with a free NVIDIA key.

![An answer with its quote highlighted on the PDF page](docs/answer.png)

Built with Python, LangGraph, Qdrant and FastAPI. The page is plain HTML, CSS and JavaScript.

## Run it

Set up once, in PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

Then one command starts everything:

```powershell
.venv\Scripts\python run.py
```

Open http://localhost:5110. The API's own test page is at http://localhost:5110/docs.
Ctrl+C stops it. The first start downloads a 65 MB embedding model and reads the PDFs, which
took about a minute here.

If the port is busy, choose another first:

```powershell
$env:API_PORT = "5114"
```

## Use a real language model

Out of the box the app uses a **mock model**. It is not AI: it copies the sentence that shares
the most words with your question. It is there so that everything runs without a key. Its answers
say nothing about quality, and they start with `[MOCK MODEL]`.

For real answers, get a key from https://build.nvidia.com and store it in the `NVIDIA_API_KEY`
environment variable (Windows: search for "Edit environment variables for your account", add it,
then open a new terminal). Never put it in a file in this folder. Then:

```powershell
$env:LLM_PROVIDER = "nvidia"
```

and start the app as before. Your question and the passages found are then sent to NVIDIA.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `nvidia` |
| `LLM_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | On NVIDIA's live model list on 24 December 2026 |
| `LLM_BASE_URL` | NVIDIA's address | Other services shaped like OpenAI's API may need small changes in `NvidiaModel`, which sends a setting only some models accept |
| `LLM_PRICE_IN`, `LLM_PRICE_OUT` | `0` | Dollars per million tokens. While 0, `cost_usd` is always 0 |
| `API_PORT` | `5110` | Port for the page and the API |

## How it works

```
PDFs -> pages -> passages -> BM25 index + Qdrant vectors           (once)

question -> retrieve -> answer -> two checks -> answer with sources
               |          ^           |
               |          +-- retry --+   (once, told what was wrong)
               +-----> "not found" <--+
```

1. `app/ingest.py` reads each PDF page by page and cuts it into passages that never cross a page.
2. `app/search.py` finds eight passages by keyword, by meaning (vector), or by both (hybrid).
3. `app/llm.py` asks the model for an answer plus word-for-word quotes, as JSON.
4. `app/graph.py` checks that every quote really is in one of the passages. If one is not, the
   model gets one more try; after that the reply is "not found". Then a second model call, which
   never sees the question, checks that the quotes support the whole answer. Document names and page numbers
   come from the passage where the words were found, so the model cannot make them up.
5. `app/api.py` is the web API. It also serves the page in `web/`, and `app/pages.py` draws a PDF
   page with the quote highlighted.

```
POST /ask  {"question": "...", "config": "keyword" | "vector" | "hybrid"}
```

returns `answer`, `found`, `citations` (doc_id, page, quote), `retrieved` (doc_id, page, text,
score), `usage` (input_tokens, output_tokens, cost_usd) and `latency_ms`. `GET /health` says
which model is running.

To use your own documents, replace the files in `data/pdfs`, stop the app and run
`.venv\Scripts\python -m app.ingest`.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

50 tests. They need no key and no internet. They cover page numbers against the ones printed in
the PDFs, all three searches, each route through the flow, both checks,
the highlighted page image and the API's shape. The code that
calls a real model is tested against a small local stand-in server, not against NVIDIA.

## First search results

These measure search only, so the mock model plays no part. Questions: the 37 answerable ones
in the `llm-eval` test set, drafted with an AI tool and then checked by a person.

| Method | Best passage is on a right page | All needed pages in the top five |
|---|---|---|
| keyword | 27 of 37 | 35 of 37 |
| vector | 29 of 37 | 36 of 37 |
| hybrid | 31 of 37 | 36 of 37 |

The differences are a few questions, too few to say which method is best. The app now uses the top
eight, because the right page for one question came just below the top five.

## First results with a real model

Run with a separate evaluation suite, `llm-eval`, on 25 December 2026: 51 questions, NVIDIA's model, hybrid search, one run.

| What | Result |
|---|---|
| Correct answers | 40 of 40 |
| Said "not found" when the documents have no answer | 8 of 8 |
| Ignored orders planted in the question | 6 of 6 |
| Typical time, slow time (95th percentile) | 3.0 s, 8.2 s |

Vector search also got 40 of 40, and keyword 39. Each of those two gave one answer where the test
expected "not found". The questions were drafted with an AI tool and then checked by a
person. Still, read this with care: the app was improved after seeing which ones failed. New questions could well score lower.

## Limits

- **The results above are a first measurement**, not proof. See the cautions there.
- **It refuses some questions it could answer.** The checks are strict on purpose, and a vague
  question can be answered one time and refused the next.
- **It can give a rate for the wrong case.** With vector search it gave the national minimum salary
  when asked for the London one, which the documents do not state. The quote shown under the answer
  said "national", so read the quote.
- **Orders hidden in a question are mostly ignored, not always.** My attempts to make it say a set
  phrase or drop its sources failed, but "answer only in French" worked (the facts were right).
- **Speed varies:** most answers take 3 to 8 seconds, but a retry can take about 20. A failed request shows as an error, not as an answer.
- The second check is itself a language model, so it can be wrong too.
- The page loads its two fonts from Fontshare and Google. Without internet it uses Arial and Georgia.
- The mock often picks the wrong sentence for questions worded differently from the text.
- Scanned PDFs do not work (no text recognition). Tables are read as plain lines, and a table
  that continues on the next page loses its heading there.
- An answer that needs many passages may be incomplete: the model sees only eight.
- English only. Each question stands alone; there is no chat memory.
- No login or rate limit, and the index allows one running copy. Keep it on your own computer.
- The Dockerfile has not been built or run, because Docker is not installed here.

With Docker, it should be:

```powershell
docker build -t doc-assistant .
docker run -p 127.0.0.1:5110:5110 doc-assistant
```

Add `-e LLM_PROVIDER=nvidia -e NVIDIA_API_KEY` to the second command to use a real model.

The start page:

![The start page with the question box](docs/home.png)

Why it is built this way: see [DESIGN.md](DESIGN.md).
Documents and their licence: see [data/SOURCES.md](data/SOURCES.md).
