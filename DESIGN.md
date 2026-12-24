# Design choices

The main choices and the reason for each.

| Question | Choice | Why |
|---|---|---|
| Documents | Five Defra staff policies, 162 passages | Real, recent, one employer, numbered pages, open licence |
| PDF reading | pypdf | Pure Python, and it reads page by page |
| Passages | About 180 words, 40 shared, never across a page | The page number is always exact |
| Embeddings | bge-small-en-v1.5 through fastembed | Free, runs on a CPU, about 65 MB, no PyTorch |
| Vector database | Qdrant, stored in a local folder | No server to run; the same client works with a Qdrant server |
| Keyword search | BM25 | Good with exact terms, easy to explain |
| Hybrid | Reciprocal rank fusion | Needs no tuning and no score scaling |
| Flow | LangGraph with one retry | The retry and the "not found" routes are visible as edges |
| Checks | Quotes checked by code, support checked by a second model call | A real quote can still sit under a wrong answer |
| Real model | NVIDIA's API | Free to try, and shaped like OpenAI's API |
| Page | HTML, CSS and JavaScript served by FastAPI | Full control over the design, no build step. It replaced a first version in Streamlit |
| Without a key | A labelled mock that copies a sentence | Everything runs and can be tested for free |
