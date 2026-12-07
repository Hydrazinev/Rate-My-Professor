# Professor Chat Bot

**Ask about any professor in plain English and get ratings, difficulty and real student comments, streamed back as you read.** "Easiest CS professors at UCLA", "Is Todd Ebert at Cal State Long Beach a good teacher?", "Compare him with …", "Research papers by …". An agentic RAG chatbot over RateMyProfessors data, with live lookups when the index doesn't know the answer.

<p align="center">
  <img src="docs/images/chat-light.jpg" width="49%" alt="The chat in the light theme: sidebar with search shortcuts and example prompts, chat area on the right">
  <img src="docs/images/chat-dark.jpg" width="49%" alt="The same chat in the dark theme">
</p>
<p align="center"><sub>The chat in light and dark themes.</sub></p>

## What it does

- **Natural-language search.** Ask by professor name, by university, by department or course ("best calculus professors at UC Davis"). The bot works out which one you mean.
- **Answers stream in token by token** over a WebSocket, then turn into professor cards with rating, difficulty and "would take again".
- **Real student comments.** Answers about a professor are enriched with recent comments fetched live from RateMyProfessors.
- **Follow-up questions.** "Is he easy?" right after an answer knows who "he" is.
- **Side-by-side comparisons.** "Compare X and Y" fetches both profiles in parallel and compares them.
- **Research papers** from Semantic Scholar, for "papers by …".
- **Stays on topic.** Questions about cars, movies or medicine get a polite no instead of a made-up answer.
- **Light and dark themes**, saved professors, and quick-search shortcuts.

## How it works

```
Browser ──WebSocket /ws──▶ FastAPI (main.py)          per connection: last 10 turns + rate limit (5 msgs / 10 s)
                              │
                              ▼
                     ProfessorRaterAgent (agent.py)
                              │
   1. Intent gate ── off-topic regex → small talk → keyword regex → name heuristic → gpt-4o-mini yes/no
   2. Follow-up resolver ── "Is he easy?" + the professor from the last answer
   3. Shortcuts ── "top rated …" → direct lookup · "compare A and B" → parallel fetch + LLM
   4. Pre-flight retrieval ── Pinecone top 4: do the documents actually name this professor?
         ├─ yes → RAG answer (LangChain retrieval chain, gpt-4o-mini, streamed)
         └─ no  → live RateMyProfessors GraphQL (school / department / name parsed from the question)
   5. Enrichment ── live student comments added for the professors named in the answer
                              │
                              ▼
               <STREAM> token … token … <END>  → the page renders text, then cards
```

```
main.py                   FastAPI app: WebSocket endpoint, rate limiter, health checks, serves the page
agent.py                  The agent: intent gate, follow-ups, comparisons, RAG vs. live routing, streaming
rag.py                    Pinecone vector store (creates a serverless index if missing)
tools/ratemyprofessor.py  RateMyProfessors GraphQL client and query parsing (school, department, name)
tools/semantic_scholar.py Research papers by author
tools/*.graphql           The GraphQL queries
utils.py                  Pulls professor names out of an answer, for comment enrichment
bulk_ingest.py            Loads real professors from RateMyProfessors into Pinecone (30 universities by default)
public/chat.html          The whole frontend: one HTML file, no framework
```

## Decisions worth discussing

- **Check retrieval before generating, not after.** The first version let the LLM answer from Pinecone and print a "NO PROFESSOR" marker when the documents didn't cover the question, then caught that marker mid-stream to switch to a live lookup. The model sometimes paraphrased the marker, so it leaked or was missed. Now a cheap pre-flight check asks whether the retrieved documents actually contain the professor's first and last name, and routes before any tokens are generated.
- **Plain routing instead of an agent loop for the live fallback.** "Best CS professors at Stanford" always maps to the same call. Replacing LangChain's `AgentExecutor` with direct routing removed roughly 300–800 ms of reasoning per question, a network fetch at startup, and a source of unpredictable answers.
- **A layered intent gate.** Cheap regex layers handle most messages. Only ambiguous ones reach a small LLM yes/no classifier, so off-topic questions cost almost nothing and never reach retrieval.
- **Streaming that can't show the wrong thing.** Tokens go out as they're generated between `<STREAM>` and `<END>` markers. The page shows plain text while streaming and only builds the professor cards once the answer is complete, so a half-parsed card never flashes up.
- **Per-connection state.** Each WebSocket keeps its own short history (for follow-ups) and its own rate limit, so one noisy tab can't drain the API budget or mix up another user's context.

## Run it locally

You need Python 3.11 or 3.12, an [OpenAI API key](https://platform.openai.com/api-keys) and a [Pinecone API key](https://app.pinecone.io/) (the free tier is enough).

```bash
git clone https://github.com/Hydrazinev/Rate-My-Professor.git
cd Rate-My-Professor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```bash
OPENAI_API_KEY=...
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=professors-index      # created automatically if missing
RMP_AUTHORIZATION=...                     # for live lookups, see below
```

`RMP_AUTHORIZATION` is the `Authorization` header RateMyProfessors' own site sends: open ratemyprofessors.com, open the browser's developer tools → Network, click any `graphql` request and copy that header. It expires, so refresh it when live lookups stop working.

Load some professors and start the server:

```bash
python bulk_ingest.py --limit 50 --unis "UCLA,Stanford"   # quick start; leave the flags off for all 30 universities
uvicorn main:app --reload --port 8000                     # then open http://localhost:8000
```

`python agent.py` gives you the same bot in the terminal. Docker: `docker build -t professor-chatbot . && docker run -p 8000:8000 --env-file .env professor-chatbot`.

## Deployment

The backend runs as a Docker container (built for Railway, which sets `PORT`). The frontend is either served by FastAPI or deployed on its own to Vercel (`vercel.json` serves `chat.html` at `/`). `/health` reports which settings are present without revealing any values.

## Known limits

- **RateMyProfessors has no public API.** Live lookups use the GraphQL endpoint its own website uses, with a browser token that expires. If RateMyProfessors changes it, live lookups stop until the client is updated; answers from the Pinecone index keep working.
- **Answers are only as fresh as the index** for professors that were ingested; live lookups fill the gaps.
- **No automated tests yet.** The routing and parsing helpers in `agent.py` and `tools/ratemyprofessor.py` are the first candidates.
- Redis is listed in `requirements.txt` for a planned cache but is not wired in yet.

## Stack

Python, FastAPI, WebSockets, LangChain, OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), Pinecone, GraphQL, Semantic Scholar API, HTML/CSS/JavaScript, Docker, Railway, Vercel.

## Notices

Not affiliated with or endorsed by RateMyProfessors. Ratings and comments belong to RateMyProfessors and the students who wrote them; this project is for learning and personal use.
