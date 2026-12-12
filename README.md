# 🎓 Personalized Study and Quiz Assistant

A multi-agent AI application that turns uploaded syllabus and study PDFs into a **study plan, source-cited notes and a verified MCQ quiz** - and puts a **teacher in the loop** before anything becomes final.

* **Orchestration:** LangGraph (3 agents + verification + human-review gate)
* **RAG:** PyMuPDF → chunking → Ollama embeddings → ChromaDB → retrieval with citations (document + page)
* **LLM:** Ollama (model names configurable)
* **UI:** Streamlit (7 pages) · **Storage:** SQLite (review records, packages) · **Deploy:** Docker

![Workflow](images/workflow.png)

```mermaid
flowchart TD
    A[Student uploads PDF + syllabus] --> B[PDF text extraction<br/>page numbers kept]
    B --> C[Text chunking] --> D[Embedding generation] --> E[(ChromaDB)]
    R[Student request] --> P[Agent 1: Planning Agent]
    E -. syllabus text .-> P
    P -- plan + topics --> T[Agent 2: Tutor Agent<br/>RAG retrieval]
    E -. top-k chunks .-> T
    T -- notes + evidence --> S[Agent 3: Assessment Agent]
    S --> V[Evidence and citation verification]
    V -- verified + flagged items --> H[Human review: Teacher]
    H -->|approve / edit / reject| F[Final learning package]
```

## The three agents (really different jobs)

| Agent | Input | What it does | Hands over |
|---|---|---|---|
| **Planning** (`agents/planning_agent.py`) | syllabus chunks from ChromaDB | finds units/topics (LLM, or rule-based parser as fallback), orders them, checks which topics the uploaded material really covers, estimates time, groups into days | `plan` + ordered `topics` → Tutor |
| **Tutor** (`agents/tutor_agent.py`) | topics | retrieves evidence, writes summary / study notes / concept explanations, **drops every point that is not supported by its cited passage**, detects missing and contradictory evidence | `notes` + `evidence` → Assessment |
| **Assessment** (`agents/assessment_agent.py`) | notes + evidence | writes 4-option MCQs, then **verifies each one** (citation exists, question + answer supported by the cited sentence, answer present in the source, optional LLM fact-check). Unsupported → rejected and flagged | `quiz` + `flags` → Human review |

Agents communicate **only** through the shared LangGraph state (`agents/agent_state.py`); every hand-off is logged in `messages` and shown in the UI.

## Quick start (beginner friendly)

Requirements: **Python 3.10+**. (Ollama is optional - see below.)

```bash
# 1. open a terminal in this folder
python -m venv .venv
.venv\Scripts\activate            # Windows      (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. run
streamlit run app.py
```

Open http://localhost:8501 and click **▶ Run complete demo pipeline** on the Home page. The sample PDFs in `documents/` are used - you do not need to upload anything first.

### Using Ollama (recommended for the real demo)

```bash
ollama pull llama3.2           # LLM used by the agents      (change with OLLAMA_LLM_MODEL)
ollama pull nomic-embed-text   # embedding model             (change with OLLAMA_EMBED_MODEL)
```

Copy `.env.example` to `.env` to change model names. The Home page shows whether Ollama was detected.
Started Ollama after the app? Click **Re-check Ollama and re-index documents** on the Home page.

**No Ollama?** The app still works in *extractive mode*: notes and quiz questions are assembled from sentences quoted directly from your PDFs (so they are grounded by construction) and a built-in hashing embedding is used for retrieval. Set `LLM_BACKEND=none` to force this mode (the tests do).

## Demo script for your faculty (≈ 8 minutes)

1. **Home → Run complete demo pipeline.** Shows Planning → Tutor → Assessment → Verification → Review gate on the sample PDFs.
2. **Study Plan / Study Notes / Quiz pages.** Show citations such as `sample.pdf, p.3 - 3.3 Cross-Validation`; open *Agent-to-agent communication* on the Quiz page.
3. **Scenario 1 - unsupported question.** On *Generate Quiz* keep "inject unsupported questions" ticked → the Assessment Agent rejects *"What is the capital city of France?"* (support 0 %) and flags it.
4. **Teacher Review.** Open the package: flagged items are in red. Reject the unsupported question, *Edit* another, add comments, press **Approve** (becomes **Revised** automatically if you edited). Flagged items that the teacher does not approve are **excluded** from the final package.
5. **Scenario 2 - missing evidence.** *Study Notes → Ask a question*: "How does a transformer use self-attention?" → *"The uploaded documents do not contain sufficient information…"*
6. **Scenario 3 - contradictory documents.** Home → **Load samples + contradictory source** (adds `conflicting_notes.pdf`, which says k = 3 and 70 % where `sample.pdf` says k = 10 and 80 %). Ask "What is k-fold cross-validation?" or generate notes for *Cross-Validation* → both sources are shown and teacher review is requested; no answer is chosen.
7. **Final Learning Package** → approved plan, notes, quiz, answers, explanations, citations and review status; download as JSON/Markdown.

## Project structure

```
app.py                      Streamlit entry point (navigation + styling)
config.py                   settings from environment / .env
agents/                     planning_agent.py · tutor_agent.py · assessment_agent.py · agent_state.py · llm.py
rag/                        pdf_loader · text_chunker · embeddings · vector_store · retriever · citations
                            conflicts.py (contradiction detection) · ingest.py (full indexing pipeline) · text_utils.py
workflow/                   langgraph_workflow.py · human_review.py (review gate, approval logic, final package)
database/                   db.py (SQLite) · models.py (statuses)
ui/                         dashboard · upload · study_plan · notes · quiz · review · final_package · components
documents/                  sample.pdf · sample_syllabus.pdf · conflicting_notes.pdf
images/workflow.png         architecture diagram
scripts/                    regenerate the sample PDFs and the diagram
tests/                      40 tests (pytest)
Dockerfile · docker-compose.yml · .env.example · requirements.txt
```

## How "never invent anything" is enforced

* Citations are generated **from retrieved evidence only**; agents cite evidence ids (`E1`…) and any id that was not retrieved is rejected.
* Every study-note sentence must have ≥ 60 % of its key terms inside the passage it cites, otherwise it is dropped (`SUPPORT_THRESHOLD`).
* A topic/question is answered only if the best passage covers ≥ 65 % of its key terms (`MIN_COVERAGE`); otherwise the app says the documents do not contain sufficient information.
* Contradictions = same claim, different numbers, in two different documents → both sources shown, teacher decides.
* Quiz questions that fail verification are **never** shown as verified and never enter the final package without an explicit teacher approval or edit.

## Tests

```bash
python -m pytest -q       # 40 tests, ~2 s, no Ollama needed
```
Covers PDF extraction, page preservation, chunking, embeddings/retrieval, citation generation, each agent, agent-to-agent hand-offs, unsupported-answer detection, the LLM code path (Ollama mocked), the human-review workflow and final package generation.

## Docker

```bash
docker compose up --build                    # app at http://localhost:8501, uses Ollama on your computer
docker compose --profile ollama up --build   # also starts an Ollama container
docker compose exec ollama ollama pull llama3.2 && docker compose exec ollama ollama pull nomic-embed-text
```
(For the bundled container set `OLLAMA_HOST=http://ollama:11434`.) Data persists in the `study_data` volume.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `OLLAMA_LLM_MODEL` / `OLLAMA_EMBED_MODEL` | `llama3.2` / `nomic-embed-text` | model names |
| `LLM_BACKEND` | `auto` | `auto` = Ollama if available · `none` = extractive mode |
| `EMBED_BACKEND` | `auto` | `auto` · `ollama` · `hash` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` | 700, 120, 6 | RAG tuning |
| `MIN_COVERAGE`, `SUPPORT_THRESHOLD` | 0.65, 0.6 | evidence strictness |

## Troubleshooting

* **"Ollama is not running"** on the Home page → start Ollama and pull the two models, then use *Re-check Ollama*.
* **Scanned PDF is rejected** → the file has no text layer; run OCR first.
* **Switched embedding model** → press *Re-check Ollama and re-index documents* (vectors from different models are kept in separate collections).
* Reset everything: stop the app and delete the `data/` folder.

## Known limitations

* Support checking is lexical (key-term coverage), designed to be conservative: it can flag a correct but heavily paraphrased LLM question - that simply goes to the teacher.
* Contradiction detection finds conflicting *numbers* in near-identical sentences; it does not understand every kind of disagreement.
* Text PDFs only (no OCR).
