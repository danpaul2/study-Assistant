# Agentic Study Material & Quiz Generator

A multi-agent **personalized study and quiz assistant**: from uploaded notes (and an optional syllabus) it builds **topic summaries, a personalised study plan and quizzes**, all with citations, verifies them against the source documents,
revises or escalates anything unsupported or conflicting, requires **teacher approval**, then uses **n8n** to store and e-mail the approved result
and **independently verifies that the e-mail was actually received**.

| Required technology | Used for |
|---|---|
| **CrewAI** | Three collaborating agents (Content Analyst, Quiz Creator, Accuracy Reviewer) |
| **LangGraph** | Routing, shared state, bounded revision loops, human approval gates |
| **A2A protocol** | An independent specialist reviewer running as a separate process |
| **n8n** | Triggers generation, stores approved output, sends the e-mail |
| **RAG (FAISS + LangChain)** | Retrieval, grounding, and `document, page, section` citations |
| FastAPI / Streamlit / SQLite | Backend, teacher + student UI, persistence |

---

## 1. Problem

Teachers spend hours turning lecture material into notes and quizzes, and LLMs can do this quickly but they **hallucinate**: invented facts, wrong answer keys,
fake citations, and silent disagreements between sources. A quiz with a wrong answer key is worse than no quiz.

This project treats generation as only the first step. Every note and question must be **grounded in retrieved passages**, **independently verified**
(deterministic checks, a reviewer agent, and an external specialist), and **explicitly approved by a human** before anything is stored or sent.
Missing evidence and unresolved conflicts are never papered over; they are escalated to the teacher.

---

## 2. Agent roles

| Agent | Implementation | Responsibility |
|---|---|---|
| **Content Analyst** (CrewAI) | `app/agents/content_analyst.py` | Reads retrieved passages and writes structured notes (concepts, definitions, explanations) with passage citations. Also selects testable facts for the quiz crew, fixes flagged notes, and applies teacher feedback. |
| **Quiz Creator** (CrewAI) | `app/agents/quiz_creator.py` | Writes MCQ, true/false and short-answer questions with answer, explanation, difficulty, citations and a verbatim evidence quote. Revises or replaces flagged questions. |
| **Accuracy Reviewer** (CrewAI) | `app/agents/accuracy_reviewer.py` | Checks notes, questions, answers and explanations against source passages; detects unsupported claims, wrong answers and contradictions between documents; sends content back for revision; runs the conflict-resolution debate. |
| **Planning Agent** (CrewAI) | `app/agents/planning_agent.py` | Identifies the study topics from the **syllabus** (or from the notes' structure when no syllabus is uploaded), then writes a **personalised study plan** (level, days, minutes per day, goal, weak topics). It only schedules topics the notes actually cover and cites the passages to read. |
| **External Specialist** (A2A) | `specialist/server.py` | Separate process with its own LLM configuration. Independently reviews selected questions and answers and returns `correct / incorrect / unsupported / ambiguous` with confidence and rationale. |

**Mapping to the "Personalized Study and Quiz Assistant" roles**

| Assignment role | Implemented by |
|---|---|
| Planning Agent: identifies topics | `Planning Agent` (`plan_topics` and `study_plan` nodes) |
| Tutor Agent: retrieves explanations and generates material | `Content Analyst`, used in tutor mode: per-topic retrieval, then a cited summary for every topic (`analyze` node); also writes the quiz facts and fixes flagged notes |
| Assessment Agent: checks questions and answers against the sources | `Accuracy Reviewer` (+ deterministic checks + A2A specialist); the `Quiz Creator` writes the questions it checks |
| Teacher approves or revises the final learning package | `human_approval` / `human_escalation` gates: Approve, Request modifications (notes, quiz **and plan** are revised), Reject |

**How the CrewAI agents collaborate** (real multi-agent crews, not mocks):
* *Planning → Tutor → Planning*: the Planning Agent's topics (with retrieval-based coverage check) drive the Tutor's per-topic summaries, which the Planning Agent then turns into the study plan.
* *Quiz crew*: Content Analyst task (testable facts) → Quiz Creator task, which receives the analyst's output as task context.
* *Conflict-resolution crew*: Quiz Creator defends its item → Content Analyst re-checks the wider evidence → Accuracy Reviewer adjudicates. Only a clear resolution clears a conflict; otherwise the teacher decides.

---

## 3. Architecture

### 3.1 Workflow diagram (LangGraph)

```mermaid
flowchart TD
    UI[Streamlit UI] -->|webhook| N1[n8n workflow 1<br/>Trigger generation]
    N1 -->|POST /api/jobs/id/run| API[FastAPI backend]
    API --> G

    subgraph G[LangGraph workflow - shared state checkpointed in SQLite]
        A[ingest_retrieve<br/>extract, chunk, embed, FAISS] --> P[plan_topics<br/>Planning Agent + coverage check]
        P --> B[analyze<br/>Tutor: topic summaries]
        B --> SP[study_plan<br/>Planning Agent]
        SP --> C[generate_quiz<br/>Quiz Creator + Analyst]
        C --> D[specialist<br/>A2A consultation]
        D --> E[review<br/>programmatic checks + Accuracy Reviewer<br/>+ conflict resolution crew]
        E -->|verified| H[human_approval<br/>interrupt]
        E -->|unsupported / incorrect<br/>revisions left| R[revise<br/>Quiz Creator / Analyst]
        R --> D
        E -->|unresolved conflict, missing evidence<br/>or revision limit| X[human_escalation<br/>interrupt]
        H -->|approved| F[finalize]
        X -->|approved| F
        H -->|modifications| M[modify]
        X -->|modifications| M
        M --> D
        H -->|rejected| J[reject_end]
        X -->|rejected| J
    end

    D <-->|A2A JSON-RPC| S[(Specialist process<br/>:9100)]
    F -->|webhook| N2[n8n workflow 2<br/>store + email]
    N2 -->|SMTP| MP[(Mailpit test inbox)]
    API -. independent receipt check .-> MP
```

### 3.2 Delivery and receipt verification

```mermaid
sequenceDiagram
    participant T as Teacher (UI)
    participant B as Backend (FastAPI)
    participant G as LangGraph finalize
    participant N as n8n workflow 2
    participant M as Mailpit (test inbox)
    T->>B: POST /decision {approved}
    B->>B: record approval + content hash
    B->>G: resume graph
    G->>G: re-check approval, SQLite trigger allows final_outputs row
    G->>N: webhook {job_id, token, recipient}
    N->>B: GET /approved-output (403 unless approved)
    N->>N: write approved JSON file, build e-mail
    N->>B: POST /store-result
    N->>M: SMTP send (token in subject)
    N->>B: POST /email-sent (status: UNVERIFIED)
    loop until found or timeout
        B->>M: GET /api/v1/search subject:token
    end
    B->>B: verified = token in subject AND approved content hash in body
```

### 3.3 Grounding and verification layers

1. LLMs may only cite **passage IDs** (`S12`). Citation strings (`os_lecture_notes.pdf, p.3, § 4. Deadlocks`) are rendered from the database, never typed by an LLM.
2. **Deterministic checks** (`app/verify/checks.py`): cited IDs exist, the evidence quote is found in the cited text, the MCQ answer is one of the options, and retrieval similarity is above `MIN_RELEVANCE`. Failures are flagged `unsupported`.
3. **Accuracy Reviewer** verdicts per item: `supported / unsupported / incorrect_answer / contradiction`.
4. **A2A specialist** gives an independent second opinion.
5. **Disagreement or contradiction** triggers the three-agent resolution crew; anything unresolved goes to the teacher.

### 3.4 Programmatic approval enforcement

Only an approved, unchanged output can be finalized, stored or e-mailed:
1. The graph reaches `finalize` only through a teacher decision.
2. `finalize` re-checks the latest approval and the content hash.
3. SQLite trigger `trg_final_requires_approval` rejects any `final_outputs` insert without the latest approval of identical content.
4. `GET /api/jobs/{id}/approved-output` returns **403** otherwise.
5. The n8n Code node refuses any payload that is not marked approved.

---

## 4. Repository layout

```
app/                 FastAPI backend, SQLite layer, RAG, agents, LangGraph workflow, delivery + receipt verification
  agents/            planning_agent.py, content_analyst.py, quiz_creator.py, accuracy_reviewer.py, crew_utils.py
  rag/               ingest.py (page/section-aware extraction), embeddings.py, store.py (FAISS), retrieval.py
  verify/            checks.py (deterministic grounding checks), faults.py (test harness only)
  workflow/          state.py, nodes.py, graph.py, runner.py
  a2a_client.py      A2A client (Agent Card discovery, message/send, tasks/get)
  delivery.py        n8n hand-off + independent mailbox verification (Mailpit API / IMAP)
  schema.sql         database schema
specialist/          independent A2A service (own process, own LLM settings)
frontend/app.py      Streamlit: upload, teacher review, jobs/delivery/logs, student quiz
n8n/workflows/       EXPORTED n8n workflows (importable JSON)
n8n/credentials/     SMTP credential seed (Mailpit, no secrets)
sample_materials/    sample course documents
scripts/             start_all.sh, run_scenarios.py, verify_email.py, make_sample_pdf.py
tests/               18 offline tests
docs/evidence/       evidence for submission (see section 9)
docker-compose.yml   n8n + Mailpit
.env.example         configuration placeholders (no real secrets)
```

**Sample documents** (`sample_materials/`): `os_lecture_notes.pdf` (3 pages: scheduling, memory, deadlocks, synchronization),
`os_supplement.md` (file systems, disk scheduling, thrashing), `os_syllabus.txt` (course syllabus; its last topic, *Computer networks and TCP/IP*, is deliberately **not** in the notes) and `os_handout_conflicting.txt` (deliberately contradicts the lecture notes:
"exactly three" deadlock conditions vs four, and calls the Banker's algorithm *detection* instead of *avoidance*, used for the conflict demo).

**Exported n8n workflows** (`n8n/workflows/`):
* `01_trigger_generation.json`: Webhook → HTTP Request to the backend `/run`.
* `02_store_and_email.json`: Webhook → fetch approved output → build e-mail → write file → record storage → send e-mail (SMTP) → report status.

---

## 5. Dependencies

* Python 3.10–3.12
* Docker Desktop (n8n and Mailpit)
* An LLM: an API key (OpenAI, Gemini, Anthropic, …) **or** [Ollama](https://ollama.com) for local models
* Python packages are pinned by minimum version in `requirements.txt` (CrewAI, LangGraph + SQLite checkpointer, LangChain, FAISS, litellm, FastAPI, Streamlit, pypdf, python-docx, python-pptx, sentence-transformers, tenacity, pytest)

---

## 6. Setup

```bash
git clone <your-repo-url> && cd study-agents
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "crewai[google-genai]"   # only if you use Gemini
cp .env.example .env                 # Windows: copy .env.example .env
```

Edit `.env` (never commit it; it is in `.gitignore`).

### Configuration

| Variable | Meaning |
|---|---|
| `LLM_MODEL`, `LLM_BASE_URL` | LLM via litellm naming. `ollama/llama3.1:8b` (base URL `http://localhost:11434`), `openai/gpt-4o-mini`, `gemini/gemini-3.8-flash`, `anthropic/...` (base URL empty for hosted APIs). Model names change; use one your provider currently offers. |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` | Provider key (placeholders only in `.env.example`) |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL` | `huggingface` (default, local), `ollama`, or `hash` (offline, lower quality; use `MIN_RELEVANCE=0.12`) |
| `MIN_RELEVANCE` | Minimum cosine similarity for a question to count as retrieval-supported |
| `TOPIC_MIN_RELEVANCE` | Minimum similarity for a **syllabus topic** to count as covered by the notes (default 0.30; with `EMBEDDING_PROVIDER=hash` use about 0.15) |
| `API_KEY` | Shared secret between UI, n8n, scripts and backend. **Change it.** |
| `A2A_SPECIALIST_URL`, `A2A_TOKEN`, `SPECIALIST_MODEL`, `SPECIALIST_API_BASE` | Specialist location, bearer token, and its own (preferably different) model |
| `SPECIALIST_REQUIRED` | If true, an unreachable specialist escalates to the teacher |
| `MAX_REVISIONS`, `MAX_TEACHER_REVISIONS`, `MAX_RESOLUTION_ATTEMPTS` | Loop bounds |
| `N8N_WEBHOOK_BASE`, `N8N_GENERATE_PATH`, `N8N_DELIVER_PATH` | n8n webhook addresses |
| `TEST_INBOX`, `MAILBOX_PROVIDER`, `MAILPIT_URL`, `VERIFY_TIMEOUT_SECONDS` | Test inbox and independent receipt verification (`mailpit` or `imap`) |
| `IMAP_HOST`, `IMAP_USER`, `IMAP_PASSWORD` | Only for a real mailbox (e.g. Gmail app password) |

Example for hosted LLM + local specialist:
```
LLM_MODEL=gemini/gemini-3.8-flash
LLM_BASE_URL=
GEMINI_API_KEY=your-key
SPECIALIST_MODEL=ollama/llama3.1:8b
SPECIALIST_API_BASE=http://localhost:11434
EMBEDDING_PROVIDER=hash
MIN_RELEVANCE=0.12
```

---

## 7. Run

**1. Start n8n and the test inbox**
```bash
mkdir -p data/n8n_files/approved && chmod -R 777 data/n8n_files     # Windows: mkdir data\n8n_files\approved
docker compose up -d
```
Open http://localhost:5678, create the owner account, and make sure both `StudyGen` workflows are **Active** and the *Send Email (SMTP)* node uses the credential `SMTP Mailpit`.
(If the workflows are missing: n8n → *Import from file* → `n8n/workflows/*.json`; create an SMTP credential with host `mailpit`, port `1025`, SSL off.)
The Mailpit inbox is at http://localhost:8025.

**2. Start the three services** (each in its own terminal with the virtual environment active)
```bash
python -m uvicorn specialist.server:app --port 9100     # independent A2A specialist
python -m uvicorn app.main:app --port 8000              # backend
python -m streamlit run frontend/app.py                 # UI on http://localhost:8501
```
(or `./scripts/start_all.sh` on Mac/Linux)

**3. Use it**
1. *Upload & generate*: upload notes from `sample_materials/`, optionally a **syllabus** (`os_syllabus.txt`), fill in the **learner profile** (level, days, minutes per day, goal, weak topics) and click the button (generation is triggered through the n8n webhook).
2. *Teacher review*: **stated limitations, topic coverage, study plan**, topic summaries, quiz, citations, reviewer and specialist findings, flags, conflicts, A2A calls. Approve, request modifications, or reject.
3. *Jobs, delivery & logs*: event log, and e-mail status: `n8n reported: sent` **and** `Independent mailbox verification: VERIFIED`.
4. *Take the quiz*: shows the learner's study plan, then the quiz with answers hidden; submit for a score, explanations and sources.

**Tests** (no LLM, n8n or Mailpit needed; they use the real graph, API and a real separate A2A process with a stubbed LLM)
```bash
pytest -q        # 18 passed
```

**Demonstration scenarios** (needs the full stack and a real LLM): `python scripts/run_scenarios.py` writes `reports/scenarios.md`.

| # | Scenario | How |
|---|---|---|
| 1 | Success: generate, citations, approve, store, e-mail, verified receipt | Upload `os_lecture_notes.pdf` + `os_supplement.md`, approve |
| 2 | Unsupported question: revision or escalation | Tick *inject faults → unsupported, wrong_answer*; set *Max auto-revisions* to 0 to force escalation |
| 3 | Disagreement / conflict → resolution attempt → escalation | Upload `os_lecture_notes.pdf` + `os_handout_conflicting.txt`, tick *contested_fact* |
| 4 | Human rejection: nothing finalized, stored or e-mailed | Click Reject |
| 5 | A2A exchange with the separate specialist | Specialist log + `a2a_calls` panel + `run_scenarios.py 5` |
| 6 | Personalised assistant: syllabus → Planning Agent topics → coverage check → missing topic stated as a **limitation** and escalated → teacher requests a plan change → approval → e-mail with plan + limitations | Upload `os_lecture_notes.pdf` + `os_supplement.md` with syllabus `os_syllabus.txt`; or `run_scenarios.py 6` |

The *inject faults* option is a clearly labelled **test harness** that plants known-bad items into the generated quiz; the verification pipeline treats them like any other item.

---

## 7b. Personalized study assistant: how it works

1. **Upload** notes (indexed as evidence) and an optional **syllabus** (read by the Planning Agent, *not* indexed, because it lists topics and is not a source of facts).
2. **Planning Agent** extracts topics and subtopics (≤ 8). For each topic the system retrieves passages from the notes; a topic is **covered** only if retrieval similarity ≥ `TOPIC_MIN_RELEVANCE`. Uncovered topics and subtopics become **stated limitations** and trigger `human_escalation` (kind `missing_evidence`); no summary, plan day or quiz question is generated for them.
3. **Tutor** (Content Analyst) writes one cited summary per covered topic from that topic's passages only; anything the passages do not support is listed as unsupported instead of being explained from memory.
4. **Planning Agent** builds the study plan from the learner profile. Code (not the LLM) fills in the learner profile, topic coverage and limitations; `check_plan` rejects days that use uncovered topics, uncited reading, or invalid sources, which sends the plan back for revision.
5. **Assessment**: the quiz (difficulty adapted to the learner level, each question tagged with its topic) goes through the existing verification chain (deterministic checks, Accuracy Reviewer, A2A specialist, conflict resolution).
6. **Teacher** approves, rejects, or requests modifications. Modifications are applied to the notes, quiz **and plan**. The approval is bound to a hash covering notes + quiz + plan, and the e-mailed package includes the plan and the limitations.

Contradictory evidence follows the same rule: the reviewer's contradiction finding goes to the three-agent resolution crew, and if it is not clearly resolved the conflict is shown as a limitation and escalated to the teacher.

---

## 8. Limitations

* Scanned PDFs need a text layer (no OCR).
* Topic coverage is decided by embedding similarity, so it is a strong signal, not proof: a related-sounding topic can be wrongly marked covered. The teacher sees the similarity score and the cited passages for every topic.
* Whether a conflict is *resolved* or *escalated* depends on the LLM; small local models are less reliable at strict JSON.
* A2A is implemented directly on the wire protocol (Agent Card + JSON-RPC 2.0 `message/send`, `tasks/get`) rather than through an SDK.
* Short-answer questions are self-marked in the student quiz tab.

---

## 9. Evidence (submission)

All evidence lives in `docs/evidence/`. Replace each placeholder below with your own screenshot or log from a real run
(file names are suggestions). **Redact any API keys or personal e-mail addresses before committing.**

### 9.1 RAG citations
Teacher-review tab showing notes and questions with `[S#] document, p.N, § section` citations, plus the "Source passages cited" panel.
`docs/evidence/01_rag_citations.png`

![RAG citations](docs/evidence/01_rag_citations.png)

### 9.2 Real A2A exchange
Specialist terminal/log showing the incoming `message/send` request and completed task, and the "A2A specialist calls" panel showing the task id and a **specialist PID different from the backend's**.
`docs/evidence/02_a2a_specialist_log.png`, `docs/evidence/02_a2a_panel.png`, and the output of `python scripts/run_scenarios.py 5` (`docs/evidence/02_a2a_scenario5.txt`).

![A2A panel](docs/evidence/02_a2a_panel.png)

### 9.3 Conflict handling
Scenario 3: the ⚔️ Conflicts panel (kind, status `unresolved`, resolution attempt note), the "ESCALATED TO TEACHER" banner, and the event log lines from the `review` node.
`docs/evidence/03_conflict_escalation.png`

![Conflict handling](docs/evidence/03_conflict_escalation.png)

### 9.4 Human approval and rejection
* Approval: teacher decision buttons, then the Jobs tab status `delivered`, and the `approvals` row (status, reviewer, timestamp).
  `docs/evidence/04a_approval.png`
* Rejection (scenario 4): status `rejected`, `final_output=False`, no delivery, `approved-output` → 403, nothing new in Mailpit.
  `docs/evidence/04b_rejection.png`

![Approval](docs/evidence/04a_approval.png)
![Rejection](docs/evidence/04b_rejection.png)

### 9.5 Received e-mail
* The message in the Mailpit inbox (http://localhost:8025) showing subject with the `SG-<job>-<token>` marker, recipient, and the notes/quiz with sources.
  `docs/evidence/05a_received_email.png`
* The Jobs tab showing **Independent mailbox verification: VERIFIED** (and/or the output of `python scripts/verify_email.py <job_id>`).
  `docs/evidence/05b_receipt_verified.png`
* n8n execution view of workflow 2: `docs/evidence/05c_n8n_execution.png`

![Received e-mail](docs/evidence/05a_received_email.png)
![Receipt verified](docs/evidence/05b_receipt_verified.png)

### 9.6 Personalized study assistant
Teacher-review tab showing the **stated limitations banner**, the topic coverage table (the uncovered syllabus topic marked ❌), and the personalised study plan with cited reading.
`docs/evidence/06_plan_and_limitations.png`

![Study plan and limitations](docs/evidence/06_plan_and_limitations.png)

### 9.7 Optional extras
* `reports/scenarios.md` output from `run_scenarios.py` (copy to `docs/evidence/scenarios.md`)
* `pytest -q` output (`docs/evidence/pytest.txt`)

---

## 10. Publishing to GitHub safely

```bash
git init
git add .
git status                       # confirm .env, data/, logs/ and *.db are NOT listed
git ls-files | grep -E "\.env$|\.db$" || echo "clean"
git commit -m "Agentic study material and quiz generator"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

Checklist before submitting the repository URL:
- [ ] `.env` is **not** in the repository; `.env.example` contains placeholders only
- [ ] No API keys, SMTP/IMAP passwords or real e-mail addresses in code, screenshots or logs
- [ ] If a key was ever committed, revoke it and rotate it (deleting the file is not enough)
- [ ] `n8n/workflows/*.json` re-exported if you changed them (n8n → workflow menu → *Download*, or `docker compose exec n8n n8n export:workflow --all --separate --output=/files/export`); exported workflows reference credentials by name/id only
- [ ] Evidence images in `docs/evidence/` replaced with your real run
- [ ] The README renders on GitHub (the Mermaid diagrams display automatically)
