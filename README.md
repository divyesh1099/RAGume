# RAG Resume Customizer

This repo contains an MVP1 implementation of the resume profile engine:

`documents -> extracted profile review -> canonical profile memory -> wiki / JD context`

The current focus is high-quality evidence ingestion, fast section-wise review, and saving a clean canonical profile memory, with retrieval and claim tooling still available in the backend for later flows.

## What MVP1 does

- Upload source documents such as `.txt`, `.md`, `.json`, `.pdf`, and `.docx`
- Extract text and store it as an evidence record
- Parse resumes with a layout-aware PDF parser, local resume NER, optional GPT refinement, and validation output
- Turn parser output into reviewable section claims for identity, links, skills, education, work experience, projects, and certifications
- Review extracted profile sections in Profile Studio, then save a canonical profile memory
- Auto-update the extracted profile identity, links, skills, education, work experience, and projects from uploaded evidence
- Chunk the text for retrieval
- Retrieve the most claim-rich chunks from the evidence store using lexical, structural, and optional embedding signals
- Extract candidate profile claims from retrieved context
- Deduplicate near-identical claims before they clutter review
- Score evidence strength and overclaim risk for each claim
- Manually approve or reject claims
- Save approved claims to a canonical profile claim store
- Build a lightweight profile graph from approved claims, skills, metrics, documents, and categories
- Manage multiple profiles with isolated evidence, claims, graph output, and wiki pages
- Update profile names, delete evidence, and remove entire profiles when needed
- Use dedicated pages for Evidence, Job Description, and Wiki instead of a single long workspace

## Tech choices

- `FastAPI` for the API
- `SQLite` for local MVP storage
- Hybrid retrieval: lexical BM25 + structural ranking + optional OpenAI-compatible embeddings such as Ollama + Qwen
- Optional LLM formatter for section-wise JSON cleanup after local parsing
- Optional LLM claim extraction when a compatible model endpoint is available
- Heuristic extraction fallback so the MVP works without an LLM
- Optional GPT resume JSON formatter on top of the local parser
- Lightweight entity graph built from approved claims instead of full GraphRAG over raw docs

## Quickstart

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

2. Start the API in local dev mode:

```bash
uvicorn app.main:create_app --factory --reload
```

Production-style local run (after the explicit backup and Alembic steps in the
[production-readiness runbook](docs/PRODUCTION_READINESS.md)):

```bash
./scripts/run_prod.sh
```

3. Open the app:

`http://127.0.0.1:8000/`

Pages:

- `http://127.0.0.1:8000/` for evidence upload and claim review
- `http://127.0.0.1:8000/job` for pasting or uploading a job description
- `http://127.0.0.1:8000/wiki` for browsing the approved profile wiki
- `http://127.0.0.1:8000/benchmarks` for running the parser benchmark against a gold resume dataset

4. In local development, API docs remain available at:

`http://127.0.0.1:8000/docs`

Production-like environments disable API docs by default.

## Environment variables

All settings are optional for local development.

```bash
APP_ENV=development
PUBLIC_BASE_URL=
SERVER_HOST=127.0.0.1
SERVER_PORT=8000
LOG_LEVEL=info
ALLOWED_HOSTS=127.0.0.1,localhost,testserver
SESSION_COOKIE_SECURE=
SESSION_COOKIE_DOMAIN=
SESSION_COOKIE_SAMESITE=lax
MAX_UPLOAD_SIZE_MB=25
GZIP_MINIMUM_SIZE=512
DATABASE_URL=sqlite:///./data/app.db
UPLOADS_DIR=./data/uploads
BENCHMARK_DATASET_DIR=
BENCHMARK_REPORTS_DIR=./data/benchmark-reports
BENCHMARK_DEFAULT_LIMIT=12
MAX_CHUNK_CHARS=1200
CHUNK_OVERLAP_CHARS=160
CLAIM_CONTEXT_TOP_K=6
MAX_CLAIMS_PER_RUN=10
ENABLE_LLM_EXTRACTOR=false
ENABLE_EMBEDDING_RETRIEVAL=false
ENABLE_RESUME_NER=true
ENABLE_RESUME_GPT_FORMATTER=true
OPENAI_API_KEY=
OPENAI_BASE_URL=http://127.0.0.1:11434/v1
OPENAI_MODEL=qwen3.5:latest
OPENAI_EMBEDDING_MODEL=qwen3-embedding:0.6b
RESUME_FORMATTER_MODEL=
RESUME_NER_MODEL_ID=oksomu/resume-ner
RESUME_NER_CACHE_DIR=./data/model-cache
RESUME_NER_MAX_TOKENS=512
ENABLE_JOB_APPLIER=false
JOB_APPLIER_HEADLESS=false
JOB_APPLIER_MODEL=
JOB_APPLIER_MAX_STEPS=40
JOB_APPLIER_USER_DATA_DIR=./data/job-applier-profile
```

If resume cleanup is weaker than expected, first check `ENABLE_RESUME_GPT_FORMATTER=true` in `.env`.
If the home screen shows `Heuristic mode`, the most common cause is `ENABLE_LLM_EXTRACTOR=false` in `.env`.
If document cards show embeddings as disabled or failed, check `ENABLE_EMBEDDING_RETRIEVAL`, `OPENAI_BASE_URL`, and that your Ollama models are available locally.
If you want parser-only resume extraction without API refinement, leave `ENABLE_RESUME_GPT_FORMATTER=false`.

## Production demo setup (single-instance pilot)

The current deployment target is a controlled, single-instance pilot. It is not
yet suitable for a multi-instance or broadly public service: SQLite, rate limits,
and workload-concurrency gates are local to one web process. Keep public
registration disabled and follow the complete [production-readiness
runbook](docs/PRODUCTION_READINESS.md) before exposing the service.

For a pilot, prepare `.env` for a public HTTPS domain:

```bash
APP_ENV=production
PUBLIC_BASE_URL=https://resume.yourdomain.com
ALLOWED_HOSTS=127.0.0.1,localhost,resume.yourdomain.com
SESSION_COOKIE_SECURE=true
SERVER_HOST=127.0.0.1
SERVER_PORT=8000
LOG_LEVEL=info
PUBLIC_REGISTRATION_ENABLED=false
BENCHMARKS_ENABLED=false
API_DOCS_ENABLED=false
RATE_LIMITS_ENABLED=true
ENABLE_JOB_APPLIER=false
```

Production-like startup fails if the database is not at the Alembic head, if
`ALLOWED_HOSTS=*`, or if Job Applier is enabled. Back up and rehearse the SQLite
migration first, then apply it explicitly while the service is stopped:

```bash
APP_ENV=production uv run --frozen alembic upgrade head
```

Do not use `alembic stamp head` to adopt an existing database; that bypasses the
legacy-shape and integrity checks in the baseline migration.

Start the app with the production runner:

```bash
./scripts/run_prod.sh
```

Check runtime status:

```bash
curl --fail --show-error http://127.0.0.1:8000/health
curl --fail --show-error http://127.0.0.1:8000/health/live
curl --fail --show-error http://127.0.0.1:8000/health/ready
```

Install the app as a user service so it comes back after restart:

```bash
./scripts/install_user_service.sh
systemctl --user status rag-resume-customizer.service
```

If you want the service to stay up after a full reboot before login, enable lingering once:

```bash
sudo loginctl enable-linger "$USER"
```

Wire Cloudflare Tunnel to the local app:

- Copy `deploy/cloudflared/ragume.example.yml` to `deploy/cloudflared/ragume.yml`
- Fill in your tunnel ID, credentials file path, and interview domain
- Point the ingress service at `http://127.0.0.1:8000`
- If `deploy/cloudflared/ragume.yml` exists, `./scripts/install_user_service.sh` also installs `ragume-cloudflared.service`

You can validate the setup with:

```bash
cloudflared tunnel --config ./deploy/cloudflared/ragume.yml ingress validate
cloudflared tunnel route dns <TUNNEL_ID_OR_NAME> resume.yourdomain.com
cloudflared tunnel --config ./deploy/cloudflared/ragume.yml run <TUNNEL_ID_OR_NAME>
```

The pilot deployment baseline includes:

- Secure cookie support for HTTPS domains
- Host allowlisting for public deployments
- Browser security headers, bounded request bodies, rate limits, and request IDs
- Health, liveness, and readiness endpoints
- Fail-closed production schema checks with versioned Alembic migrations
- `systemd` and Cloudflare Tunnel templates for startup automation

The remaining production gates, backup/restore procedure, credential incident
response, observability requirements, and exact verification commands are in
[docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md).

## Core API flow

## Benchmarking

If you have a gold dataset such as `~/Downloads/ragume_benchmark_gold_v0`, set:

```bash
BENCHMARK_DATASET_DIR=/home/your-user/Downloads/ragume_benchmark_gold_v0
```

Then open:

`http://127.0.0.1:8000/benchmarks`

The benchmark runner:

- loads `gold_annotation_template.csv` as the source of truth
- resolves files using `sample_pdf_manifest.csv`
- runs the same extraction pipeline the app uses
- scores fields like skills, experience, education, projects, links, and core identity fields
- saves the latest report under `BENCHMARK_REPORTS_DIR`

You can also trigger it by API:

```bash
curl -X POST "http://127.0.0.1:8000/benchmark/run" \
  -H "Content-Type: application/json" \
  -d '{"parser_backend":"auto","limit":12,"allow_remote_models":false}'
```

And inspect the latest saved report:

```bash
curl "http://127.0.0.1:8000/benchmark/latest"
```

## Job Applier

Give it a job posting URL and it opens a real, visible Chromium browser on your machine, navigates to the posting, and uses an LLM to fill in the application form from your profile data — pausing for you whenever it hits a login wall, CAPTCHA, or 2FA, and waiting for your explicit confirmation before clicking the final submit button. It never submits on its own.

Job Applier is a local-development feature only. `APP_ENV=production`,
`staging`, or `demo` refuses to start when `ENABLE_JOB_APPLIER=true`. Do not
enable it in a hosted web process until browser sessions have durable worker
ownership, leases, isolation, and recovery.

**Setup** (off by default):

```bash
pip install -e ".[job-applier]"
playwright install chromium
```

Then in `.env`:

```bash
ENABLE_JOB_APPLIER=true
```

The form-filling agent reuses the app's existing `OPENAI_MODEL`/`OPENAI_BASE_URL` settings, so it runs on your local Qwen-via-Ollama setup by default — no paid API required. Open `http://127.0.0.1:8000/job-applier`, paste a job posting link, and watch the browser window it opens on this machine. It attaches the resume most recently uploaded to the active profile.

**Optional: use a bigger or vision-capable model just for the agent.** Text-only element extraction can miss fields on heavily custom-styled forms (icon-only buttons, labels that aren't wired up programmatically). `JOB_APPLIER_MODEL` lets the agent use a different, larger model than the rest of the app without slowing everything else down; `JOB_APPLIER_VISION_MODEL` goes further and sends a screenshot of the current viewport alongside the DOM on every step, using a vision-capable model (e.g. `ollama pull qwen3-vl:8b`) to interpret it:

```bash
JOB_APPLIER_MODEL=qwen3.5:27b-q4_K_M
JOB_APPLIER_VISION_MODEL=qwen3-vl:8b
```

When `JOB_APPLIER_VISION_MODEL` is set it takes priority over `JOB_APPLIER_MODEL` for the agent's decisions, since it has to be the one actually looking at the screenshot. Both are optional and unset by default — the agent works text-only otherwise.

**Debugging model calls.** The step log in the local UI shows a summary.
`JOB_APPLIER_LLM_LOG_PATH` (`./data/job-applier-llm-log.jsonl` by default)
records PII-minimized metadata such as sizes and one-way digests. It does not
store raw prompts, screenshots, form values, reasoning, or model responses.
Restrict and rotate this log anyway because identifiers and timing metadata can
still be sensitive. Tail it locally or filter to one session:

```bash
tail -f data/job-applier-llm-log.jsonl
jq 'select(.application_id == "…")' data/job-applier-llm-log.jsonl
```

Caveats worth knowing before you turn this on:

- **Not headless by design.** The whole point is that you can see and take over the browser. It's meant for local, single-user use — session state lives in memory and does not survive a server restart.
- **Bot detection and CAPTCHAs are real.** Hardened ATS platforms (Workday, LinkedIn) may still block automated form-filling even with human handoff.
- **Check the site's terms of service.** LinkedIn in particular prohibits third-party application automation — that's on you as the account holder, this tool doesn't enforce or bypass it.
- **Always review before confirming submit.** The agent pauses and shows you the filled log before the final click; read it.

### 0. Create or list profiles

```bash
curl "http://127.0.0.1:8000/profiles"

curl -X POST "http://127.0.0.1:8000/profiles" \
  -H "Content-Type: application/json" \
  -d '{"name":"Document AI Profile"}'

curl -X PATCH "http://127.0.0.1:8000/profiles/<profile_id>" \
  -H "Content-Type: application/json" \
  -d '{"name":"Updated Profile Name"}'
```

### 1. Upload a document

```bash
curl -X POST "http://127.0.0.1:8000/documents/upload" \
  -F "profile_id=<profile_id>" \
  -F "parser_backend=auto" \
  -F "file=@sample_resume_source.txt"
```

### 2. Extract claims from retrieved evidence

```bash
curl -X POST "http://127.0.0.1:8000/documents/<document_id>/extract-claims?profile_id=<profile_id>" \
  -H "Content-Type: application/json" \
  -d '{"focus_areas":["python","rag","ocr"],"max_claims":8}'
```

### 3. Approve a claim

```bash
curl -X POST "http://127.0.0.1:8000/claims/<claim_id>/review?profile_id=<profile_id>" \
  -H "Content-Type: application/json" \
  -d '{"status":"approved"}'
```

### 4. View the profile database

```bash
curl "http://127.0.0.1:8000/profile/claims?profile_id=<profile_id>"
```

### 5. View the mini profile graph

```bash
curl "http://127.0.0.1:8000/profile/graph?profile_id=<profile_id>"
```

### 6. Delete evidence or a profile

```bash
curl -X DELETE "http://127.0.0.1:8000/documents/<document_id>?profile_id=<profile_id>"

curl -X DELETE "http://127.0.0.1:8000/profiles/<profile_id>"
```

### 7. Re-run the parser for an uploaded document

```bash
curl -X POST "http://127.0.0.1:8000/documents/<document_id>/reparse?profile_id=<profile_id>&parser_backend=auto"
```

### 7.5. Compare parser backends for one document

```bash
curl "http://127.0.0.1:8000/documents/<document_id>/parser-comparisons?profile_id=<profile_id>"

curl "http://127.0.0.1:8000/resume-parsers"
```

### 8. Parse a JD upload into text

```bash
curl -X POST "http://127.0.0.1:8000/job-description/parse" \
  -F "file=@job_description.pdf"
```

## Suggested next steps after MVP1

- Add OCR and image ingestion
- Add job description matching and explainable bullet selection
- Add wiki page generation from approved claims
- Add AI headshot and professional photo generation using submitted visual evidence
- Add a source-backed 3D face or full-body profile model using submitted photos and videos

## Parser Comparison

To compare the current parser against a Docling-backed parser and real OpenResume parser logic on one resume:

```bash
source .venv/bin/activate
python scripts/compare_resume_parsers.py /path/to/resume.pdf \
  --expect-name "Candidate Name" \
  --expect-email candidate@example.com \
  --expect-phone +15551234567 \
  --expect-work-count 3 \
  --expect-project-count 2 \
  --expect-education-count 1
```

The first OpenResume run will clone the official repository into `data/parser-cache/open-resume/` and install its npm dependencies. If you want to use the Docling comparison path on a fresh environment, install it with:

```bash
pip install docling --extra-index-url https://download.pytorch.org/whl/cpu
```
