# Production audit

Audit date: 2026-08-08

Scope: application trust model, authentication and tenant isolation, data and
database lifecycle, RAG correctness, document parsing, Job Applier, browser UI,
dependencies, deployment, and operations.

## Outcome

The audited release is suitable for a controlled, single-process pilot after
the explicit database rollout in `PRODUCTION_READINESS.md`. It is not approved
for a multi-instance or general-availability launch. The code-level critical
findings were corrected or fail-closed; the remaining launch gates require
infrastructure, operational ownership, or destructive repository coordination.

Status meanings:

- **Resolved**: corrected in this working tree and covered by regression tests.
- **Mitigated**: the dangerous path is disabled or bounded, but the long-term
  architecture is still required.
- **Open**: must be completed before the stated release boundary expands.

## Findings

| ID | Severity | Finding | Status | Resolution or required action |
|---|---|---|---|---|
| TRUST-01 | Critical | Extracted or model-produced facts could become profile truth without an explicit human decision. | Resolved | Generic and structured claims now remain pending. Only accepted/edited claims can be fused and saved as canonical memory. |
| TRUST-02 | Critical | Resume generation could consume unreviewed derived data or arbitrary retrieval fallback text. | Resolved | Generation now requires a saved reviewed canonical profile and reads only canonical fields. Unsupported model evidence IDs no longer fall back to arbitrary chunks. |
| TENANT-01 | Critical | Profile-graph rebuild was global, changed other tenants, regenerated public IDs, and ran at startup. | Resolved | Graph reconciliation is profile-scoped, stable-ID, deterministic, and idempotent. Startup-wide rebuild was removed; explicit repair is separate. A unique logical-edge constraint is in migration `0002`. |
| AGENT-01 | Critical | Browser automation accepted unsafe navigation targets and was exposed to SSRF/DNS-rebinding and redirect/subresource paths. | Resolved | Public-address validation, DNS pinning checks, redirect/subresource interception, and link checks cover the browser navigation boundary. |
| AGENT-02 | Critical | An ordinary model click could reach final application submission without a fresh, DOM-bound human authorization. | Resolved | Final submit requires a short-lived, one-time token bound to the captured page/control state. Reuse and stale state fail closed. |
| AGENT-03 | High | In-memory browser ownership and local profiles are unsafe for hosted multi-user recovery. | Mitigated | Per-user browser directories and locks were added, and production-like startup now rejects Job Applier entirely. Durable isolated workers, leases, recovery, and audit ownership remain open. |
| DATA-01 | Critical | SQLite WAL/SHM artifacts were tracked in Git; repository history can retain residual application rows even after files disappear from the current tree. | Open | Four current temporary sidecars are staged for deletion and database sidecars are ignored. Inventory/rotation and any coordinated history rewrite remain owner-approved incident work; rewriting history alone does not revoke exposed material. |
| DB-01 | Critical | Schema creation/mutation happened implicitly at application startup with no versioned deployment contract. | Resolved in code; rollout pending | Alembic baseline/adoption and `0002` were added. Production-like startup is read-only and fails unless the database is at head. The live database has deliberately not been upgraded. |
| DB-02 | High | Service-layer commits and non-atomic account/session creation made partial state possible. | Resolved for critical flows | Authentication/session creation and document ingestion now have route-owned commit/rollback behavior, upload cleanup hooks, duplicate-account race handling, and regression tests. |
| DB-03 | High | SQLite writes and expensive model/parser work cannot safely scale across workers. | Open | Keep one Uvicorn process for the pilot. Move to managed PostgreSQL, durable jobs, shared rate limiting, and durable object storage before multi-instance use. |
| PARSE-01 | Critical | Request streams, multipart batches, ZIP/DOCX expansion, PDFs, extracted text, layout objects, images, and chunks had incomplete resource bounds. | Resolved for deterministic limits | ASGI aggregate byte limits now run before multipart parsing; services stream with per-file limits. Archive, PDF, geometry, image-pixel, text, page, layout/resource, and chunk ceilings return controlled 413 responses. |
| PARSE-02 | High | Native/third-party parser code still runs in the web-process resource domain. | Open | Execute PDF/Docling/OCR work in isolated subprocesses or durable workers with wall-time, CPU, RSS, file, and syscall/network restrictions before accepting hostile public uploads. |
| AUTH-01 | High | Authentication performed avoidable writes on reads and leaked account-existence timing. | Resolved | Missing-user password verification uses a dummy hash; session `last_seen` writes are throttled; expired-session sweeping was removed from every authenticated read. |
| API-01 | High | Blocking SQLAlchemy, parser, filesystem, and model calls ran in async route handlers and could block the event loop. | Resolved for the current single process | Blocking route handlers and session dependencies are synchronous so FastAPI offloads them to worker threads. Explicit upstream timeouts/retries and workload gates were added. |
| API-02 | High | Public/development surfaces and permissive host/proxy settings could be carried into production. | Resolved | Production-like defaults disable registration, benchmarks, and API docs; wildcard hosts and hosted Job Applier fail startup. Proxy trust defaults to loopback. |
| API-03 | Medium | Rate limits and expensive-workload gates were absent. | Mitigated | Bounded process-local limits cover auth, uploads, research, benchmarks, and Job Applier start. A shared ingress limiter is still required beyond one process. |
| WEB-01 | High | Dynamic API values entered `innerHTML`, including identifiers placed in attributes. | Resolved | Dynamic scalars and IDs are escaped; research rendering uses DOM text nodes and validated HTTP(S) links. Hostile-payload browser regressions cover major views. |
| WEB-02 | High | Stale asynchronous research responses and logout state could expose or overwrite data in the wrong workspace. | Resolved | Requests are abortable and generation-guarded; 401/logout clears profile-local storage and sensitive DOM state. Company research is explicit rather than automatic. |
| RAG-01 | High | Retrieval caching did not reliably include content identity and evidence scoring was too permissive. | Resolved | Cache identity includes a content fingerprint; claim support is lexically/quantitatively grounded; formatter output is rejected when it invents facts. |
| RAG-02 | High | Company research mixed current-search intent with unverified/fallback knowledge and unsafe citation handling. | Resolved | Research requires a configured live client, sanitizes URLs and citations, validates response structure, and does not present training-memory fallback as current research. |
| SUPPLY-01 | Critical | The dependency set was unlocked and included versions with known vulnerabilities. | Resolved | `uv.lock` is committed; vulnerable PDF/transformer ranges were upgraded; CI audits the exported runtime lock. Current audit reports no known vulnerabilities. |
| CI-01 | High | There was no enforced release test, syntax, lock, or dependency-audit workflow. | Resolved | Pinned GitHub Actions run locked installation, Python/JavaScript checks, dependency audit, and the full test suite. Dependabot covers Python and Actions. |
| OPS-01 | High | Deployment lacked strict migration, backup/restore, readiness, and hardened service guidance. | Resolved for pilot procedure | Health/readiness checks, security headers, secure defaults, hardened systemd templates, and a backup/rehearsal/restore runbook were added. |
| OPS-02 | High | Central observability, incident response, privacy retention/export/deletion, and tested off-host recovery are not implemented. | Open | Complete the operations and privacy gates in `PRODUCTION_READINESS.md` before general availability. |

## Verification evidence

- Existing environment: `191 passed`.
- Fresh isolated environment from `uv.lock`: `191 passed`.
- Runtime dependency audit: `No known vulnerabilities found`.
- Alembic tests cover new, legacy-adoption, ahead/behind, and malformed schema
  states; the migration was rehearsed on a disposable copy, not the live file.
- Python compilation, every static JavaScript syntax check, shell syntax,
  `uv lock --check`, and `git diff --check` pass.
- Disposable Chrome/Playwright story passed:
  registration -> profile creation -> evidence upload -> generation rejected
  before review -> 16 claims reviewed -> canonical profile saved -> 1,221
  character resume generated -> logout state cleared.
- Browser verification found no unexpected page errors, console errors, HTTP
  failures, blank views, or framework overlays. A missing favicon 404 found by
  this check was corrected.

## Release boundary and next decisions

No live database, remote repository, credential, deployment, or Git history was
changed during this work. The implementation is uncommitted in the working
tree. Before launching the pilot, follow `PRODUCTION_READINESS.md` exactly and
obtain explicit approval for the live backup/migration. Credential rotation and
any history rewrite require repository/provider owners and a coordinated
incident window.
