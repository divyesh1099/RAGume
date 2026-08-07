# Production readiness

## Current release boundary

This repository can support a controlled, single-instance pilot behind HTTPS.
It is not yet a general-availability, multi-instance service.

The current database is SQLite in WAL mode. The current Alembic head is
`0002_profile_graph_edge_identity`; production-like application startup checks
that the configured database is at the repository head and never creates,
stamps, or upgrades it. An empty or legacy unversioned database must be upgraded
explicitly before the web process starts.

Keep the pilot to one Uvicorn process and a small set of invited users. The
following controls are process-local and reset on restart:

- request rate-limit windows;
- ingestion, research, and benchmark concurrency gates; and
- any local in-memory work ownership.

SQLite permits only one writer at a time, and uploaded files live on the local
filesystem. Multiple workers or replicas would bypass the controls and would
not have a safe shared storage model. Before a broader launch, move to a managed
relational database, shared rate limiting, durable background jobs, and durable
object storage.

## Production environment baseline

Start from `.env.example`, keep `.env` out of Git, set mode `0600`, and make the
service account and its data directories private. At minimum, set these values
deliberately:

```dotenv
APP_ENV=production
PUBLIC_BASE_URL=https://resume.example.com
SERVER_HOST=127.0.0.1
ALLOWED_HOSTS=127.0.0.1,localhost,resume.example.com
SESSION_COOKIE_SECURE=true
SESSION_COOKIE_SAMESITE=lax
PUBLIC_REGISTRATION_ENABLED=false
BENCHMARKS_ENABLED=false
API_DOCS_ENABLED=false
RATE_LIMITS_ENABLED=true
ENABLE_JOB_APPLIER=false
```

Use the real HTTPS hostname and an explicit host allowlist; `*` is rejected in
production-like environments. Keep the application bound to loopback behind the
trusted reverse proxy. `scripts/run_prod.sh` trusts forwarded headers from
`127.0.0.1` by default; set `FORWARDED_ALLOW_IPS` only to the actual proxy source
addresses. Do not trust every address.

Production-like environments default public registration, benchmarks, and API
documentation off when their settings are blank. Set them explicitly to `false`
to make intent reviewable. Rate limiting is on by default, but it is not a
substitute for a proxy/WAF or shared limiter.

Treat API keys, tunnel credentials, session material, resume files, generated
documents, database backups, and model-call metadata as secrets or sensitive
personal data. Keep third-party model endpoints private where possible, define
data-retention periods, and verify the provider's retention/training terms
before sending resume or application content.

### Job Applier prohibition

Job Applier must remain disabled in production, staging, and demo. The
application deliberately refuses to start in those environments when
`ENABLE_JOB_APPLIER=true`. It remains a local, single-user developer feature
until browser sessions run in isolated workers with durable ownership, leases,
timeouts, recovery, and an auditable human-confirmation boundary.

## SQLite migration and deployment

The first baseline/adoption migration is intentionally irreversible. It checks
SQLite integrity, foreign keys, the known legacy shape, and duplicate unique
keys before making additive changes. Migration `0002` removes duplicate logical
profile-graph edges before adding a uniqueness constraint. Never replace the
upgrade with `alembic stamp head`: stamping would bypass those checks.

### 1. Install the locked release

From the release checkout:

```bash
uv sync --frozen --extra dev
chmod 600 .env
install -d -m 700 data data/uploads data/benchmark-reports backups
uv lock --check
```

Run the complete verification suite below before touching the deployed
database.

### 2. Stop writes and create a verified backup

Stop the web service (and any other process using the database), then checkpoint
WAL and make a SQLite-native backup. Replace the example timestamp with the
actual UTC deployment timestamp. These commands use the default `data/app.db`;
if `DATABASE_URL` selects another file, replace that path consistently.

```bash
systemctl --user stop rag-resume-customizer.service
sqlite3 data/app.db 'PRAGMA wal_checkpoint(TRUNCATE); PRAGMA quick_check; PRAGMA foreign_key_check;'
BACKUP_FILE=backups/app-predeploy-20260808T120000Z.db
sqlite3 data/app.db ".backup '$BACKUP_FILE'"
chmod 600 "$BACKUP_FILE"
sqlite3 "$BACKUP_FILE" 'PRAGMA quick_check; PRAGMA foreign_key_check;'
sha256sum "$BACKUP_FILE" > "$BACKUP_FILE.sha256"
tar --create --file backups/uploads-predeploy-20260808T120000Z.tar data/uploads
chmod 600 backups/uploads-predeploy-20260808T120000Z.tar
sha256sum backups/uploads-predeploy-20260808T120000Z.tar > backups/uploads-predeploy-20260808T120000Z.tar.sha256
```

A successful `quick_check` prints `ok`; `foreign_key_check` prints no rows.
Inspect the checkpoint result and do not continue if it reports busy pages or
if either integrity check fails. Back up `data/uploads` in the same maintenance
window because the database and evidence files form one recovery set. Encrypt
off-host backups and test their retention policy.

For a new deployment with no database file, skip the source backup but retain a
pre-deployment snapshot of the empty data volume.

### 3. Rehearse the exact migration on the backup

Never use the live file for rehearsal:

```bash
cp -- "$BACKUP_FILE" /tmp/ragume-migration-rehearsal.db
DATABASE_URL=sqlite:////tmp/ragume-migration-rehearsal.db APP_ENV=production uv run --frozen alembic heads
DATABASE_URL=sqlite:////tmp/ragume-migration-rehearsal.db APP_ENV=production uv run --frozen alembic upgrade head
DATABASE_URL=sqlite:////tmp/ragume-migration-rehearsal.db APP_ENV=production uv run --frozen alembic current
sqlite3 /tmp/ragume-migration-rehearsal.db 'PRAGMA quick_check; PRAGMA foreign_key_check;'
```

Confirm that `alembic current` reports the same revision as `alembic heads`
(`0002_profile_graph_edge_identity` for this release) and both SQLite checks
succeed. Investigate any baseline refusal; do not stamp around it.

### 4. Upgrade once, then start one process

With the service still stopped and `DATABASE_URL` pointing at the intended live
database:

```bash
APP_ENV=production uv run --frozen alembic heads
APP_ENV=production uv run --frozen alembic current
APP_ENV=production uv run --frozen alembic upgrade head
APP_ENV=production uv run --frozen alembic current
sqlite3 data/app.db 'PRAGMA quick_check; PRAGMA foreign_key_check;'
systemctl --user start rag-resume-customizer.service
systemctl --user status rag-resume-customizer.service
```

Do not start the service if the configured `DATABASE_URL` differs from the file
that was backed up and rehearsed. The provided production runner starts one
Uvicorn process; do not add workers or replicas while using the current storage
and process-local controls.

### 5. Verify and observe

```bash
curl --fail --show-error http://127.0.0.1:8000/health/live
curl --fail --show-error http://127.0.0.1:8000/health/ready
curl --fail --show-error http://127.0.0.1:8000/capabilities
journalctl --user -u rag-resume-customizer.service --since '10 minutes ago' --no-pager
```

Readiness must return HTTP 200 with database and runtime-directory checks
healthy. Confirm through the HTTPS hostname that secure session cookies work,
registration, benchmarks, and API docs are unavailable, accounts cannot access
each other's profiles, and this story completes:

`upload evidence -> review pending claims -> save canonical profile -> generate resume`

### Rollback and restore

The baseline has no downgrade path. Rollback means stopping writes, restoring a
verified pre-migration database and its matching uploads snapshot, then running
the prior compatible application release. Preserve the failed database and WAL
sidecars for investigation; do not overwrite the only copy. Before restart,
run `quick_check` and `foreign_key_check` on the restored database and confirm
the prior release expects its schema. Exercise this restore into an isolated
directory before every major launch and at least quarterly thereafter.

## Observability and operations gates

The application emits request-completion/failure logs with an `X-Request-ID`
correlation value and exposes `/health/live` and `/health/ready`. The systemd
unit restarts the process and applies a basic OS hardening profile.

Before general availability, add and test:

- centralized, access-controlled logs with redaction and retention limits;
- error reporting, latency/throughput metrics, traces, and alert ownership;
- alerts for readiness failures, elevated 5xx/429 rates, latency, disk space,
  SQLite lock contention, queue backlog, and backup failures;
- encrypted off-host database and upload backups with measured recovery point
  and recovery time objectives;
- a documented restore drill and incident/on-call procedure;
- audit events for security-sensitive profile, account, and submission actions;
- parser/model resource isolation, timeouts, and durable work queues; and
- privacy review, deletion/export workflows, retention enforcement, and vendor
  data-processing review.

Do not log raw resumes, prompts, form values, model responses, cookies, API keys,
or authentication tokens. Request IDs should correlate events without becoming
an identity or secret.

## Credential and Git-history incident gate

If any credential or sensitive `.env` value was ever committed, copied to an
issue, printed in CI, or pushed to a remote, treat it as compromised even if it
was later deleted from the working tree.

The launch gate is:

1. inventory every exposed credential and affected environment without copying
   secret values into tickets or chat;
2. revoke/rotate at the provider first, update the deployment through the
   approved secret store, and verify the old credential no longer works;
3. inspect provider and application audit logs for misuse;
4. preserve incident evidence and notify affected owners;
5. only then perform a separately approved, coordinated Git-history rewrite if
   required by policy; and
6. invalidate or replace all affected clones, forks, pull requests, caches,
   artifacts, and deployment bundles.

A history rewrite is destructive, requires repository-owner approval and a
coordinated force-push window, and does not revoke a credential or erase copies
already fetched. Credential rotation is mandatory; history cleanup is a
secondary containment step. No production launch should proceed while a known
exposed credential remains valid.

## Exact release verification commands

Run from the repository root on the exact release checkout:

```bash
uv lock --check
uv sync --frozen --extra dev
uv run python -m compileall -q app migrations
find app/static -type f -name '*.js' -print0 | xargs -0 -n1 node --check
bash -n scripts/run_prod.sh scripts/install_user_service.sh
git diff --check
uv export --frozen --no-dev --no-emit-project --no-annotate --no-header --output-file /tmp/ragume-audit-requirements.txt
uv run pip-audit --requirement /tmp/ragume-audit-requirements.txt
APP_ENV=test ENABLE_LLM_EXTRACTOR=false ENABLE_EMBEDDING_RETRIEVAL=false ENABLE_RESUME_NER=false ENABLE_RESUME_GPT_FORMATTER=false ENABLE_JOB_APPLIER=false uv run pytest -q
```

Then rehearse migrations on a disposable backup as described above and run the
HTTPS browser smoke test. A passing unit suite alone is not a production signoff.
