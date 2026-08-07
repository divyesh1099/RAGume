# Database migrations

Alembic is the only supported production schema-change path.

- Apply migrations before application startup: `alembic upgrade head`.
- Inspect the deployed revision: `alembic current`.
- Inspect the expected revision: `alembic heads`.
- Back up an existing SQLite database, including its `-wal` file after a clean checkpoint, before first adoption.

The baseline migration creates a fresh schema or adopts the known legacy SQLite
shape using additive, versioned changes. It refuses an incompatible legacy shape
before altering it. The adoption boundary is intentionally irreversible because
Alembic cannot determine which tables predated adoption.

Production application startup only checks that the database is at `head`; it
does not create, stamp, or migrate schema. Development and tests automatically
upgrade to retain the existing local workflow.

## Legacy SQLite limitations

SQLite cannot attach foreign keys or `NOT NULL` constraints with the additive
legacy upgrade used here. Columns added during adoption are backfilled but keep
their historical nullable/no-foreign-key shape. Historical table-level
constraints also remain in place, including a globally unique profile name and
the correction-embedding uniqueness key that predates the provider column.
Correcting those constraints requires a separately reviewed table-rebuild
migration after data conflicts have been audited.
