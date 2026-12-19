# Render Deployment — API Service Setup

How the API service is deployed to [Render](https://render.com) as a
**native Python web service** (no Dockerfile on this deployment target —
see [Docker](../README.md#9-docker) for the separate, containerized path
used for local/self-hosted deployment).

## Why this needs its own setup, beyond a plain `pip install`

Every route except two serves entirely from the committed `artifacts/`
tree (the frozen model bundle and features snapshot) — a fresh clone with
no `data/` already has everything they need. `POST /predict` and
`GET /races/upcoming` are the disclosed exception: they need the
gitignored, never-committed `data/` tree (a `master_dataset.parquet`-shaped
frame plus several raw dimension CSVs) to materialize a feature row for a
race that hasn't been through the batch pipeline yet — see
[docs/pre_race_materialization.md](pre_race_materialization.md) for the
full architecture and why that gap exists at all.

Render builds this repository directly from source. There is no GitHub
Actions cache here, and no `artifacts/`-tree equivalent for this specific
training-side data — so unlike a local checkout (where `data/` is just
however you last built it) or CI (which restores `data/` from a durable
GitHub Release asset before every retrain run — see
[docs/retrain_workflow_setup.md](retrain_workflow_setup.md)), a fresh
Render build starts with **no `data/` at all**, which is exactly why
`data/processed/master_dataset.parquet` was missing: nothing had ever
provisioned it there.

## The fix: provision `data/` at build time, from the same durable seed

`scripts/render_build.sh` and `scripts/provision_upcoming_race_data.sh`
close this gap by reusing the **exact same** durable `data-seed` GitHub
Release asset the scheduled retrain workflow's own cache-eviction fallback
already depends on (`.github/actions/restore-data-seed`) — not a second,
parallel mechanism. The provisioning script:

1. Downloads and extracts that release asset into `data/` (skipped if
   `data/races.csv` is already present — in practice this never triggers
   on Render itself, since Render's build compute is fully isolated per
   deploy with no access to a prior deploy's disk; see "Performance &
   trade-offs" below. The check still matters for local runs or any other
   environment where `data/` might already be there).
2. Runs `scripts/ingest_jolpica.py` to backfill any races completed since
   that snapshot was taken — keeps "the next race with no result yet"
   accurate on every deploy, not frozen at the seed's own date.
3. Rebuilds `data/interim/*.parquet` and
   `data/processed/master_dataset.parquet` (`src.data.build_interim`,
   `src.pipelines.build_dataset`) from whatever `data/` now holds.

**This never runs model training, registration, or promotion** — Render
serves from the already-frozen, committed `artifacts/` bundle exactly like
every other deployment target; this script only ever touches the
gitignored `data/` tree, never `artifacts/`.

**Nothing here is fatal to the deploy.** A failure anywhere in
provisioning (a GitHub or jolpica-f1 outage, a rate limit) is logged as a
warning and the build still succeeds — `POST /predict` and
`GET /races/upcoming` alone degrade to `503` in that case
(`app/upcoming_prediction_service.py`'s `ensure_materialization_data()`
already implements exactly this contract at the application layer; this
script is the same non-fatal philosophy one layer up, at the deployment
level). Every other route is never affected by anything in this script.

**A refused ingest is loud, not silent.** If `ingest_jolpica.py` refuses to
write (a guard failed, or the source was unreachable), the build still
succeeds and the last good snapshot is served, but
`provision_upcoming_race_data.sh` exits `2` and `render_build.sh` prints a
`STALE DATA` banner plus the ingest report's problems instead of
"provisioned successfully". Exit `1` still means the data is missing or
unusable. Search the build log for `STALE DATA` after a deploy.

## Render service configuration

**Runtime:** Python (native — not Docker).

**Build Command:**
```
bash scripts/render_build.sh
```

**Start Command:**
```
uvicorn app.api:app --host 0.0.0.0 --port $PORT
```
(`--host 0.0.0.0 --port $PORT` is required by Render regardless of this
data-provisioning fix — Render assigns the port dynamically via `$PORT`
and only proxies to a service listening on all interfaces; the
`uvicorn app.api:app` form used elsewhere in this repo's docs assumes a
fixed local port and is for local/Docker use only.)

**Environment variables:** every `F1_*` setting from
[`.env.example`](../.env.example) is supported the same way here as
anywhere else (see [docs/user_guide.md](user_guide.md#configuration)) — set
them in Render's dashboard under the service's Environment tab, not a
committed `.env` file. Nothing Render-specific is needed beyond the Build
and Start commands above.

## Known limitation this does not remove

`app/upcoming_prediction_service.py`'s `ensure_materialization_data()`
loads `data/interim/race_weather.csv` unconditionally today — even though
the served model excludes the wet-weather feature group by default (see
[README's Data & ML Pipeline section](../README.md#7-data--ml-pipeline)).
If that one file is ever absent, `POST /predict` degrades to `503` the
same as any other missing input, purely as a side effect of that
unconditional load — not because weather is actually required for a
prediction. `scripts/provision_upcoming_race_data.sh` surfaces this
explicitly as a warning if it happens, rather than failing silently.

## Performance & trade-offs

Measured, not estimated, on a developer machine on a typical broadband
connection. Rows were measured at different times, as their notes say:

| Step | Measured time | Notes |
|---|---|---|
| Download `data-seed.tar.gz` | ~1.2s | Timed on the earlier, larger asset (20,531,056 bytes). The current packaging command produces 9,254,894 bytes (~8.8 MiB), built locally 2026-12-06; that archive's download has not been timed |
| Extract | ~0.3s | → a ~29 MB `data/` tree (current packaging command, local) |
| `scripts/ingest_jolpica.py` | ~125s | Measured 2026-12-05 on a developer machine, on a repaired local copy of `data/` (not the published asset, not on Render): 57 jolpica-f1 requests, 2s apart, to check a 22-round season with no new race. A 12-race backfill took about 80–90 requests, ~220s. Grows with the number of completed rounds in the season |
| `src.data.build_interim --target all` | ~0.9s | Pure pandas transforms over already-local CSVs |
| `src.pipelines.build_dataset` | ~1.0s | Join-only, no feature engineering |
| **Data-provisioning total** | **~2m 8s** | The four steps above, combined |
| `pip install -r requirements.txt` (no cache, full `[dev]` extra) | ~2m 7s | Pre-existing cost, unrelated to this fix — dominates total build time |
| **Estimated total build time** | **~4.5 min** | Provisioning + install |

**Fit against Render's documented limits** ([Render build pipeline docs](https://render.com/docs/build-pipeline)):
- **Build timeout: 120 minutes.** ~4.5 minutes used ⇒ roughly **25×** headroom.
- **Build disk cap: 16 GB.** The installed dependency set (~1.5 GB, measured
  in a clean venv with the full `[dev]` extra) plus the ~29 MB `data/` tree
  and the Parquet files the build writes into it ⇒ **about 1.55 GB used,
  ~10%** of the cap.

Both fit comfortably, with large margin — this is not a close call.

### Trade-offs worth knowing about

- **Every Render deploy re-does the full download + backfill + rebuild,
  with no cross-deploy caching possible.** Render's own docs state build
  compute is fully isolated from any running instance's disk ("Builds
  don't have access to your running service instance's resources... This
  is because pipeline tasks run on completely separate compute") — this
  holds regardless of whether a persistent disk is attached to the
  service, since a persistent disk mounts to the *runtime* instance, not
  the *build* environment. Concretely: the `data/races.csv`
  already-present check in `scripts/provision_upcoming_race_data.sh` is a
  real optimization for local re-runs, but a no-op on Render — the ~2m 8s
  cost is paid on every single deploy, not just the first one. That's
  still comfortably cheap, so this is a documented characteristic, not a
  problem to fix.
- **Freshness depends on deploy cadence, not a schedule.** Unlike the
  GitHub Actions retrain workflow (which runs weekly regardless), Render
  only rebuilds `data/` when a deploy actually happens. A service left
  running for a long stretch without a redeploy will keep serving
  `POST /predict`/`GET /races/upcoming` against whatever `data/` its *last*
  deploy provisioned — correct, not stale in a way that breaks anything
  (the served model and every other route are entirely unaffected either
  way), but worth knowing if "next race" ever looks behind the real
  calendar: that means it's time to redeploy, not a bug in this script.
- **jolpica-f1's 500 req/hour rate limit is not a concern at normal deploy
  cadence** but could become one for a service redeployed repeatedly in a
  short window (e.g. rapid iterative deploys while debugging something
  unrelated): each deploy pays the season check (57 requests for 22
  completed rounds) whether or not anything new is found, so about 8 such
  deploys fit in an hour.
- **The seed asset carries ~25.5 MB of CSVs this pipeline never reads**
  (mostly `lap_times.csv`, plus `pit_stops.csv`, `constructor_results.csv`,
  `sprint_results.csv` and `seasons.csv`, all outside the 9 tables
  `src.integration.build_master_dataset` joins on). Harmless at this size (a
  ~9 MB download is trivial against the limits above), but a leaner Render-specific seed
  containing only the required tables would shrink both the download and
  the extracted footprint further — a real future optimization, not
  implemented here since there's no measured need for it.
- **`requirements.txt` installs the full `[dev]` extra** (pytest, ruff,
  `notebook`/Jupyter, `pip-audit`) on Render, none of which the running API
  needs — analogous to `docker/Dockerfile.api` using a slim,
  serving-only `docker/requirements-api.txt` instead. This is the dominant
  cost in the total build time above and is unrelated to this fix (it
  predates it); switching Render's Build Command to a runtime-only install
  would cut it, but is a separate, optional optimization, not required for
  correctness or to fit within Render's limits.

## One-time verification

A `data-seed` asset packaged with the command in Part 1 of
[docs/retrain_workflow_setup.md](retrain_workflow_setup.md) holds the raw CSVs
and `data/interim/race_weather.csv`, but no `data/processed/` and no interim
Parquet files: every build recreates those (step 3 above). So on the first
build after an upload, check the log for:

- no `data/interim/race_weather.csv missing` warning (no step rebuilds that
  file, and `POST /predict` returns 503 without it);
- no `build_dataset failed` error (`POST /predict` returns 503 without the
  master dataset);
- no `ingest_jolpica.py failed` warning. Ingestion compares the seed's
  current-season rows with the source and fails if they differ; the snapshot is
  then used as is, so repair the data and upload the seed again.

An asset uploaded before this packaging command may also contain `archive.zip`
and prebuilt Parquet files. The build does not need them.
