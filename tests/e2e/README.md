# End-to-End Integration Tests

These are **live tests** against the running services. They do not run in CI, except `verify_audio_pipeline.py --in-process`. They were last run on 26 December 2026 with all services started without Docker; the Docker setup itself has not been tried yet.

## Prerequisites

```bash
# From repo root — start all services
docker-compose up -d

# Wait for all services to be healthy (usually ~30s)
docker-compose ps
```

All services must show `Up` or `healthy` before running any phase script.

## Test Phases

| Script | Tests | Requires |
|---|---|---|
| `verify_phase_a.py` | MinIO upload + RabbitMQ publish | MinIO, RabbitMQ |
| `verify_phase_b.py` | Sign-in, image job submit, job status, sign-out | All services |
| `verify_phase_c.py` | Full job state machine (queued → processing → completed) | All services + stub-consumer |
| `verify_phase_d.py` | Website in a browser: register, sign out, wrong password, sign in, image scan | All services + frontend on port 3000 |
| `verify_audio_pipeline.py` | Real 2s `.wav` → `POST /detect/audio?threshold_mode=high_security` → RabbitMQ → `audio-service` → job result | All services (none with `--in-process`) |

## Running

```bash
# From repo root
python tests/e2e/verify_phase_a.py
python tests/e2e/verify_phase_b.py
python tests/e2e/verify_phase_c.py
python tests/e2e/verify_audio_pipeline.py
python tests/e2e/verify_audio_pipeline.py --in-process  # one process, with stand-ins

# Phase D also needs Playwright browsers installed
pip install playwright
playwright install chromium
python tests/e2e/verify_phase_d.py
```

## Notes

- Test users (`phaseb_user@test.com`, `phasec_user@test.com`, `phased_…@test.com`) are created on demand by the scripts. If they already exist in the DB, the register call returns 400 (expected — the script ignores this).
- Phase C polls for up to 60 seconds waiting for `completed`. If `stub-consumer` is not running, the job will stay in `queued` and the test will fail.
- Phase D requires the React frontend running on `localhost:3000`. It uses headless Chromium (Playwright).
- These tests use the real services. The one exception is `verify_audio_pipeline.py --in-process`, which uses stand-ins for the database, queue, storage and model.
