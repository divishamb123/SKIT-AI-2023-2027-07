# How the Platform Works

A short guide to the parts of the system for readers who are new to it.

| Part | Compare it to | Built with | Code |
|---|---|---|---|
| Website | The shop window | Next.js, TypeScript | [`frontend/`](../frontend/) |
| API gateway | The front desk | FastAPI | [`services/api-gateway/`](../services/api-gateway/) |
| Login service | The ticket office | FastAPI, bcrypt, JWT, Redis | [`services/auth-service/`](../services/auth-service/) |
| Database | The filing cabinet | PostgreSQL, SQLAlchemy, Alembic | [`shared/db/`](../shared/db/) |
| File storage | The locker room | MinIO | [`core/storage.py`](../services/api-gateway/app/core/storage.py) |
| Job queue | The order rail in a kitchen | RabbitMQ | [`core/queue.py`](../services/api-gateway/app/core/queue.py) |
| Image, audio and text detectors | The three specialists | PyTorch | [`services/`](../services/) |

## The Parts

- **API gateway (port 8000).** The website sends every request here. The gateway checks who is signed in, how large the file is and what type it has, then passes the work on.
- **Login service (port 8006).** Passwords are stored only as bcrypt hashes. After sign-in the browser keeps two cookies that page scripts cannot read: a short-lived access token and a refresh token. Redis remembers valid refresh tokens, so signing out cancels them.
- **Database.** Holds users, jobs and reports. The tables are described in [`sprint1_db_schema.md`](sprint1_db_schema.md).
- **File storage.** Uploaded files and spectrogram images go into one MinIO bucket, `forensics-uploads`. The database keeps only the name of the file.
- **Job queue.** Image jobs wait in `image-detection-queue` and audio jobs in `forensics.audio.detect`. The audio worker retries a failing job up to three times and then moves it to `forensics.audio.dlx`.
- **Detectors.** Image runs on port 8004, audio on 8003 and text on 8007. Without its model files a detector answers `503` and gives no result.

## What Happens to an Upload

There are two routes:

1. **Direct** (used by the website). The gateway sends the file to the detector and returns the answer in the same request. Nothing is stored. Text always uses this route.
2. **Queued** (image and audio).
   1. The gateway stores the file in MinIO, writes a job to the database and puts a message in the queue. It answers `202` with a job number.
   2. A worker takes the message, loads the file, runs the detector and saves the result.
   3. The user asks for the result with `GET /api/v1/jobs/{job_id}`. Only the owner of a job can see it.

## What a Result Means

Every detector gives a score, not a proof. How often each one is wrong is written in the [image](generalization_results.md), [text](text_finetuning.md) and [audio](dev-khandelwal/AUDIO_GENERALIZATION_STUDY.md) results.
