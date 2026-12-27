# Database Schema (Sprint 1)

Source: [`shared/db/alembic/versions/001_initial_migration.py`](../shared/db/alembic/versions/001_initial_migration.py)

There are three tables. Primary keys are UUIDs created by the application. All times are stored with a time zone.

## `users`

| Column | Type | Rules |
|---|---|---|
| `id` | UUID | primary key |
| `name` | VARCHAR(255) | required |
| `email` | VARCHAR(255) | required, unique; also unique when letter case is ignored |
| `password_hash` | VARCHAR(255) | required, bcrypt hash |
| `role` | VARCHAR(20) | `user` (default), `admin` or `analyst` |
| `is_active` | BOOLEAN | default `true` |
| `created_at`, `updated_at` | TIMESTAMPTZ | default: current time |

## `jobs`

| Column | Type | Rules |
|---|---|---|
| `id` | UUID | primary key |
| `user_id` | UUID | required, `users.id`; jobs are deleted with the user |
| `status` | `job_status` | required: `queued`, `processing`, `completed`, `failed`, `cancelled` |
| `modality` | `modality_type` | required: `text`, `image`, `audio`, `video`, `multimodal` |
| `input_type` | VARCHAR(10) | `text` or `file` |
| `input_text` | TEXT | set only when `input_type` is `text` |
| `input_object_key` | VARCHAR(1024) | set only when `input_type` is `file` |
| `file_name` | VARCHAR(512) | optional |
| `file_size_bytes` | BIGINT | optional |
| `file_mime_type` | VARCHAR(128) | optional |
| `file_sha256` | VARCHAR(64) | optional |
| `priority` | SMALLINT | 1 to 10, default 5 |
| `retry_count` | SMALLINT | default 0 |
| `max_retries` | SMALLINT | default 3 |
| `queue_name` | VARCHAR(64) | optional |
| `worker_id` | VARCHAR(128) | optional |
| `error_message` | TEXT | error text; for a completed job, the result as JSON |
| `error_code` | VARCHAR(64) | optional |
| `queued_at`, `started_at`, `completed_at`, `deleted_at` | TIMESTAMPTZ | optional |
| `created_at` | TIMESTAMPTZ | default: current time |

## `reports`

| Column | Type | Rules |
|---|---|---|
| `id` | UUID | primary key |
| `job_id` | UUID | required, `jobs.id`; reports are deleted with the job |
| `report_type` | `report_type` | required: `pdf`, `json`, `html` |
| `status` | `report_status` | required: `pending`, `generating`, `completed`, `failed` |
| `minio_object_key` | VARCHAR(1024) | optional |
| `file_size_bytes` | BIGINT | optional |
| `file_sha256` | VARCHAR(64) | optional |
| `signed_url` | TEXT | optional |
| `signed_url_expires`, `generated_at` | TIMESTAMPTZ | optional |
| `generation_time_ms` | INTEGER | optional |
| `error_message` | TEXT | optional |
| `created_at` | TIMESTAMPTZ | default: current time |

Each job can have one report of each type. No PDF or HTML reports are made yet.
