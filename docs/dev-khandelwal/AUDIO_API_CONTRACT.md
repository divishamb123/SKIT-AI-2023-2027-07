# Audio Detection API Contract

**Service:** API Gateway (`services/api-gateway`)
**Author:** Dev Khandelwal (23ESKCA035)

---

## POST /api/v1/detect/audio

Upload an audio file for deepfake detection.

**Auth:** JWT Bearer token required

**Query Parameter (optional):**

| Parameter | Type | Default | Allowed Values |
|---|---|---|---|
| `threshold_mode` | string | `balanced` | `balanced` ($\tau = 1.7633$), `high_security` ($\tau = 2.4$), `forensic` ($\tau = 0.8$) |

**Request:** `multipart/form-data`

| Field | Type | Constraints |
|---|---|---|
| `file` | binary | Max 20 MB. Allowed types: `audio/wav`, `audio/x-wav`, `audio/flac`, `audio/ogg`, `audio/mpeg`, `audio/mp3`, `audio/mp4` / `audio/x-m4a` (`.m4a`), `audio/aac`, `audio/webm` |

**Response 202 Accepted:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "threshold_mode": "balanced",
  "message": "Audio successfully uploaded and queued for detection."
}
```

**What happens after 202:**
1. File is stored in MinIO under a UUID-based key
2. A job record is created in PostgreSQL with status `queued`
3. A message is published to RabbitMQ queue `forensics.audio.detect` with `options.threshold_mode`
4. The audio-service worker picks up the job, runs AASIST-L inference + `ThresholdCalibrator`, and updates the job status to `completed` or `failed`

**Check job result:** `GET /api/v1/jobs/{job_id}`

**Error responses:**

| Code | Meaning |
|---|---|
| 401 | Missing or invalid JWT |
| 413 | File exceeds 20 MB |
| 415 | Unsupported MIME type |
| 422 | Invalid `threshold_mode` query parameter |
| 429 | Rate limit exceeded (20 requests/minute) |
| 500 | MinIO upload or RabbitMQ publish failed |

---

## GET /api/v1/detect/audio/thresholds

Returns all supported AASIST-L threshold operating profiles, default mode, temperature, and ASVspoof 2019 LA baseline EER reference.

---

## GET /api/v1/detect/audio/health & POST /api/v1/detect/audio/direct

Synchronous gateway proxy routes for live frontend workbench inspection:
- `GET /api/v1/detect/audio/health` — forwards `audio-service /internal/health` (`200` healthy / `503` degraded when weights absent)
- `POST /api/v1/detect/audio/direct?threshold_mode=balanced|high_security|forensic` — validates audio format + size, forwards multipart upload to `POST /internal/detect`, and returns `verdict`, `ai_probability`, `calibrated_verdict`, `calibrated_probability`, `confidence_tier`, `active_threshold`, `raw_score`, and `anomaly_flags` immediately without RabbitMQ.

**Audio Service Internal Endpoints:**
- `GET /internal/health` — includes `threshold_mode` and `decision_threshold`
- `GET /internal/threshold` — returns active calibrator state and full profile specifications
- `POST /internal/detect` — synchronous multipart inference endpoint used by Gateway direct proxy

---

## GET /api/v1/jobs/{job_id} & GET /api/v1/jobs/{job_id}/artifact

Returns current status and parsed completion telemetry of a detection job, plus its MinIO spectrogram PNG when generated.

**Auth:** JWT Bearer token required (must own the job)

**Response 200 (`GET /api/v1/jobs/{job_id}`):**
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "modality": "audio",
  "file_name": "sample.wav",
  "created_at": "2026-10-15T10:30:00Z",
  "started_at": "2026-10-15T10:30:01Z",
  "completed_at": "2026-10-15T10:30:02Z",
  "result": {
    "modality": "audio",
    "verdict": "LIKELY_AI",
    "ai_probability": 0.914,
    "calibration": {
      "active_mode": "high_security",
      "active_threshold": 2.4,
      "calibrated_verdict": "spoof"
    },
    "spectrogram_object_key": "spectrograms/550e8400-e29b-41d4-a716-446655440000/melspec.png"
  },
  "error_message": null
}
```
- `GET /api/v1/jobs/{job_id}/artifact` streams the MinIO spectrogram PNG (`image/png`) recorded in `result.spectrogram_object_key` / `Report`.
