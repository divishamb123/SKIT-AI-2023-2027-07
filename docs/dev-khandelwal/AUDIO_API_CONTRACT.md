# Audio Detection API

**Service:** API gateway (`services/api-gateway`)  
**Author:** Dev Khandelwal (23ESKCA035)

| Route | Sign-in needed | Purpose |
|---|---|---|
| `POST /api/v1/detect/audio` | Yes | Queue a file and get a job number |
| `GET /api/v1/jobs/{job_id}` | Yes, as owner | Status and result of a job |
| `GET /api/v1/jobs/{job_id}/artifact` | Yes, as owner | Spectrogram of a finished audio job (PNG) |
| `POST /api/v1/detect/audio/direct` | No | Score a file at once; nothing is stored |
| `GET /api/v1/detect/audio/thresholds` | No | The three threshold profiles |
| `GET /api/v1/detect/audio/health` | No | `200` when the model is loaded, `503` when it is not |

Sign-in uses the `access_token` cookie that `/api/v1/auth/login` sets.

## Input for Both Upload Routes

- Form field `file`: WAV, FLAC, OGG, MP3, M4A, AAC or WebM, at most 20 MB.
- Query parameter `threshold_mode` (optional): `balanced` (1.7633, default), `high_security` (2.4) or `forensic` (0.8). A clip counts as real when its raw score is above the threshold.

## `POST /api/v1/detect/audio`

Answer `202`:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "threshold_mode": "balanced",
  "message": "Audio successfully uploaded and queued for detection."
}
```

The file goes to MinIO, the job to PostgreSQL and a message to the queue `forensics.audio.detect`. The audio service then sets the job to `completed` or `failed`.

## `GET /api/v1/jobs/{job_id}`

Example of a finished job (the example scores follow from `raw_score` 1.2):
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "modality": "audio",
  "file_name": "sample.wav",
  "created_at": "2026-12-26T10:30:00Z",
  "started_at": "2026-12-26T10:30:01Z",
  "completed_at": "2026-12-26T10:30:02Z",
  "result": {
    "modality": "audio",
    "verdict": "LIKELY_AI",
    "ai_probability": 0.6900,
    "confidence_score": 0.6900,
    "model_name": "AASIST-L",
    "processing_time_ms": 170,
    "device_used": "cpu",
    "calibration": {
      "active_mode": "high_security",
      "active_threshold": 2.4,
      "calibrated_verdict": "spoof",
      "calibrated_probability": 0.310026,
      "confidence_tier": "low",
      "raw_score": 1.2
    },
    "anomaly_flags": [],
    "spectrogram_object_key": "spectrograms/550e8400-e29b-41d4-a716-446655440000/melspec.png"
  },
  "error_message": null
}
```

A failed job has `status` `failed`, `result` `null` and the reason in `error_message`. The direct route returns the same scores without the `calibration` level.

## Result Fields

| Field | Meaning |
|---|---|
| `raw_score` | Model output for "real voice". Higher means more likely real |
| `calibrated_verdict` | `bonafide` (real) or `spoof` (fake) at the chosen threshold |
| `calibrated_probability` | Score for a real voice, 0 to 1; 0.5 at the threshold. The scale was set by hand, so it is not a measured probability |
| `confidence_tier` | `high`, `medium` or `low` |
| `ai_probability` | 1 minus `calibrated_probability` |
| `verdict` | `ai_probability` in words: `AI_GENERATED` (0.8 or more), `LIKELY_AI` (0.6), `INCONCLUSIVE` (0.4), `LIKELY_HUMAN` (0.2), otherwise `HUMAN_GENERATED` |
| `anomaly_flags` | Simple signal rules that were never validated. Do not use them as evidence |

## Errors

| Code | Meaning |
|---|---|
| 400 | The file is empty |
| 401 | Not signed in (queued route and jobs) |
| 404 | Unknown job, or a job of another user |
| 409 | Spectrogram requested before the job is completed |
| 413 | File above 20 MB |
| 415 | Not an audio file |
| 422 | Unknown `threshold_mode`, or audio that cannot be read (direct route) |
| 429 | More than 20 uploads per minute |
| 500 | Storage or queue failed |
| 503 | Audio service or model not available (direct route) |

## Inside the Audio Service (port 8003)

`GET /internal/health`, `GET /internal/threshold` and `POST /internal/detect` serve the gateway routes above.
