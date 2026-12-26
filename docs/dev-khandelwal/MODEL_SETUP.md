# AASIST-L Model Setup Guide

**Author:** Dev Khandelwal (23ESKCA035)
**Service:** `services/audio-service`

---

## What the model needs

The audio service uses the **AASIST-L** pretrained model (from the official NAVER AASIST repository). The weights file is not committed to Git (0.4 MB, ignored with all model files).

You need to place the weights at:
```
./models/aasist_l_v1.0/AASIST-L.pth
./models/aasist_l_v1.0/AASIST-L.conf
```

The Docker Compose file mounts `./models` as a read-only volume:
```yaml
volumes:
  - ./models:/models:ro
```

---

## Downloading the weights

Both files are in the official AASIST repository. From the repository root:
```bash
mkdir -p models/aasist_l_v1.0
curl -L -o models/aasist_l_v1.0/AASIST-L.pth https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST-L.pth
curl -L -o models/aasist_l_v1.0/AASIST-L.conf https://raw.githubusercontent.com/clovaai/aasist/main/config/AASIST-L.conf
```

The file used for the results in this repository has 426,428 bytes and this SHA-256:
```
814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a  AASIST-L.pth
```

---

## Degraded mode (no weights)

If the weights are absent, the service **starts anyway** in degraded mode:
- `/internal/health` returns HTTP 503 with:
  ```json
  {"status": "degraded", "model_loaded": false, "error": "Weight file not found: ..."}
  ```
- Jobs submitted to the queue are marked `FAILED` with an `error_message` that starts with "Model unavailable"

This prevents the container from crash-looping during development without the large weights file.

---

## Running with Docker Compose

```bash
# After downloading the weights as shown above
cp .env.example .env
# edit .env to set passwords
docker-compose up --build audio-service
```

---

## Running without Docker (dev/CI mode)

The service uses environment variables to find the weights:
```bash
export AASIST_WEIGHTS_PATH=/absolute/path/to/AASIST-L.pth
export AASIST_CONFIG_PATH=/absolute/path/to/AASIST-L.conf
```

If these env vars are not set or the files don't exist, the service starts in degraded mode.
