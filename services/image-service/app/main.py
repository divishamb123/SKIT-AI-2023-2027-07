import sys
from pathlib import Path

# The folder that holds src/ is /app in the container and the repository root locally.
for parent in Path(__file__).resolve().parents:
    if (parent / "src" / "image_detector").is_dir():
        sys.path.insert(0, str(parent))
        break

from src.image_detector.api import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8004)
