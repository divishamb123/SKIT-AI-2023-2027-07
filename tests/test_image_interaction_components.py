"""
test_image_interaction_components.py — Checks on the /image-detection page components

Member: Divisha Manak Bohra (23ESKCA038)
Sprint 2, Task 4: Designing image upload and result interaction components (Weeks 5 and 6)
"""

from pathlib import Path

FRONTEND_SRC = Path(__file__).resolve().parent.parent / "frontend" / "src"
COMPONENTS = FRONTEND_SRC / "components" / "image-detection"
TYPES_PATH = FRONTEND_SRC / "types" / "image-detection.ts"
API_LIB_PATH = FRONTEND_SRC / "lib" / "api.ts"
PAGE_PATH = FRONTEND_SRC / "app" / "image-detection" / "page.tsx"
NAVBAR_PATH = FRONTEND_SRC / "components" / "layout" / "Navbar.tsx"
DROPZONE_PATH = COMPONENTS / "ImageUploadDropzone.tsx"
GAUGE_PATH = COMPONENTS / "VerdictGauge.tsx"
METADATA_PATH = COMPONENTS / "ImageMetadataCard.tsx"
GALLERY_PATH = COMPONENTS / "BatchResultsGallery.tsx"
CONTROLLER_PATH = COMPONENTS / "DecisionBoundaryController.tsx"
VIEWER_PATH = COMPONENTS / "ForensicEvidenceViewer.tsx"
MODAL_PATH = COMPONENTS / "ForensicReportModal.tsx"


def test_typescript_schemas_exist_and_complete():
    """Verifies that all required TypeScript schemas for image detection exist."""
    content = TYPES_PATH.read_text(encoding="utf-8")

    expected_types = [
        "ImageMetadata",
        "ImageProbabilities",
        "ImageDetectionResponse",
        "BatchImageItem",
        "BatchImageErrorItem",
        "BatchImageDetectionResponse",
        "SelectedImageFile",
        "ThresholdSimulationResult",
    ]
    for type_name in expected_types:
        assert f"interface {type_name}" in content, f"Missing interface {type_name}"


def test_api_client_functions():
    """Verifies that api.ts exports detectImage, detectImageBase64, and detectImageBatch."""
    content = API_LIB_PATH.read_text(encoding="utf-8")

    assert "export async function detectImage(" in content
    assert "export async function detectImageBase64(" in content
    assert "export async function detectImageBatch(" in content
    assert "multipart/form-data" in content
    assert "/api/detect/image/batch" in content


def test_dropzone_component_validation_guardrails():
    """Verifies that ImageUploadDropzone.tsx enforces format, size, and batch ceilings."""
    content = DROPZONE_PATH.read_text(encoding="utf-8")

    assert "ALLOWED_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp']" in content
    assert "15 * 1024 * 1024" in content  # 15 MB limit
    assert "DEFAULT_MAX_FILES = 32" in content  # 32 batch limit
    assert "onFilesSelected" in content


def test_verdict_gauge_visual_elements():
    """Verifies that VerdictGauge.tsx renders SVG gauge, colors, and percentage math."""
    content = GAUGE_PATH.read_text(encoding="utf-8")

    assert "strokeDasharray" in content
    assert "strokeDashoffset" in content
    assert "#f43f5e" in content  # Rose for AI
    assert "#10b981" in content  # Emerald for Real
    assert "NO SIGNS OF AI GENERATION FOUND" in content
    assert "LIKELY AI-GENERATED" in content


def test_metadata_card_attributes():
    """Verifies that ImageMetadataCard.tsx includes resolution, latency, and audit JSON."""
    content = METADATA_PATH.read_text(encoding="utf-8")

    assert "Resolution" in content
    assert "Color Channels" in content
    assert "Inference Latency" in content
    assert "JSON.stringify" in content
    assert "navigator.clipboard.writeText" in content


def test_batch_gallery_kpi_and_filtering():
    """Verifies that BatchResultsGallery.tsx renders summary KPIs and filter buttons."""
    content = GALLERY_PATH.read_text(encoding="utf-8")

    assert "throughput_fps" in content
    for feature in (
        "handleExportJson",
        "handleExportCsv",
        "searchQuery",
        "batchThreshold",
        "sortBy",
    ):
        assert feature in content
    assert "Flagged as AI" in content
    assert "Not flagged" in content
    assert "Images that could not be scored" in content


def test_page_component_wiring():
    """Verifies that /image-detection/page.tsx coordinates components and modes."""
    content = PAGE_PATH.read_text(encoding="utf-8")

    assert "Divisha Manak Bohra" in content
    assert "Single Image Analysis" in content
    assert "Batch Processing (B ≤ 32)" in content
    for component in (
        "VerdictGauge",
        "BatchResultsGallery",
        "DecisionBoundaryController",
        "ForensicEvidenceViewer",
        "ForensicReportModal",
    ):
        assert f"<{component}" in content
    assert "detectImage" in content
    assert "detectImageBatch" in content


def test_navigation_bar_links():
    """Verifies that Navbar includes /image-detection in the primary menu."""
    content = NAVBAR_PATH.read_text(encoding="utf-8")

    assert "{ name: 'Image Detection', href: '/image-detection' }" in content


def test_decision_boundary_controller_structure():
    """Verifies that DecisionBoundaryController.tsx has a slider and uses the service's profiles."""
    content = CONTROLLER_PATH.read_text(encoding="utf-8")

    assert "export function DecisionBoundaryController" in content
    assert "export function computeThresholdSimulation" in content
    assert 'type="range"' in content
    assert 'min="0.01"' in content and 'max="0.99"' in content
    # The buttons must come from the service's tuned profiles, not from fixed numbers.
    assert "profiles" in content
    assert "High Sensitivity" not in content


def test_decision_boundary_math_logic():
    """Validates the mathematical boundary margin and calibration rules in DecisionBoundaryController."""
    content = CONTROLLER_PATH.read_text(encoding="utf-8")

    assert "adjustedVerdict" in content
    assert "Math.abs(pAI - threshold)" in content
    assert "HIGH_AI" in content
    assert "SUSPICIOUS_AI" in content
    assert "HIGH_REAL" in content
    assert "PLAUSIBLE_REAL" in content
    assert "AMBIGUOUS" in content


def test_forensic_evidence_viewer_channels():
    """Verifies that ForensicEvidenceViewer.tsx provides multi-channel decomposition."""
    content = VIEWER_PATH.read_text(encoding="utf-8")

    assert "export function ForensicEvidenceViewer" in content
    assert "rgb" in content
    assert "red" in content
    assert "green" in content
    assert "blue" in content
    assert "luminance" in content
    assert "highpass" in content
    assert "0.299 * r + 0.587 * g + 0.114 * b" in content  # Luminance formula
    assert "zoomLevel" in content


def test_report_hashes_the_file():
    """The report shows the uploaded file's real SHA-256 and does not claim custody."""
    content = MODAL_PATH.read_text(encoding="utf-8")
    hash_source = (FRONTEND_SRC / "lib" / "hash.ts").read_text(encoding="utf-8")

    assert "crypto.subtle.digest('SHA-256'" in hash_source
    assert "sha256Hex(file)" in content
    assert "AI Image Analysis Report" in content
    assert "CHAIN_OF_CUSTODY" not in content
    assert "window.print()" in content
    assert "SKIT/AI/2023-2027/07" in content
    assert "Divisha Manak Bohra" in content
