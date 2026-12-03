import io
import torch
import torchaudio
from app.services.audio_preprocessor import AudioPreprocessor


def test_audio_preprocessor_loads():
    assert hasattr(AudioPreprocessor, "process_bytes")


def test_audio_preprocessor_shape():
    # Create a dummy 1-second 16kHz mono audio waveform
    sample_rate = 16000
    duration = 1.0
    waveform = torch.zeros(1, int(sample_rate * duration))

    # Save to a bytes buffer
    buf = io.BytesIO()
    torchaudio.save(buf, waveform, sample_rate, format="wav")
    audio_bytes = buf.getvalue()

    # Process it
    processed = AudioPreprocessor.process_bytes(audio_bytes)

    # Check shape: should be (1, 64600)
    assert processed.shape == (1, 64600)


def test_audio_preprocessor_stereo_resample():
    # Create a dummy 2-second 44.1kHz stereo audio waveform
    sample_rate = 44100
    duration = 2.0
    waveform = torch.zeros(2, int(sample_rate * duration))

    buf = io.BytesIO()
    torchaudio.save(buf, waveform, sample_rate, format="wav")
    audio_bytes = buf.getvalue()

    processed = AudioPreprocessor.process_bytes(audio_bytes)

    # Check shape: should be (1, 64600) despite being stereo and 44.1kHz
    assert processed.shape == (1, 64600)


def test_two_second_wav_end_to_end_calibration():
    """Real 2s WAV -> AudioPreprocessor -> AASISTDetector + ThresholdCalibrator."""
    from pathlib import Path
    from unittest.mock import MagicMock
    from app.services.audio_detector import AASISTDetector

    sample_rate = 16000
    t = torch.linspace(0, 2.0, sample_rate * 2)
    waveform = (0.3 * torch.sin(2.0 * torch.pi * 440.0 * t)).unsqueeze(0)

    buf = io.BytesIO()
    torchaudio.save(buf, waveform, sample_rate, format="wav")
    processed = AudioPreprocessor.process_bytes(buf.getvalue())
    assert processed.shape == (1, 64600)

    detector = AASISTDetector()
    # Use real AASIST-L pretrained weights if available locally; otherwise deterministic mock
    ckpt = None
    cfg = None
    for candidate_root in Path(__file__).resolve().parents:
        c_ckpt = (
            candidate_root / "checkpoints" / "pretrained" / "aasist-l" / "AASIST-L.pth"
        )
        c_cfg = candidate_root / "aasist_official" / "config" / "AASIST-L.conf"
        if c_ckpt.is_file() and c_cfg.is_file():
            ckpt, cfg = c_ckpt, c_cfg
            break

    if ckpt is not None and cfg is not None:
        import importlib
        import os
        import app.services.audio_detector as det_mod

        old_w = os.environ.get("AASIST_WEIGHTS_PATH")
        old_c = os.environ.get("AASIST_CONFIG_PATH")
        try:
            os.environ["AASIST_WEIGHTS_PATH"] = str(ckpt)
            os.environ["AASIST_CONFIG_PATH"] = str(cfg)
            importlib.reload(det_mod)
            detector = det_mod.AASISTDetector()
            detector.load()
            assert detector.is_ready()
        finally:
            if old_w is None:
                os.environ.pop("AASIST_WEIGHTS_PATH", None)
            else:
                os.environ["AASIST_WEIGHTS_PATH"] = old_w
            if old_c is None:
                os.environ.pop("AASIST_CONFIG_PATH", None)
            else:
                os.environ["AASIST_CONFIG_PATH"] = old_c
    else:
        mock_model = MagicMock()
        mock_model.return_value = (None, torch.tensor([[-2.0, 2.0]]))
        detector._model = mock_model
        detector._model_loaded = True
        detector._device = torch.device("cpu")

    res_balanced = detector.predict_sync(processed, threshold_mode="balanced")
    res_high_sec = detector.predict_sync(processed, threshold_mode="high_security")
    assert res_balanced["active_mode"] == "balanced"
    assert res_high_sec["active_mode"] == "high_security"
    assert abs(res_high_sec["active_threshold"] - 2.4) < 1e-6
    assert 0.0 <= res_high_sec["ai_probability"] <= 1.0
