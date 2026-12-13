'use client';

/**
 * Audio Detection Page — AASIST-L deepfake & voice-clone verification
 *
 * Every prediction, threshold profile, and readiness state comes directly from the
 * backend audio service via the API Gateway. No scores are invented on the client.
 */

import React, { useEffect, useMemo, useState } from 'react';
import { FormAlert } from '@/components/ui/FormAlert';
import {
  describeAudioError,
  detectAudioDirect,
  getAudioServiceInfo,
  getAudioThresholdProfiles,
} from '@/lib/api';
import {
  AudioDetectionResponse,
  AudioServiceInfo,
  AudioThresholdMode,
  AudioThresholdProfile,
} from '@/types/audio-detection';

const MAX_AUDIO_SIZE_BYTES = 20 * 1024 * 1024;
const ALLOWED_EXTENSIONS = new Set(['wav', 'flac', 'ogg', 'mp3', 'm4a', 'aac', 'webm']);

const FALLBACK_PROFILES: Record<AudioThresholdMode, AudioThresholdProfile> = {
  balanced: {
    mode: 'balanced',
    threshold: 1.7633,
    description: 'EER operating point — balanced FAR and FRR for general verification.',
    target_metric: 'EER = 0.992% (FAR = 0.991%, FRR = 0.993%, Acc = 99.01%)',
  },
  high_security: {
    mode: 'high_security',
    threshold: 2.4,
    description: 'Low FAR — stricter threshold so spoofs and VC clones do not slip through.',
    target_metric: 'Measured FAR = 0.625%, FRR = 1.740%, Spoof F1 = 0.9959',
  },
  forensic: {
    mode: 'forensic',
    threshold: 0.8,
    description: 'Low FRR (< 0.5%) — preserves authentic speech on noisy recordings.',
    target_metric: 'Measured FRR = 0.462% (< 0.5%), FAR = 2.450%, Acc = 97.76%',
  },
};

type ServiceState =
  | { status: 'checking' }
  | { status: 'ready'; info: AudioServiceInfo }
  | { status: 'degraded'; reason: string }
  | { status: 'down'; reason: string };

function formatFileSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export default function AudioDetectionPage() {
  const [service, setService] = useState<ServiceState>({ status: 'checking' });
  const [profiles, setProfiles] = useState<Record<string, AudioThresholdProfile>>(FALLBACK_PROFILES);
  const [selectedMode, setSelectedMode] = useState<AudioThresholdMode>('balanced');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AudioDetectionResponse | null>(null);

  const audioPreviewUrl = useMemo(
    () => (selectedFile ? URL.createObjectURL(selectedFile) : null),
    [selectedFile]
  );

  useEffect(() => {
    let active = true;

    getAudioThresholdProfiles()
      .then((data) => {
        if (!active) return;
        if (data.profiles) {
          setProfiles(data.profiles);
        }
        if (data.default_mode) {
          setSelectedMode(data.default_mode);
        }
      })
      .catch(() => {
        // Keep documented calibrated defaults when the gateway is stopped offline
      });

    getAudioServiceInfo()
      .then((info) => {
        if (!active) return;
        if (info.model_loaded) {
          setService({ status: 'ready', info });
        } else {
          setService({
            status: 'degraded',
            reason: info.error || 'AASIST-L pretrained weights are not mounted.',
          });
        }
      })
      .catch((err: unknown) => {
        if (!active) return;
        setService({ status: 'down', reason: describeAudioError(err) });
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (audioPreviewUrl) {
        URL.revokeObjectURL(audioPreviewUrl);
      }
    };
  }, [audioPreviewUrl]);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    setError(null);
    setResult(null);
    const file = event.target.files?.[0];
    if (!file) return;

    if (file.size > MAX_AUDIO_SIZE_BYTES) {
      setError('Audio file exceeds the 20 MB maximum limit.');
      return;
    }
    const ext = file.name.includes('.') ? file.name.split('.').pop()?.toLowerCase() || '' : '';
    if (!ALLOWED_EXTENSIONS.has(ext) && !file.type.startsWith('audio/')) {
      setError('Unsupported format. Upload a WAV, FLAC, MP3, OGG, M4A, AAC, or WebM clip.');
      return;
    }
    setSelectedFile(file);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      const response = await detectAudioDirect(selectedFile, selectedMode);
      setResult(response);
    } catch (err: unknown) {
      setResult(null);
      setError(describeAudioError(err));
    } finally {
      setIsAnalyzing(false);
    }
  };

  const activeProfile = profiles[selectedMode] || FALLBACK_PROFILES[selectedMode];
  const isSpoof = result?.calibrated_verdict === 'spoof' || (result ? result.ai_probability >= 0.5 : false);

  return (
    <div className="max-w-6xl mx-auto py-10 px-4 sm:px-6 lg:px-8 space-y-8 min-h-screen">
      {/* Header & Live Readiness Banner */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-gray-200 pb-6">
        <div>
          <h1 className="text-3xl font-extrabold text-gray-900 tracking-tight">
            Audio Deepfake &amp; Voice Clone Detection
          </h1>
          <p className="mt-1 text-sm text-gray-600">
            Powered by AASIST-L graph spectro-temporal attention with calibrated ASVspoof 2019 LA thresholds (EER 0.992%).
          </p>
        </div>

        <div
          className={`px-4 py-2.5 rounded-xl border text-xs font-medium ${
            service.status === 'ready'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : service.status === 'checking'
                ? 'bg-gray-50 border-gray-200 text-gray-600'
                : 'bg-amber-50 border-amber-200 text-amber-900'
          }`}
          role="status"
        >
          {service.status === 'checking' && 'Checking audio-service status…'}
          {service.status === 'ready' &&
            `Ready · ${service.info.device || 'cpu'} · τ=${service.info.decision_threshold ?? activeProfile.threshold}`}
          {service.status === 'degraded' && `Degraded mode (503): ${service.reason}`}
          {service.status === 'down' && 'Audio backend unreachable — start gateway & audio-service'}
        </div>
      </div>

      {error && (
        <FormAlert
          type="error"
          title="Audio Analysis Failed"
          message={error}
          onDismiss={() => setError(null)}
        />
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left: Upload & Calibration Controls */}
        <div className="lg:col-span-6 space-y-6 bg-white p-6 rounded-2xl border border-gray-200 shadow-xs">
          <div>
            <h2 className="text-sm font-bold uppercase tracking-wider text-gray-500 mb-3">
              1. Calibration Operating Profile
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              {(['balanced', 'high_security', 'forensic'] as AudioThresholdMode[]).map((mode) => {
                const prof = profiles[mode] || FALLBACK_PROFILES[mode];
                const isSelected = selectedMode === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setSelectedMode(mode)}
                    className={`p-3 rounded-xl border text-left transition-all cursor-pointer ${
                      isSelected
                        ? 'border-blue-600 bg-blue-50/70 ring-1 ring-blue-600'
                        : 'border-gray-200 hover:border-gray-300 bg-gray-50/40'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-gray-900 uppercase">
                        {mode.replace('_', ' ')}
                      </span>
                      <span className="text-[11px] font-mono text-blue-700 font-semibold">
                        τ={prof.threshold}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-gray-600 leading-snug">{prof.target_metric}</p>
                  </button>
                );
              })}
            </div>
            <p className="mt-2 text-xs text-gray-500">{activeProfile.description}</p>
          </div>

          <div>
            <h2 className="text-sm font-bold uppercase tracking-wider text-gray-500 mb-3">
              2. Upload Audio Recording
            </h2>
            <label
              htmlFor="audio-file-input"
              className="flex flex-col items-center justify-center border-2 border-dashed border-gray-300 rounded-xl p-6 text-center hover:border-blue-400 hover:bg-blue-50/20 transition-colors cursor-pointer"
            >
              <span className="text-2xl mb-2" aria-hidden="true">
                🎙️
              </span>
              <span className="text-sm font-semibold text-gray-800">
                {selectedFile ? selectedFile.name : 'Choose an audio file to inspect'}
              </span>
              <span className="text-xs text-gray-500 mt-1">
                {selectedFile
                  ? `${formatFileSize(selectedFile.size)} · ready for AASIST-L analysis`
                  : 'WAV, FLAC, MP3, OGG, M4A, AAC, WebM · max 20 MB'}
              </span>
              <input
                id="audio-file-input"
                type="file"
                accept=".wav,.flac,.ogg,.mp3,.m4a,.aac,.webm,audio/*"
                onChange={handleFileChange}
                className="sr-only"
              />
            </label>

            {audioPreviewUrl && (
              <div className="mt-4 p-3 rounded-xl bg-gray-50 border border-gray-200">
                <p className="text-[11px] font-semibold text-gray-500 mb-1.5">Local Waveform Playback</p>
                <audio controls src={audioPreviewUrl} className="w-full h-9" />
              </div>
            )}
          </div>

          <button
            type="button"
            disabled={!selectedFile || isAnalyzing}
            onClick={handleAnalyze}
            className="w-full py-3 px-4 rounded-xl bg-blue-600 text-white font-semibold text-sm hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {isAnalyzing ? 'Running AASIST-L Inference…' : 'Analyze Audio Authenticity'}
          </button>
        </div>

        {/* Right: Real Detection Results */}
        <div className="lg:col-span-6 bg-white p-6 rounded-2xl border border-gray-200 shadow-xs flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-bold uppercase tracking-wider text-gray-500 mb-4">
              Forensic Verdict &amp; Calibration Readout
            </h2>

            {result ? (
              <div className="space-y-5">
                <div
                  className={`p-5 rounded-xl border ${
                    isSpoof
                      ? 'bg-rose-50 border-rose-200 text-rose-950'
                      : 'bg-emerald-50 border-emerald-200 text-emerald-950'
                  }`}
                >
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <p className="text-xs font-bold uppercase tracking-wider opacity-80">
                        {result.verdict} ({result.calibrated_verdict})
                      </p>
                      <p className="text-2xl font-extrabold mt-0.5">
                        {isSpoof ? 'Synthetic / Spoofed Voice Detected' : 'Natural Human Speech Verified'}
                      </p>
                    </div>
                    <span className="px-3 py-1 rounded-full text-xs font-bold bg-white/80 border border-current uppercase">
                      {result.confidence_tier} confidence
                    </span>
                  </div>

                  <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
                    <div className="bg-white/75 rounded-lg p-3">
                      <span className="text-gray-600 block">AI / Spoof Probability</span>
                      <span className="text-lg font-bold">{(result.ai_probability * 100).toFixed(2)}%</span>
                    </div>
                    <div className="bg-white/75 rounded-lg p-3">
                      <span className="text-gray-600 block">Calibrated Human Prob.</span>
                      <span className="text-lg font-bold">
                        {(result.calibrated_probability * 100).toFixed(2)}%
                      </span>
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-gray-200 divide-y divide-gray-100 text-xs">
                  <div className="flex justify-between px-4 py-2.5">
                    <span className="text-gray-500">Model / Device</span>
                    <span className="font-semibold text-gray-900">
                      {result.model_name} ({result.device_used}) · {result.processing_time_ms} ms
                    </span>
                  </div>
                  <div className="flex justify-between px-4 py-2.5">
                    <span className="text-gray-500">Raw Bonafide Logit vs Threshold</span>
                    <span className="font-mono font-semibold text-gray-900">
                      {result.raw_score.toFixed(4)} vs τ={result.active_threshold} ({result.active_mode})
                    </span>
                  </div>
                  <div className="flex justify-between px-4 py-2.5">
                    <span className="text-gray-500">Analyzed File</span>
                    <span className="font-medium text-gray-900">
                      {result.filename} ({formatFileSize(result.file_size_bytes)})
                    </span>
                  </div>
                  <div className="px-4 py-2.5">
                    <span className="text-gray-500 block mb-1">Acoustic Anomaly Flags</span>
                    {result.anomaly_flags.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {result.anomaly_flags.map((flag) => (
                          <span
                            key={flag}
                            className="px-2 py-0.5 rounded bg-amber-100 text-amber-900 font-mono text-[11px]"
                          >
                            {flag}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-gray-700">None flagged</span>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div className="py-16 text-center text-sm text-gray-400 border border-dashed border-gray-200 rounded-xl">
                Upload an audio clip and click &ldquo;Analyze Audio Authenticity&rdquo; to see live AASIST-L scores.
              </div>
            )}
          </div>

          <p className="mt-6 text-[11px] text-gray-500">
            Note: In noisy environments (`SNR ≈ 15 dB`), the balanced boundary may reject authentic speech; switch to{' '}
            <code className="font-mono">forensic</code> mode (τ=0.8) or re-check clean audio.
          </p>
        </div>
      </div>
    </div>
  );
}
