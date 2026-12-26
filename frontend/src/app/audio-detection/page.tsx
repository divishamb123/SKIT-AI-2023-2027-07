'use client';

/**
 * Audio Detection Page — AASIST-L fake-voice detection
 *
 * All results, thresholds and the service status come from the audio service through the
 * API gateway.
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
  const [profiles, setProfiles] = useState<Record<string, AudioThresholdProfile>>({});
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
        // The status line reports an unreachable gateway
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

  const activeProfile = profiles[selectedMode] as AudioThresholdProfile | undefined;
  const isSpoof = result?.calibrated_verdict === 'spoof' || (result ? result.ai_probability >= 0.5 : false);

  return (
    <div className="max-w-6xl mx-auto py-10 px-4 sm:px-6 lg:px-8 space-y-8 min-h-screen">
      <p className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
        <span className="font-semibold">Often wrong on everyday recordings.</span> In our tests on
        two other datasets, 87% and 97% of real voices were marked as fake with the balanced
        setting. Do not treat a &quot;fake&quot; result as proof.
      </p>

      {/* Header & Live Readiness Banner */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-gray-200 pb-6">
        <div>
          <h1 className="text-3xl font-extrabold text-gray-900 tracking-tight">
            Audio Deepfake &amp; Voice Clone Detection
          </h1>
          <p className="mt-1 text-sm text-gray-600">
            AASIST-L, a published model, with thresholds tuned on ASVspoof 2019 LA (equal error rate 0.992% on that dataset).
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
            `Ready · ${service.info.device || 'cpu'} · τ=${service.info.decision_threshold ?? activeProfile?.threshold ?? '–'}`}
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
              1. Choose a threshold
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              {(['balanced', 'high_security', 'forensic'] as AudioThresholdMode[]).map((mode) => {
                const prof = profiles[mode] as AudioThresholdProfile | undefined;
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
                        {prof && `τ=${prof.threshold}`}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-gray-600 leading-snug">{prof?.target_metric}</p>
                  </button>
                );
              })}
            </div>
            <p className="mt-2 text-xs text-gray-500">{activeProfile?.description}</p>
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
                  : 'WAV, FLAC, MP3, OGG, M4A, AAC, WebM · max 20 MB · only the first 4 seconds are scored'}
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
                <p className="text-[11px] font-semibold text-gray-500 mb-1.5">Preview</p>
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
            {isAnalyzing ? 'Running AASIST-L Inference…' : 'Analyze audio'}
          </button>
        </div>

        {/* Right: result */}
        <div className="lg:col-span-6 bg-white p-6 rounded-2xl border border-gray-200 shadow-xs flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-bold uppercase tracking-wider text-gray-500 mb-4">
              Result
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
                        {isSpoof ? 'Marked as a fake voice' : 'Not marked as fake'}
                      </p>
                    </div>
                    <span className="px-3 py-1 rounded-full text-xs font-bold bg-white/80 border border-current uppercase">
                      {result.confidence_tier} confidence
                    </span>
                  </div>

                  <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
                    <div className="bg-white/75 rounded-lg p-3">
                      <span className="text-gray-600 block">Model score for a fake voice</span>
                      <span className="text-lg font-bold">{(result.ai_probability * 100).toFixed(2)}%</span>
                    </div>
                    <div className="bg-white/75 rounded-lg p-3">
                      <span className="text-gray-600 block">Score for a real voice</span>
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
                    <span className="text-gray-500">Raw score and threshold</span>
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
                </div>
              </div>
            ) : (
              <div className="py-16 text-center text-sm text-gray-400 border border-dashed border-gray-200 rounded-xl">
                Upload an audio clip and click &ldquo;Analyze audio&rdquo; to see live AASIST-L scores.
              </div>
            )}
          </div>

          <p className="mt-6 text-[11px] text-gray-500">
            Background noise makes real voices look fake. In our test with added noise, 83% of real voices were marked as fake, and 68% with the forensic threshold.
          </p>
        </div>
      </div>
    </div>
  );
}
