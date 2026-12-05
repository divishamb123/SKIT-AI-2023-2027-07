'use client';

import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { ImageUploadDropzone } from '@/components/image-detection/ImageUploadDropzone';
import { VerdictGauge } from '@/components/image-detection/VerdictGauge';
import { ImageMetadataCard } from '@/components/image-detection/ImageMetadataCard';
import { BatchResultsGallery } from '@/components/image-detection/BatchResultsGallery';
import { DecisionBoundaryController } from '@/components/image-detection/DecisionBoundaryController';
import { EnsembleCalibrationCard } from '@/components/image-detection/EnsembleCalibrationCard';
import { ForensicEvidenceViewer } from '@/components/image-detection/ForensicEvidenceViewer';
import { ForensicReportModal } from '@/components/image-detection/ForensicReportModal';
import { FormAlert } from '@/components/ui/FormAlert';
import {
  SelectedImageFile,
  ImageDetectionResponse,
  BatchImageDetectionResponse,
  ThresholdProfileInfo,
} from '@/types/image-detection';
import {
  detectImage,
  detectImageBatch,
  getThresholdProfiles,
  DetectImageOptions,
} from '@/lib/api';

const DEFAULT_FALLBACK_PROFILES: Record<string, ThresholdProfileInfo> = {
  balanced: {
    profile_name: 'balanced',
    name: 'Balanced (Equal Error Rate)',
    optimal_threshold: 0.47,
    target_objective: 'Min |FPR - FNR| (1.4% parity)',
    description: 'General-purpose scanning with optimal balance between false alarms and missed fakes',
    expected_fpr: 0.025,
    expected_fnr: 0.039,
  },
  high_precision: {
    profile_name: 'high_precision',
    name: 'High Precision (Conservative)',
    optimal_threshold: 0.85,
    target_objective: 'FPR <= 1.0%, Maximize Precision',
    description: 'Conservative profile preventing false accusations of authentic photos',
    expected_fpr: 0.01,
    expected_fnr: 0.071,
  },
  high_recall: {
    profile_name: 'high_recall',
    name: 'High Recall (Forensic Sweep)',
    optimal_threshold: 0.15,
    target_objective: 'Recall >= 97.8%, Catch All Fakes',
    description: 'Forensic sweep maximizing detection of synthetic images',
    expected_fpr: 0.047,
    expected_fnr: 0.022,
  },
  max_f1: {
    profile_name: 'max_f1',
    name: 'Maximum F1-Score',
    optimal_threshold: 0.47,
    target_objective: 'Max Harmonic Mean (F1 = 0.9678)',
    description: 'Optimal harmonic balance between precision and recall',
    expected_fpr: 0.025,
    expected_fnr: 0.039,
  },
  youden_j: {
    profile_name: 'youden_j',
    name: "Youden's J Informedness",
    optimal_threshold: 0.47,
    target_objective: 'Max Sensitivity + Specificity - 1 (J = 0.9360)',
    description: 'Optimal informedness maximizing true detection while penalizing errors',
    expected_fpr: 0.025,
    expected_fnr: 0.039,
  },
};

/**
 * Generates an in-memory test image File (PNG data URL converted to File).
 */
function createSampleImageFile(isSynthetic: boolean): File {
  const canvas = document.createElement('canvas');
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    if (isSynthetic) {
      // Synthetic gradient & grid patterns representing diffusion artifacts
      const grad = ctx.createLinearGradient(0, 0, 224, 224);
      grad.addColorStop(0, '#7c3aed');
      grad.addColorStop(0.5, '#ec4899');
      grad.addColorStop(1, '#f59e0b');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 224, 224);

      ctx.fillStyle = 'rgba(255, 255, 255, 0.25)';
      ctx.beginPath();
      ctx.arc(112, 112, 60, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('SYNTHETIC AI', 112, 118);
    } else {
      // Natural sensor-like earthy photo gradient
      const grad = ctx.createLinearGradient(0, 0, 0, 224);
      grad.addColorStop(0, '#38bdf8');
      grad.addColorStop(0.6, '#0284c7');
      grad.addColorStop(0.61, '#15803d');
      grad.addColorStop(1, '#166534');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 224, 224);

      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('NATURAL DSLR', 112, 118);
    }
  }

  const dataUrl = canvas.toDataURL('image/png');
  const arr = dataUrl.split(',');
  const bstr = atob(arr[1]);
  let n = bstr.length;
  const u8arr = new Uint8Array(n);
  while (n--) {
    u8arr[n] = bstr.charCodeAt(n);
  }

  const filename = isSynthetic
    ? 'sample_diffusion_synthetic.png'
    : 'sample_dslr_camera_real.png';
  return new File([u8arr], filename, { type: 'image/png' });
}

export default function ImageDetectionPage() {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [selectedFiles, setSelectedFiles] = useState<SelectedImageFile[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fallbackWarning, setFallbackWarning] = useState<string | null>(null);

  // Threshold calibration & operational profile state (Sprint 3 Week 5)
  const [profiles, setProfiles] = useState<Record<string, ThresholdProfileInfo>>(
    DEFAULT_FALLBACK_PROFILES
  );
  const [activeProfile, setActiveProfile] = useState<string>('balanced');
  const [threshold, setThreshold] = useState<number>(0.47);
  const [optimalTemp, setOptimalTemp] = useState<number>(0.55);

  useEffect(() => {
    let active = true;
    getThresholdProfiles()
      .then((res) => {
        if (!active || !res?.profiles) return;
        setProfiles(res.profiles);
        if (typeof res.optimal_temperature === 'number') {
          setOptimalTemp(res.optimal_temperature);
        }
        const defProf = res.default_profile || 'balanced';
        if (res.profiles[defProf]) {
          setActiveProfile(defProf);
          setThreshold(res.profiles[defProf].optimal_threshold);
        }
      })
      .catch(() => {
        // Keep built-in calibrated defaults when backend profiles endpoint is offline
      });
    return () => {
      active = false;
    };
  }, []);

  const handleThresholdUpdate = (newThreshold: number, newProfile?: string) => {
    setThreshold(newThreshold);
    if (newProfile) {
      setActiveProfile(newProfile);
    } else {
      setActiveProfile('custom');
    }
  };

  const handleProfileSelect = (profKey: string) => {
    setActiveProfile(profKey);
    const info = profiles[profKey];
    if (info) {
      setThreshold(info.optimal_threshold);
    }
  };

  // Forensic Audit Certificate Modal state
  const [isReportModalOpen, setIsReportModalOpen] = useState(false);

  // Results
  const [singleResult, setSingleResult] = useState<ImageDetectionResponse | null>(null);
  const [batchResult, setBatchResult] = useState<BatchImageDetectionResponse | null>(null);

  // Handle file additions
  const handleFilesSelected = (newFiles: SelectedImageFile[]) => {
    setError(null);
    if (mode === 'single') {
      setSelectedFiles(newFiles.slice(-1));
      setSingleResult(null);
    } else {
      setSelectedFiles((prev) => [...prev, ...newFiles].slice(0, 32));
      setBatchResult(null);
    }
  };

  const handleFileRemoved = (id: string) => {
    setSelectedFiles((prev) => prev.filter((f) => f.id !== id));
  };

  const handleClearAll = () => {
    setSelectedFiles([]);
    setSingleResult(null);
    setBatchResult(null);
    setError(null);
  };

  // Quick Sample Loader
  const handleSampleLoad = (type: 'real' | 'ai') => {
    const isSynthetic = type === 'ai';
    const sampleFile = createSampleImageFile(isSynthetic);
    const previewUrl = URL.createObjectURL(sampleFile);

    const sampleItem: SelectedImageFile = {
      file: sampleFile,
      previewUrl,
      id: `sample-${Date.now()}-${Math.random()}`,
      dimensions: { width: 224, height: 224 },
    };

    if (mode === 'single') {
      setSelectedFiles([sampleItem]);
      setSingleResult(null);
    } else {
      setSelectedFiles((prev) => [...prev, sampleItem].slice(0, 32));
    }
  };

  // Perform Analysis
  const handleAnalyze = async () => {
    if (selectedFiles.length === 0) {
      setError('Please select or upload at least one image file to inspect.');
      return;
    }

    setIsLoading(true);
    setError(null);
    setFallbackWarning(null);

    const inferOptions: DetectImageOptions =
      activeProfile && activeProfile !== 'custom'
        ? { profile: activeProfile }
        : { threshold };

    try {
      if (mode === 'single') {
        const file = selectedFiles[0].file;
        try {
          const resp = await detectImage(file, inferOptions);
          setSingleResult(resp);
          if (resp.calibration?.operating_threshold !== undefined) {
            setThreshold(resp.calibration.operating_threshold);
            setActiveProfile(resp.calibration.profile || activeProfile);
          }
        } catch (apiErr: unknown) {
          // If backend image microservice is not reachable locally, handle graceful fallback simulation
          if (axios.isAxiosError(apiErr) && !apiErr.response) {
            setFallbackWarning(
              'Notice: Backend microservice port 8004 is offline. Displaying local simulated inference preview.'
            );
            const isSynthetic = file.name.includes('synthetic') || file.name.includes('ai');
            const pAi = isSynthetic ? 0.9942 : 0.0113;
            const pReal = 1 - pAi;
            const simVerdict = pAi >= threshold ? 'AI_GENERATED' : 'REAL';
            const margin = Math.abs(pAi - threshold);
            const simResult: ImageDetectionResponse = {
              filename: file.name,
              verdict: simVerdict,
              is_ai: simVerdict === 'AI_GENERATED',
              confidence: simVerdict === 'AI_GENERATED' ? pAi : pReal,
              probabilities: {
                real: pReal,
                ai_generated: pAi,
              },
              image_metadata: {
                width: selectedFiles[0].dimensions?.width || 224,
                height: selectedFiles[0].dimensions?.height || 224,
                channels: 3,
                format: 'PNG',
              },
              latency_ms: 18.4,
              model_version: 'ensemble-resnet18-mobilenetv3-v1.0',
              device: 'mps (simulated)',
              request_id: `sim-${Date.now()}`,
              calibration: {
                temperature: optimalTemp,
                calibrated: true,
                profile: activeProfile,
                operating_threshold: threshold,
                margin_distance: margin,
                confidence_tier: margin >= 0.25 ? 'HIGH' : margin >= 0.1 ? 'MEDIUM' : 'LOW',
              },
            };
            setSingleResult(simResult);
          } else {
            throw apiErr;
          }
        }
      } else {
        // Batch Mode
        const files = selectedFiles.map((f) => f.file);
        try {
          const resp = await detectImageBatch(files, inferOptions);
          setBatchResult(resp);
        } catch (apiErr: unknown) {
          if (axios.isAxiosError(apiErr) && !apiErr.response) {
            setFallbackWarning(
              'Notice: Backend microservice port 8004 is offline. Displaying local simulated batch inference preview.'
            );
            const simResults = files.map((file, idx) => {
              const isSynthetic =
                file.name.includes('synthetic') || file.name.includes('ai') || idx % 2 === 1;
              return {
                index: idx,
                filename: file.name,
                verdict: isSynthetic ? ('AI_GENERATED' as const) : ('REAL' as const),
                is_ai: isSynthetic,
                confidence: isSynthetic ? 0.9912 : 0.9845,
                probabilities: {
                  real: isSynthetic ? 0.0088 : 0.9845,
                  ai_generated: isSynthetic ? 0.9912 : 0.0155,
                },
                image_metadata: {
                  width: 224,
                  height: 224,
                  channels: 3,
                  format: 'PNG',
                },
                latency_ms: 4.8,
              };
            });

            const simBatch: BatchImageDetectionResponse = {
              batch_size: files.length,
              successful_count: files.length,
              failed_count: 0,
              results: simResults,
              errors: [],
              total_latency_ms: files.length * 4.8,
              avg_latency_ms: 4.8,
              throughput_fps: 208.3,
              device: 'mps (simulated)',
              request_id: `batch-sim-${Date.now()}`,
            };
            setBatchResult(simBatch);
          } else {
            throw apiErr;
          }
        }
      }
    } catch (err: unknown) {
      if (axios.isAxiosError(err)) {
        const status = err.response?.status;
        const data = err.response?.data;
        const msg = data?.message || data?.detail || err.message;

        if (status === 413) {
          setError('File payload is too large. Maximum supported image size is 15 MB.');
        } else if (status === 415) {
          setError(
            'Unsupported image format or invalid magic bytes. Allowed formats: PNG, JPEG, WEBP.'
          );
        } else if (status === 422) {
          setError(`Image processing validation error: ${msg}`);
        } else if (status === 400) {
          setError(`Invalid request: ${msg}`);
        } else {
          setError(`Server error (${status || 'unknown'}): ${msg}`);
        }
      } else {
        setError('An unexpected error occurred during image forensic evaluation.');
      }
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="max-w-7xl mx-auto py-10 px-4 sm:px-6 lg:px-8 space-y-8 min-h-screen">
      {/* Header Banner */}
      <div className="rounded-2xl bg-white border border-gray-200/90 p-6 sm:p-8 shadow-xs flex flex-col md:flex-row md:items-center md:justify-between gap-6">
        <div>
          <div className="flex flex-wrap items-center gap-2 mb-1">
            <span className="text-xl">🖼️</span>
            <span className="text-xs font-bold uppercase tracking-wider text-blue-600 bg-blue-50 px-2.5 py-0.5 rounded-full border border-blue-200">
              Sprint 3 • Week 5: Calibrated Ensemble Workbench (Sprint 2 • Task 4 UI)
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-gray-900 tracking-tight">
            Image Detection Forensic Workbench
          </h1>
          <p className="text-sm text-gray-500 mt-1 max-w-2xl">
            Calibrated multi-model ensemble (ResNet-18 + MobileNetV3-Small, T*={optimalTemp.toFixed(2)})
            inspecting synthetic diffusion signatures, latent artifacts, and channel spectra.
          </p>
          <p className="text-xs text-gray-600 mt-1">
            Member: <strong className="text-gray-700">Divisha Manak Bohra (23ESKCA038)</strong> •
            Hardware Acceleration: <strong className="text-emerald-600">Active (MPS / CUDA)</strong>
          </p>
        </div>

        {/* Mode Selector */}
        <div className="bg-gray-100 p-1.5 rounded-xl flex items-center shrink-0">
          <button
            type="button"
            onClick={() => {
              setMode('single');
              handleClearAll();
            }}
            className={`px-4 py-2 text-xs font-bold rounded-lg transition-all cursor-pointer ${
              mode === 'single'
                ? 'bg-white text-blue-600 shadow-2xs'
                : 'text-gray-600 hover:text-gray-900'
            }`}
          >
            Single Image Analysis
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('batch');
              handleClearAll();
            }}
            className={`px-4 py-2 text-xs font-bold rounded-lg transition-all cursor-pointer ${
              mode === 'batch'
                ? 'bg-white text-blue-600 shadow-2xs'
                : 'text-gray-600 hover:text-gray-900'
            }`}
          >
            Batch Processing (B ≤ 32)
          </button>
        </div>
      </div>

      {/* Fallback notification */}
      {fallbackWarning && (
        <div className="p-3.5 rounded-xl bg-blue-50 border border-blue-200 text-blue-800 text-xs flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span>ℹ️</span>
            <span>{fallbackWarning}</span>
          </div>
          <button
            type="button"
            onClick={() => setFallbackWarning(null)}
            className="text-blue-600 hover:text-blue-800 font-bold ml-2 cursor-pointer"
          >
            ✕
          </button>
        </div>
      )}

      {/* Error alert */}
      {error && (
        <FormAlert
          type="error"
          title="Analysis Could Not Proceed"
          message={error}
          onDismiss={() => setError(null)}
        />
      )}

      {/* Main Grid: Upload & Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Dropzone & Actions */}
        <div className="lg:col-span-7 space-y-5">
          <div className="bg-white rounded-2xl border border-gray-200/90 shadow-sm p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-gray-900 uppercase tracking-wider">
                {mode === 'single' ? 'Upload Image Evidence' : 'Batch Image Ingestion'}
              </h2>
              <span className="text-[11px] text-gray-500">
                {mode === 'single' ? '1 Image File' : 'Up to 32 Images'}
              </span>
            </div>

            <ImageUploadDropzone
              files={selectedFiles}
              onFilesSelected={handleFilesSelected}
              onFileRemoved={handleFileRemoved}
              onClearAll={handleClearAll}
              isMultiple={mode === 'batch'}
              maxFiles={32}
              disabled={isLoading}
              onSampleLoad={handleSampleLoad}
            />

            {/* Pre-Scan Operational Profile Selector (Sprint 3 Week 5) */}
            <div className="bg-gray-50/90 rounded-xl border border-gray-200 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-gray-700 uppercase tracking-wider text-[11px]">
                  Operating Threshold Profile
                </span>
                <span className="font-mono text-[11px] text-blue-700 font-bold">
                  τ* = {threshold.toFixed(2)} • T* = {optimalTemp.toFixed(3)}
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.values(profiles).map((prof) => {
                  const selected = activeProfile === prof.profile_name;
                  return (
                    <button
                      key={prof.profile_name}
                      type="button"
                      onClick={() => handleProfileSelect(prof.profile_name)}
                      title={prof.description}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-colors cursor-pointer ${
                        selected
                          ? 'bg-blue-600 text-white border-blue-600 shadow-2xs'
                          : 'bg-white text-gray-700 border-gray-200 hover:bg-gray-100'
                      }`}
                    >
                      {prof.profile_name.replace('_', ' ')} ({prof.optimal_threshold.toFixed(2)})
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Execute Button */}
            <div className="pt-2">
              <button
                type="button"
                disabled={isLoading || selectedFiles.length === 0}
                onClick={handleAnalyze}
                className="w-full py-3 px-4 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed text-white font-bold text-sm rounded-xl shadow-xs transition-all flex items-center justify-center gap-2 cursor-pointer"
              >
                {isLoading ? (
                  <>
                    <svg className="animate-spin h-4 w-4 text-white" viewBox="0 0 24 24">
                      <circle
                        className="opacity-25"
                        cx="12"
                        cy="12"
                        r="10"
                        stroke="currentColor"
                        strokeWidth="4"
                        fill="none"
                      />
                      <path
                        className="opacity-75"
                        fill="currentColor"
                        d="M4 12a8 8 0 018-8v8z"
                      />
                    </svg>
                    <span>Executing Neural Forensics...</span>
                  </>
                ) : (
                  <>
                    <span>🔍</span>
                    <span>
                      {mode === 'single'
                        ? 'Run Image Authenticity Scan'
                        : `Execute Batch Inference (${selectedFiles.length} files)`}
                    </span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Week 6: Forensic Channel Viewer (Left column when single evidence analyzed) */}
          {mode === 'single' && singleResult && selectedFiles.length > 0 && (
            <div className="pt-2">
              <ForensicEvidenceViewer
                selectedFile={selectedFiles[0]}
                verdict={singleResult.verdict}
              />
            </div>
          )}
        </div>

        {/* Right Column: Single Result Panels & Interaction Suite */}
        {mode === 'single' && (
          <div className="lg:col-span-5 space-y-5">
            {singleResult ? (
              <>
                {/* Visual Verdict Dial Gauge */}
                <VerdictGauge
                  verdict={
                    singleResult.probabilities.ai_generated >= threshold
                      ? 'AI_GENERATED'
                      : 'REAL'
                  }
                  confidence={
                    singleResult.probabilities.ai_generated >= threshold
                      ? singleResult.probabilities.ai_generated
                      : singleResult.probabilities.real
                  }
                  probabilities={singleResult.probabilities}
                  latencyMs={singleResult.latency_ms}
                  device={singleResult.device}
                />

                {/* Sprint 3 Week 5: Ensemble Consensus & Calibration Telemetry */}
                <EnsembleCalibrationCard
                  modelVersion={singleResult.model_version}
                  ensemble={singleResult.ensemble_metadata}
                  calibration={singleResult.calibration}
                />

                {/* Interactive Decision Boundary & Threshold Controller */}
                <DecisionBoundaryController
                  probabilities={singleResult.probabilities}
                  currentThreshold={threshold}
                  activeProfile={activeProfile}
                  profiles={profiles}
                  onThresholdChange={handleThresholdUpdate}
                  onResetThreshold={() => handleProfileSelect('balanced')}
                />

                {/* Technical Forensic Attributes Card */}
                <ImageMetadataCard data={singleResult} />

                {/* Week 6: Launch Official Audit Certificate Action */}
                <div className="bg-gradient-to-r from-blue-900 to-indigo-900 p-4 rounded-2xl text-white shadow-sm flex items-center justify-between gap-3">
                  <div>
                    <p className="text-xs font-bold uppercase tracking-wider text-blue-200">
                      Official Audit Certification
                    </p>
                    <p className="text-xs text-blue-100 mt-0.5">
                      Generate cryptographic chain-of-custody PDF certificate.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setIsReportModalOpen(true)}
                    className="px-3.5 py-2 text-xs font-bold bg-white hover:bg-gray-100 text-blue-900 rounded-xl shadow-xs transition-colors shrink-0 cursor-pointer"
                  >
                    View Certificate →
                  </button>
                </div>
              </>
            ) : (
              <div className="bg-white rounded-2xl border border-gray-200/90 shadow-sm p-12 text-center text-gray-600 space-y-3">
                <div className="w-12 h-12 rounded-xl bg-gray-100 text-gray-600 flex items-center justify-center mx-auto text-xl">
                  🧭
                </div>
                <h3 className="text-sm font-bold text-gray-700">Awaiting Evidence Submission</h3>
                <p className="text-xs text-gray-600 max-w-xs mx-auto">
                  Upload an image or click &quot;Load Sample&quot; on the left to view the interactive
                  verdict dial, decision boundary simulator, and forensic metadata.
                </p>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Batch Gallery Section (Full Width) */}
      {mode === 'batch' && batchResult && (
        <div className="pt-4 animate-in fade-in duration-300">
          <BatchResultsGallery
            data={batchResult}
            initialThreshold={threshold}
            onReset={handleClearAll}
          />
        </div>
      )}

      {/* Week 6: Forensic Audit Certificate Modal */}
      {singleResult && (
        <ForensicReportModal
          detection={singleResult}
          selectedFile={selectedFiles[0]}
          threshold={threshold}
          isOpen={isReportModalOpen}
          onClose={() => setIsReportModalOpen(false)}
        />
      )}
    </div>
  );
}
