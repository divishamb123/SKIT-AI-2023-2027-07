'use client';

import React, { useEffect, useState } from 'react';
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
  ThresholdProfilesResponse,
} from '@/types/image-detection';
import {
  describeImageError,
  detectImage,
  detectImageBatch,
  getThresholdProfiles,
  DetectImageOptions,
} from '@/lib/api';

export default function ImageDetectionPage() {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [selectedFiles, setSelectedFiles] = useState<SelectedImageFile[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Profiles come from the image service; there are no built-in numbers.
  const [profileInfo, setProfileInfo] = useState<ThresholdProfilesResponse | null>(null);
  const [serviceError, setServiceError] = useState<string | null>(null);
  const [activeProfile, setActiveProfile] = useState<string>('balanced');
  const [threshold, setThreshold] = useState<number | null>(null);

  const applyProfiles = (res: ThresholdProfilesResponse) => {
    setServiceError(null);
    setProfileInfo(res);
    setActiveProfile(res.default_profile);
    setThreshold(res.profiles[res.default_profile]?.optimal_threshold ?? null);
  };

  const loadProfiles = () =>
    getThresholdProfiles()
      .then(applyProfiles)
      .catch((err: unknown) => setServiceError(describeImageError(err)));

  useEffect(() => {
    let active = true;
    getThresholdProfiles()
      .then((res) => {
        if (active) applyProfiles(res);
      })
      .catch((err: unknown) => {
        if (active) setServiceError(describeImageError(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const handleThresholdUpdate = (newThreshold: number, newProfile?: string) => {
    setThreshold(newThreshold);
    setActiveProfile(newProfile ?? 'custom');
  };

  const handleProfileSelect = (key: string) => {
    const info = profileInfo?.profiles[key];
    if (info) handleThresholdUpdate(info.optimal_threshold, key);
  };

  // Report modal state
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

  // Perform Analysis
  const handleAnalyze = async () => {
    if (selectedFiles.length === 0) {
      setError('Please select or upload at least one image file to inspect.');
      return;
    }

    setIsLoading(true);
    setError(null);
    setSingleResult(null);
    setBatchResult(null);

    const options: DetectImageOptions =
      activeProfile === 'custom' && threshold !== null
        ? { threshold }
        : { profile: activeProfile };

    try {
      if (mode === 'single') {
        const result = await detectImage(selectedFiles[0].file, options);
        setSingleResult(result);
        setThreshold(result.calibration?.operating_threshold ?? threshold);
      } else {
        setBatchResult(await detectImageBatch(selectedFiles.map((f) => f.file), options));
      }
      if (!profileInfo) await loadProfiles();
    } catch (err: unknown) {
      setError(describeImageError(err));
    } finally {
      setIsLoading(false);
    }
  };

  const batchThreshold =
    batchResult?.results[0]?.calibration?.operating_threshold ?? threshold;

  return (
    <div className="max-w-7xl mx-auto py-10 px-4 sm:px-6 lg:px-8 space-y-8 min-h-screen">
      {/* Header Banner */}
      <div className="rounded-2xl bg-white border border-gray-200/90 p-6 sm:p-8 shadow-xs flex flex-col md:flex-row md:items-center md:justify-between gap-6">
        <div>
          <div className="flex flex-wrap items-center gap-2 mb-1">
            <span className="text-xl">🖼️</span>
            <span className="text-xs font-bold uppercase tracking-wider text-blue-600 bg-blue-50 px-2.5 py-0.5 rounded-full border border-blue-200">
              Image module
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-gray-900 tracking-tight">
            Image Detection
          </h1>
          <p className="text-sm text-gray-500 mt-1 max-w-2xl">
            Three published detectors score each image: CNNDetection looks for GAN artefacts,
            Grag2021 looks for diffusion artefacts, and Community Forensics was trained on images
            from thousands of generators. The result is an estimate, not proof.
          </p>
          <p className="text-xs text-gray-600 mt-1">
            Member: <strong className="text-gray-700">Divisha Manak Bohra (23ESKCA038)</strong>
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

      {serviceError && !error && (
        <FormAlert type="error" title="Image service not ready" message={serviceError} />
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
            />

            {/* Pre-Scan Operational Profile Selector */}
            <div className="bg-gray-50/90 rounded-xl border border-gray-200 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-gray-700 uppercase tracking-wider text-[11px]">
                  Operating Threshold Profile
                </span>
                <span className="font-mono text-[11px] text-blue-700 font-bold">
                  {threshold === null ? 'not loaded' : `τ = ${threshold.toFixed(2)}`}
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.values(profileInfo?.profiles ?? {}).map((prof) => {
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
                      {prof.name} ({prof.optimal_threshold.toFixed(2)})
                    </button>
                  );
                })}
              </div>
              {profileInfo && (
                <p className="text-[11px] text-gray-500">
                  Thresholds were chosen on: {profileInfo.fitted_on}.
                </p>
              )}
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
                    <span>Scoring…</span>
                  </>
                ) : (
                  <>
                    <span>🔍</span>
                    <span>
                      {mode === 'single'
                        ? 'Analyse image'
                        : `Analyse ${selectedFiles.length} images`}
                    </span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Channel viewer */}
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
            {singleResult && threshold !== null ? (
              <>
                {/* Visual Verdict Dial Gauge */}
                <VerdictGauge
                  verdict={
                    singleResult.probabilities.ai_generated >= threshold
                      ? 'AI_GENERATED'
                      : 'REAL'
                  }
                  confidence={singleResult.confidence}
                  probabilities={singleResult.probabilities}
                  latencyMs={singleResult.latency_ms}
                  device={singleResult.device}
                />

                {/* Detector breakdown */}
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
                  profiles={profileInfo?.profiles}
                  onThresholdChange={handleThresholdUpdate}
                  onResetThreshold={() => handleProfileSelect('balanced')}
                />

                {/* Technical Forensic Attributes Card */}
                <ImageMetadataCard data={singleResult} />

                {/* Report */}
                <div className="bg-gradient-to-r from-blue-900 to-indigo-900 p-4 rounded-2xl text-white shadow-sm flex items-center justify-between gap-3">
                  <div>
                    <p className="text-xs font-bold uppercase tracking-wider text-blue-200">
                      Analysis report
                    </p>
                    <p className="text-xs text-blue-100 mt-0.5">
                      Summary of this result with the file&apos;s SHA-256 hash.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setIsReportModalOpen(true)}
                    className="px-3.5 py-2 text-xs font-bold bg-white hover:bg-gray-100 text-blue-900 rounded-xl shadow-xs transition-colors shrink-0 cursor-pointer"
                  >
                    View report →
                  </button>
                </div>
              </>
            ) : (
              <div className="bg-white rounded-2xl border border-gray-200/90 shadow-sm p-12 text-center text-gray-600 space-y-3">
                <div className="w-12 h-12 rounded-xl bg-gray-100 text-gray-600 flex items-center justify-center mx-auto text-xl">
                  🧭
                </div>
                <h3 className="text-sm font-bold text-gray-700">No image analysed yet</h3>
                <p className="text-xs text-gray-600 max-w-xs mx-auto">
                  Upload an image on the left to see its score, what each detector said and the
                  image details.
                </p>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Batch Gallery Section (Full Width) */}
      {mode === 'batch' && batchResult && (batchThreshold !== null || batchResult.results.length === 0) && (
        <div className="pt-4 animate-in fade-in duration-300">
          <BatchResultsGallery
            data={batchResult}
            key={batchResult.request_id}
            initialThreshold={batchThreshold ?? 0.5}
            onReset={handleClearAll}
          />
        </div>
      )}

      {/* Report modal */}
      {singleResult && threshold !== null && (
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
