'use client';

import React, { useState, useEffect } from 'react';
import {
  ImageDetectionResponse,
  SelectedImageFile,
} from '@/types/image-detection';
import { sha256Hex } from '@/lib/hash';

interface ForensicReportModalProps {
  detection: ImageDetectionResponse;
  selectedFile?: SelectedImageFile;
  threshold: number;
  isOpen: boolean;
  onClose: () => void;
}

const LIMITATIONS =
  'This is an automated estimate and can be wrong in both directions. ' +
  'A low score does not prove that an image is a real photograph.';

export function ForensicReportModal({
  detection,
  selectedFile,
  threshold,
  isOpen,
  onClose,
}: ForensicReportModalProps) {
  const [hash, setHash] = useState<{ file: File; value: string } | null>(null);
  const file = selectedFile?.file;

  useEffect(() => {
    if (!isOpen || !file) return;
    let active = true;
    sha256Hex(file)
      .catch(() => 'Not available: this browser could not hash the file')
      .then((value) => {
        if (active) setHash({ file, value });
      });
    return () => {
      active = false;
    };
  }, [isOpen, file]);

  const sha256 = hash && hash.file === file ? hash.value : 'Computing…';

  if (!isOpen) return null;

  const isAI = detection.probabilities.ai_generated >= threshold;

  const handlePrint = () => {
    window.print();
  };

  const handleExportJson = () => {
    const reportData = {
      project_id: 'SKIT/AI/2023-2027/07',
      institution: 'Swami Keshvanand Institute of Technology, Management & Gramothan (SKIT)',
      department: 'Computer Science & Engineering (Artificial Intelligence)',
      module_developer: 'Divisha Manak Bohra (23ESKCA038)',
      report_type: 'AI image analysis report (student project, not a certificate)',
      request_id: detection.request_id,
      timestamp: new Date().toISOString(),
      evidence: {
        filename: detection.filename,
        sha256_hash: sha256,
        dimensions: `${detection.image_metadata.width}x${detection.image_metadata.height}`,
        channels: detection.image_metadata.channels,
        format: detection.image_metadata.format,
      },
      forensics: {
        model_version: detection.model_version,
        hardware_device: detection.device,
        inference_latency_ms: detection.latency_ms,
        threshold_applied: threshold,
        verdict_at_threshold: isAI ? 'AI_GENERATED' : 'REAL',
        certainty: detection.confidence,
        probabilities: detection.probabilities,
        calibration: detection.calibration ?? null,
        ensemble_metadata: detection.ensemble_metadata ?? null,
      },
      limitations: LIMITATIONS,
    };

    const dataStr =
      'data:text/json;charset=utf-8,' +
      encodeURIComponent(JSON.stringify(reportData, null, 2));
    const dlAnchor = document.createElement('a');
    dlAnchor.setAttribute('href', dataStr);
    dlAnchor.setAttribute(
      'download',
      `image_analysis_report_${detection.request_id.slice(0, 8)}.json`
    );
    dlAnchor.click();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xs flex items-center justify-center p-4 overflow-y-auto"
      onClick={onClose}
    >
      <div
        className="bg-white rounded-3xl max-w-2xl w-full p-6 sm:p-8 space-y-6 shadow-2xl border border-gray-200 my-8"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="border-b-2 border-gray-900 pb-4 text-center space-y-1">
          <div className="flex items-center justify-center gap-2">
            <span className="text-2xl">🏛️</span>
            <span className="text-xs font-bold uppercase tracking-widest text-gray-700">
              Department of Computer Science & Engineering
            </span>
          </div>
          <h2 className="text-lg sm:text-xl font-extrabold text-gray-900 tracking-tight uppercase">
            AI Image Analysis Report
          </h2>
          <p className="text-[11px] text-gray-500">
            Project ID: <strong>SKIT/AI/2023-2027/07</strong> • Image module:{' '}
            <strong>Divisha Manak Bohra (23ESKCA038)</strong>
          </p>
        </div>

        {/* Evidence & Case Overview */}
        <div className="grid grid-cols-2 gap-3 text-xs bg-gray-50 p-4 rounded-2xl border border-gray-200">
          <div>
            <span className="text-gray-500 font-medium">Request ID</span>
            <p className="font-mono font-bold text-gray-900 truncate">
              {detection.request_id}
            </p>
          </div>
          <div>
            <span className="text-gray-500 font-medium">File name</span>
            <p className="font-bold text-gray-900 truncate" title={detection.filename}>
              {detection.filename}
            </p>
          </div>
          <div className="col-span-2">
            <span className="text-gray-500 font-medium">SHA-256 of the file</span>
            <p className="font-mono text-[10px] text-gray-700 bg-white p-1.5 rounded border border-gray-200 break-all select-all">
              {sha256}
            </p>
          </div>
        </div>

        {/* Verdict */}
        <div
          className={`p-5 rounded-2xl border-2 text-center space-y-1 ${
            isAI
              ? 'bg-rose-50 border-rose-400 text-rose-950'
              : 'bg-emerald-50 border-emerald-400 text-emerald-950'
          }`}
        >
          <span className="text-xs font-extrabold uppercase tracking-widest block">
            Result
          </span>
          <p className="text-2xl font-black tracking-tight">
            {isAI ? 'LIKELY AI-GENERATED' : 'NO SIGNS OF AI GENERATION FOUND'}
          </p>
          <p className="text-xs font-semibold">
            AI score: {(detection.probabilities.ai_generated * 100).toFixed(1)}% • Certainty:{' '}
            {(detection.confidence * 100).toFixed(0)}% • Threshold:{' '}
            {threshold.toFixed(2)}
          </p>
        </div>

        {/* Technical Attributes Table */}
        <div className="space-y-2 text-xs">
          <h4 className="font-bold text-gray-700 uppercase tracking-wider text-[11px]">
            Model details
          </h4>
          <div className="grid grid-cols-3 gap-2">
            <div className="bg-gray-50 p-2.5 rounded-xl border border-gray-200">
              <span className="text-gray-500 text-[10px]">Model version</span>
              <p className="font-bold text-gray-900">{detection.model_version}</p>
            </div>
            <div className="bg-gray-50 p-2.5 rounded-xl border border-gray-200">
              <span className="text-gray-500 text-[10px]">Processing Latency</span>
              <p className="font-bold text-blue-600">{detection.latency_ms.toFixed(1)} ms</p>
            </div>
            <div className="bg-gray-50 p-2.5 rounded-xl border border-gray-200">
              <span className="text-gray-500 text-[10px]">Device</span>
              <p className="font-bold text-emerald-600 uppercase">{detection.device}</p>
            </div>
          </div>
        </div>

        <p className="pt-3 border-t border-gray-200 text-[11px] text-gray-600">{LIMITATIONS}</p>

        {/* Action Buttons */}
        <div className="flex flex-wrap items-center justify-end gap-2.5 pt-2">
          <button
            type="button"
            onClick={handleExportJson}
            className="px-3.5 py-2 text-xs font-semibold text-gray-700 bg-gray-100 hover:bg-gray-200 border border-gray-300 rounded-xl transition-colors cursor-pointer"
          >
            Export JSON
          </button>
          <button
            type="button"
            onClick={handlePrint}
            className="px-4 py-2 text-xs font-bold text-white bg-blue-600 hover:bg-blue-700 rounded-xl shadow-xs transition-colors cursor-pointer"
          >
            🖨️ Print / Save as PDF
          </button>
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-2 text-xs font-semibold text-gray-500 hover:text-gray-700 border border-gray-200 rounded-xl transition-colors cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
