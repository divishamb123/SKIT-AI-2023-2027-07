'use client';

/**
 * Dashboard — live image-service status, a quick image scan and this session's results
 *
 * Every number on this page is measured in the current browser session or returned by
 * the image service. Nothing is stored, so a page reload clears the list.
 */

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { useAuth } from '@/context/AuthContext';
import { FormAlert } from '@/components/ui/FormAlert';
import { ImageUploadDropzone } from '@/components/image-detection/ImageUploadDropzone';
import { describeImageError, detectImage, getImageServiceInfo } from '@/lib/api';
import { sha256Hex } from '@/lib/hash';
import { useIsClient } from '@/lib/useIsClient';
import {
  ImageDetectionResponse,
  ImageServiceInfo,
  SelectedImageFile,
} from '@/types/image-detection';

interface ScanRecord {
  result: ImageDetectionResponse;
  sha256: string;
  scannedAt: string;
}

type ServiceState =
  | { status: 'checking' }
  | { status: 'ready'; info: ImageServiceInfo }
  | { status: 'down'; reason: string };

function verdictLabel(result: ImageDetectionResponse): string {
  return result.is_ai ? 'Likely AI-generated' : 'Not flagged';
}

export default function DashboardPage() {
  const { user, isAuthenticated } = useAuth();
  const isClient = useIsClient();
  const signedInUser = isClient && isAuthenticated ? user : null;

  const [service, setService] = useState<ServiceState>({ status: 'checking' });
  const [files, setFiles] = useState<SelectedImageFile[]>([]);
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [records, setRecords] = useState<ScanRecord[]>([]);

  useEffect(() => {
    let active = true;
    getImageServiceInfo()
      .then((info) => {
        if (active) setService({ status: 'ready', info });
      })
      .catch((err: unknown) => {
        if (active) setService({ status: 'down', reason: describeImageError(err) });
      });
    return () => {
      active = false;
    };
  }, []);

  const handleScan = async () => {
    const file = files[0]?.file;
    if (!file) return;
    setScanning(true);
    setError(null);
    try {
      const result = await detectImage(file);
      const sha256 = await sha256Hex(file).catch(() => 'not available');
      const scannedAt = new Date().toLocaleTimeString();
      setRecords((prev) => [{ result, sha256, scannedAt }, ...prev]);
      setFiles([]);
    } catch (err: unknown) {
      setError(describeImageError(err));
    } finally {
      setScanning(false);
    }
  };

  const handleExport = () => {
    const blob = new Blob([JSON.stringify(records, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'image_scans_this_session.json';
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const flagged = records.filter((r) => r.result.is_ai).length;
  const meanLatency = records.length
    ? records.reduce((sum, r) => sum + r.result.latency_ms, 0) / records.length
    : null;
  const stats = [
    { label: 'Images scanned', value: String(records.length), note: 'In this session' },
    { label: 'Flagged as AI', value: String(flagged), note: 'In this session' },
    {
      label: 'Average scan time',
      value: meanLatency === null ? '–' : `${meanLatency.toFixed(0)} ms`,
      note: 'Measured by the image service',
    },
  ];

  return (
    <div className="max-w-7xl mx-auto py-8 px-4 sm:px-6 lg:px-8 space-y-8">
      {/* Session and service status */}
      <div className="rounded-2xl bg-white border border-gray-200/80 shadow-xs p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold text-gray-900">
            {signedInUser ? `Dashboard: ${signedInUser.name}` : 'Dashboard'}
          </h1>
          <p className="text-xs text-gray-600 mt-1" role="status">
            {service.status === 'checking' && 'Checking the image service…'}
            {service.status === 'ready' && (
              <>
                <span className="font-semibold text-emerald-700">Image service ready</span> on{' '}
                {service.info.device}: {service.info.model_name}
              </>
            )}
            {service.status === 'down' && (
              <>
                <span className="font-semibold text-rose-700">Image service not available.</span>{' '}
                {service.reason}
              </>
            )}
          </p>
        </div>
        {!signedInUser && (
          <div className="flex items-center gap-2.5">
            <Link
              href="/login"
              className="px-3.5 py-2 text-xs font-semibold text-gray-700 bg-gray-50 hover:bg-gray-100 border border-gray-200 rounded-lg transition-colors"
            >
              Sign In
            </Link>
            <Link
              href="/register"
              className="px-3.5 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg shadow-xs transition-colors"
            >
              Create Account
            </Link>
          </div>
        )}
      </div>

      {/* Measured in this session */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {stats.map((s) => (
          <div key={s.label} className="bg-white rounded-xl border border-gray-200/80 p-5 shadow-xs">
            <span className="text-xs font-semibold text-gray-600">{s.label}</span>
            <p className="text-2xl font-extrabold text-gray-900 mt-2">{s.value}</p>
            <p className="text-[11px] text-gray-500 mt-1">{s.note}</p>
          </div>
        ))}
      </div>

      {/* Quick scan */}
      <div className="bg-white rounded-2xl border border-gray-200/80 shadow-sm p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-bold text-gray-900">Scan an image</h2>
          <Link href="/image-detection" className="text-xs font-semibold text-blue-600 hover:underline">
            Open the full image page (batch, thresholds, report) →
          </Link>
        </div>
        {error && <FormAlert type="error" message={error} onDismiss={() => setError(null)} />}
        <ImageUploadDropzone
          files={files}
          onFilesSelected={(selected) => setFiles(selected.slice(-1))}
          onFileRemoved={() => setFiles([])}
          onClearAll={() => setFiles([])}
          disabled={scanning}
        />
        <button
          type="button"
          disabled={scanning || files.length === 0}
          onClick={handleScan}
          className="px-5 py-2.5 text-sm font-bold bg-blue-600 hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed text-white rounded-xl transition-colors cursor-pointer"
        >
          {scanning ? 'Scoring…' : 'Analyse image'}
        </button>
      </div>

      {/* Other modalities */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
        <Link
          href="/text-detection"
          className="bg-white rounded-xl border border-gray-200/80 p-5 hover:border-blue-400 transition-colors"
        >
          <p className="font-bold text-gray-900">Text detection</p>
          <p className="text-xs text-gray-600 mt-1">Opens the text detection page.</p>
        </Link>
        <Link
          href="/audio-detection"
          className="bg-white rounded-xl border border-gray-200/80 p-5 hover:border-blue-400 transition-colors"
        >
          <p className="font-bold text-gray-900">Audio detection</p>
          <p className="text-xs text-gray-600 mt-1">Opens the audio detection page.</p>
        </Link>
      </div>

      {/* This session's scans */}
      <div className="bg-white rounded-2xl border border-gray-200/80 shadow-sm overflow-hidden">
        <div className="p-6 border-b border-gray-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-gray-900">Scans in this session</h2>
            <p className="text-xs text-gray-500 mt-0.5">Cleared when the page is reloaded.</p>
          </div>
          {records.length > 0 && (
            <button
              type="button"
              onClick={handleExport}
              className="px-3 py-1.5 text-xs font-medium text-gray-700 bg-white hover:bg-gray-50 border border-gray-200 rounded-lg transition-colors cursor-pointer"
            >
              Export JSON
            </button>
          )}
        </div>
        {records.length === 0 ? (
          <p className="p-8 text-center text-sm text-gray-600">No images scanned yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-gray-200 text-left text-xs">
              <thead className="bg-gray-50/80 text-gray-600 font-semibold">
                <tr>
                  <th className="py-3 px-4">File</th>
                  <th className="py-3 px-4">Result</th>
                  <th className="py-3 px-4">AI score</th>
                  <th className="py-3 px-4">Certainty</th>
                  <th className="py-3 px-4">SHA-256</th>
                  <th className="py-3 px-4">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100 text-gray-700">
                {records.map(({ result, sha256, scannedAt }) => (
                  <tr key={result.request_id}>
                    <td className="py-3 px-4 font-medium text-gray-900 max-w-[220px] truncate" title={result.filename}>
                      {result.filename}
                    </td>
                    <td className="py-3 px-4">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-bold ${
                          result.is_ai ? 'bg-rose-100 text-rose-800' : 'bg-emerald-100 text-emerald-800'
                        }`}
                      >
                        {verdictLabel(result)}
                      </span>
                      {result.ensemble_metadata?.members_disagree && (
                        <span className="ml-2 text-amber-800">detectors disagree</span>
                      )}
                    </td>
                    <td className="py-3 px-4 tabular-nums">
                      {(result.probabilities.ai_generated * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 tabular-nums">{(result.confidence * 100).toFixed(0)}%</td>
                    <td className="py-3 px-4 font-mono" title={sha256}>
                      {sha256.slice(0, 12)}…
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">{scannedAt}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
