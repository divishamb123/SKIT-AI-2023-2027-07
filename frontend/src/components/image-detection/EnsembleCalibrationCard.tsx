'use client';

/**
 * EnsembleCalibrationCard.tsx — Multi-Model Ensemble Consensus & Calibration Telemetry
 *
 * Student: Divisha Manak Bohra (23ESKCA038)
 * Sprint: Sprint 3 — Accuracy Optimisation (Week 5 Full-Stack Workbench Integration)
 * Displays ResNet-18 + MobileNetV3-Small soft-voting fusion, consensus agreement,
 * temperature scaling (T* = 0.550), active threshold profile, and confidence tier.
 */

import React from 'react';
import {
  CalibrationMetadata,
  EnsembleMetadata,
} from '@/types/image-detection';

interface EnsembleCalibrationCardProps {
  modelVersion: string;
  ensemble?: EnsembleMetadata | null;
  calibration?: CalibrationMetadata | null;
}

const MODEL_LABELS: Record<string, { title: string; subtitle: string }> = {
  resnet18: {
    title: 'ResNet-18',
    subtitle: 'Deep Residual Spatial Extractor',
  },
  mobilenet_v3: {
    title: 'MobileNetV3-Small',
    subtitle: 'Lightweight Inverted-Residual Backbone',
  },
};

function getTierBadgeClasses(tier?: 'HIGH' | 'MEDIUM' | 'LOW'): string {
  if (tier === 'HIGH') {
    return 'bg-emerald-50 text-emerald-800 border-emerald-200';
  }
  if (tier === 'MEDIUM') {
    return 'bg-amber-50 text-amber-800 border-amber-200';
  }
  return 'bg-rose-50 text-rose-800 border-rose-200';
}

export function EnsembleCalibrationCard({
  modelVersion,
  ensemble,
  calibration,
}: EnsembleCalibrationCardProps) {
  if (!ensemble && !calibration) {
    return null;
  }

  const consensusPct = ensemble ? (ensemble.consensus_score * 100).toFixed(1) : null;

  return (
    <div className="bg-white rounded-2xl border border-gray-200/90 shadow-sm p-6 space-y-5">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-gray-100 pb-3">
        <div>
          <h3 className="text-sm font-bold text-gray-900 uppercase tracking-wider flex items-center gap-2">
            <span>🧠</span> Ensemble Consensus &amp; Calibration
          </h3>
          <p className="text-xs text-gray-500 mt-0.5">
            {ensemble
              ? 'Weighted Soft-Voting Fusion (ResNet-18 + MobileNetV3-Small) with Temperature Scaling.'
              : 'Temperature-calibrated operating decision telemetry.'}
          </p>
        </div>

        <span className="text-[11px] font-mono text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded-full border border-blue-200 shrink-0">
          {modelVersion}
        </span>
      </div>

      {/* Temperature Calibration & Confidence Tier Strip */}
      {calibration && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
          <div className="bg-gray-50 rounded-xl p-2.5 border border-gray-100">
            <span className="text-[10px] font-semibold uppercase text-gray-500 block">
              Temperature (T*)
            </span>
            <p className="font-mono font-bold text-gray-900 mt-0.5">
              {calibration.temperature.toFixed(3)}
            </p>
            <span className="text-[10px] text-emerald-600 font-medium">
              {calibration.calibrated ? 'Calibrated (ECE 0.78%)' : 'Raw Logits'}
            </span>
          </div>

          <div className="bg-gray-50 rounded-xl p-2.5 border border-gray-100">
            <span className="text-[10px] font-semibold uppercase text-gray-500 block">
              Active Profile
            </span>
            <p className="font-bold text-blue-700 mt-0.5 uppercase truncate">
              {calibration.profile.replace('_', ' ')}
            </p>
            <span className="text-[10px] text-gray-500 font-mono">
              τ* = {calibration.operating_threshold.toFixed(2)}
            </span>
          </div>

          <div className="bg-gray-50 rounded-xl p-2.5 border border-gray-100">
            <span className="text-[10px] font-semibold uppercase text-gray-500 block">
              Margin (Δ)
            </span>
            <p className="font-mono font-bold text-gray-900 mt-0.5">
              {(calibration.margin_distance * 100).toFixed(1)}%
            </p>
            <span className="text-[10px] text-gray-500">From decision boundary</span>
          </div>

          <div className="bg-gray-50 rounded-xl p-2.5 border border-gray-100 flex flex-col justify-between">
            <span className="text-[10px] font-semibold uppercase text-gray-500 block">
              Confidence Tier
            </span>
            <div className="mt-1">
              <span
                className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-bold border ${getTierBadgeClasses(
                  calibration.confidence_tier
                )}`}
              >
                {calibration.confidence_tier}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Multi-Model Soft Voting Breakdown */}
      {ensemble && (
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-bold text-gray-700 uppercase tracking-wider text-[11px]">
              Backbone Sub-Model Breakdown ({ensemble.ensemble_strategy})
            </span>
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-indigo-50 text-indigo-700 border border-indigo-200">
                Consensus: {consensusPct}%
              </span>
              <span className="text-[10px] font-mono text-gray-500">
                σ² = {ensemble.disagreement_variance.toFixed(5)}
              </span>
            </div>
          </div>

          <div className="space-y-2.5">
            {ensemble.submodels.map((sub) => {
              const info = MODEL_LABELS[sub.model_name] || {
                title: sub.model_name,
                subtitle: 'Neural Backbone',
              };
              const isAI = sub.verdict === 'AI_GENERATED';
              const aiPct = (sub.probabilities.ai_generated * 100).toFixed(1);
              const realPct = (sub.probabilities.real * 100).toFixed(1);

              return (
                <div
                  key={sub.model_name}
                  className="p-3 rounded-xl bg-gray-50/80 border border-gray-200/80 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-bold text-gray-900">
                          {info.title}
                        </span>
                        <span className="text-[10px] font-mono text-gray-600 bg-white px-1.5 py-0.5 rounded border border-gray-200">
                          w = {sub.weight.toFixed(2)}
                        </span>
                      </div>
                      <p className="text-[10px] text-gray-500">{info.subtitle}</p>
                    </div>

                    <div className="text-right">
                      <span
                        className={`inline-block px-2 py-0.5 rounded-full text-[10px] font-bold border ${
                          isAI
                            ? 'bg-rose-50 text-rose-800 border-rose-200'
                            : 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        }`}
                      >
                        {sub.verdict} ({(sub.confidence * 100).toFixed(1)}%)
                      </span>
                      <p className="text-[10px] text-gray-500 font-mono mt-0.5">
                        {sub.latency_ms.toFixed(1)} ms
                      </p>
                    </div>
                  </div>

                  {/* Dual probability bar */}
                  <div className="space-y-1">
                    <div className="flex justify-between text-[10px] font-semibold">
                      <span className="text-emerald-700">Real: {realPct}%</span>
                      <span className="text-rose-700">AI: {aiPct}%</span>
                    </div>
                    <div className="w-full h-2 bg-gray-200 rounded-full overflow-hidden flex">
                      <div
                        style={{ width: `${realPct}%` }}
                        className="bg-emerald-500 h-full"
                      />
                      <div
                        style={{ width: `${aiPct}%` }}
                        className="bg-rose-500 h-full"
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
