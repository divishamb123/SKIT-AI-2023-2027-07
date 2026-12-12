/**
 * image-detection.ts — TypeScript Schemas for Sprint 2 Image Detection Interface
 *
 * Student: Divisha Manak Bohra (23ESKCA038)
 * Sprint: Sprint 2 — Baseline Detection Service
 * Tasks:
 *   - Task 4: Designing image upload and result interaction components (Weeks 5 & 6)
 */

export interface ImageMetadata {
  width: number;
  height: number;
  channels: number;
  format: string;
}

export interface ImageProbabilities {
  real: number;
  ai_generated: number;
}

// --------------------------------------------------------------------------
// Sprint 3: Multi-Model Ensemble, Calibration & Threshold Profile Schemas
// --------------------------------------------------------------------------

export interface SubModelPrediction {
  model_name: string;
  weight: number;
  verdict: 'REAL' | 'AI_GENERATED';
  confidence: number;
  probabilities: ImageProbabilities;
  latency_ms: number | null;
}

export interface EnsembleMetadata {
  ensemble_strategy: string;
  submodels: SubModelPrediction[];
  consensus_score: number;
  disagreement_variance: number;
  /** True when the two detectors differ too much; the score is then pulled to 0.5. */
  members_disagree: boolean;
}

export interface CalibrationMetadata {
  method: string;
  temperature: number | null;
  profile: string;
  operating_threshold: number;
  margin_distance: number;
  confidence_tier: 'HIGH' | 'MEDIUM' | 'LOW';
}

export interface ThresholdProfileInfo {
  profile_name: string;
  name: string;
  optimal_threshold: number;
  target_objective: string;
  description: string;
  /** Error rates measured on the tuning split, not on the test split. */
  expected_fpr: number;
  expected_fnr: number;
}

export interface ThresholdProfilesResponse {
  profiles: Record<string, ThresholdProfileInfo>;
  default_profile: string;
  fitted_on: string;
}

export interface ImageServiceInfo {
  service_name: string;
  model_name: string;
  model_version: string;
  device: string;
  status: string;
}

export interface ImageDetectionResponse {
  filename: string;
  verdict: 'REAL' | 'AI_GENERATED';
  is_ai: boolean;
  /** Certainty from 0 to 1 (|2p - 1|, lower when the detectors disagree). Not a probability. */
  confidence: number;
  probabilities: ImageProbabilities;
  image_metadata: ImageMetadata;
  latency_ms: number;
  model_version: string;
  device: string;
  request_id: string;
  ensemble_metadata?: EnsembleMetadata | null;
  calibration?: CalibrationMetadata | null;
}

export interface BatchImageItem {
  index: number;
  filename: string;
  verdict: 'REAL' | 'AI_GENERATED';
  is_ai: boolean;
  confidence: number;
  probabilities: ImageProbabilities;
  image_metadata: ImageMetadata;
  latency_ms: number;
  ensemble_metadata?: EnsembleMetadata | null;
  calibration?: CalibrationMetadata | null;
}

export interface BatchImageErrorItem {
  index: number;
  filename: string;
  error_code: string;
  error_message: string;
}

/** Batch answer exactly as the image service sends it. */
export interface RawBatchImageDetectionResponse {
  batch_id: string;
  results: Omit<BatchImageItem, 'index'>[];
  errors: { index: number; filename: string; error_code: string; message: string }[];
  summary: {
    total_submitted: number;
    successful_count: number;
    failed_count: number;
  };
  batch_latency_ms: number;
  avg_latency_per_image_ms: number;
  device: string;
}

/** Batch answer in the shape the gallery uses (see normaliseBatchResponse). */
export interface BatchImageDetectionResponse {
  batch_size: number;
  successful_count: number;
  failed_count: number;
  results: BatchImageItem[];
  errors: BatchImageErrorItem[];
  total_latency_ms: number;
  avg_latency_ms: number;
  throughput_fps: number;
  device: string;
  request_id: string;
}

export interface SelectedImageFile {
  file: File;
  previewUrl: string;
  id: string;
  dimensions?: { width: number; height: number };
}

// --------------------------------------------------------------------------
// Sprint 2 Week 6: Advanced Result Interaction & Evidence Inspection Schemas
// --------------------------------------------------------------------------

export type ConfidenceTier =
  | 'HIGH_AI'
  | 'SUSPICIOUS_AI'
  | 'AMBIGUOUS'
  | 'PLAUSIBLE_REAL'
  | 'HIGH_REAL';

export interface ThresholdSimulationResult {
  threshold: number; // e.g. 0.50
  adjustedVerdict: 'REAL' | 'AI_GENERATED';
  margin: number;
  confidenceTier: ConfidenceTier;
  confidenceLabel: string;
  riskLevel: 'critical' | 'high' | 'moderate' | 'low' | 'minimal';
}
