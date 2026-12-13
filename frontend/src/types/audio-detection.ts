export type AudioThresholdMode = 'balanced' | 'high_security' | 'forensic';

export interface AudioThresholdProfile {
  mode: AudioThresholdMode;
  threshold: number;
  description: string;
  target_metric: string;
}

export interface AudioThresholdProfilesResponse {
  default_mode: AudioThresholdMode;
  temperature: number;
  eer_reference: {
    eer_percent: number;
    eer_threshold: number;
    total_samples: number;
    dataset: string;
  };
  profiles: Record<string, AudioThresholdProfile>;
}

export interface AudioServiceInfo {
  status: 'healthy' | 'degraded' | string;
  model_loaded: boolean;
  weights_path?: string;
  device?: string;
  threshold_mode?: AudioThresholdMode | string;
  decision_threshold?: number;
  error?: string;
}

export interface AudioDetectionResponse {
  filename: string;
  file_size_bytes: number;
  model_name: string;
  verdict: string;
  ai_probability: number;
  confidence_score: number;
  calibrated_verdict: 'spoof' | 'bonafide' | string;
  calibrated_probability: number;
  confidence_tier: 'high' | 'medium' | 'low' | string;
  active_mode: AudioThresholdMode | string;
  active_threshold: number;
  raw_score: number;
  processing_time_ms: number;
  device_used: string;
  anomaly_flags: string[];
}

export interface AudioJobStatusResponse {
  id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled' | string;
  modality: string;
  file_name: string | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  result?: {
    verdict: string;
    ai_probability: number;
    confidence_score: number;
    model_name: string;
    processing_time_ms: number;
    device_used: string;
    calibration?: {
      active_mode: string;
      active_threshold: number;
      calibrated_verdict: string;
      calibrated_probability: number;
      confidence_tier: string;
      raw_score: number;
    };
    anomaly_flags?: string[];
    spectrogram_object_key?: string | null;
  } | null;
  error_message: string | null;
}
