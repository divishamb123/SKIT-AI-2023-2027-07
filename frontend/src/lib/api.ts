import axios, { AxiosError, InternalAxiosRequestConfig } from 'axios';
import { DetectionVerdict } from '@/components/types';
import {
  AudioDetectionResponse,
  AudioJobStatusResponse,
  AudioServiceInfo,
  AudioThresholdMode,
  AudioThresholdProfilesResponse,
} from '@/types/audio-detection';
import {
  ImageDetectionResponse,
  BatchImageDetectionResponse,
  ImageServiceInfo,
  RawBatchImageDetectionResponse,
  ThresholdProfilesResponse,
} from '@/types/image-detection';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api';
const IMAGE_SERVICE_URL =
  process.env.NEXT_PUBLIC_IMAGE_SERVICE_URL || 'http://localhost:8004';

export const apiClient = axios.create({
  baseURL: API_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  withCredentials: true, // the sign-in session is kept in cookies
});

let refreshing: Promise<unknown> | null = null;

/** Renew the session. Requests that fail together share one renewal, since each refresh
 * token works only once. */
function refreshSession(): Promise<unknown> {
  refreshing ??= apiClient.post('/v1/auth/refresh').finally(() => {
    refreshing = null;
  });
  return refreshing;
}

/** Access lasts 15 minutes. On a 401, renew the session once and repeat the request. */
export async function retryAfterRefresh(error: AxiosError) {
  const config = error.config as (InternalAxiosRequestConfig & { retried?: boolean }) | undefined;
  const isSignIn = /\/auth\/(login|register|refresh|logout)$/.test(config?.url ?? '');
  if (!config || error.response?.status !== 401 || config.retried || isSignIn) {
    throw error;
  }
  try {
    await refreshSession();
  } catch {
    throw error;
  }
  config.retried = true;
  return apiClient.request(config);
}

apiClient.interceptors.response.use(undefined, retryAfterRefresh);

export const imageApiClient = axios.create({
  baseURL: IMAGE_SERVICE_URL,
});

// --------------------------------------------------------------------------
// Text Detection (Member 2: Aryansh Agarwal)
// --------------------------------------------------------------------------
export async function detectText(text: string): Promise<DetectionVerdict> {
  const response = await apiClient.post('/v1/detect/text', { text });
  const { label, confidence, model_version, ai_probability, threshold } = response.data;
  return {
    isAI: label === 'ai',
    confidence,
    label: label === 'ai' ? 'AI Generated' : 'Human Written',
    modelVersion: model_version,
    aiProbability: ai_probability,
    threshold,
  };
}

/** State of the API gateway and of the text model, for the health page. */
export async function getGatewayHealth(): Promise<{ version: string }> {
  const response = await apiClient.get('/internal/health', {
    baseURL: API_URL.replace(/\/api\/?$/, ''),
    timeout: 15000,
  });
  return response.data;
}

export async function getTextServiceInfo(): Promise<{ model_version: string; threshold: number }> {
  const response = await apiClient.get('/v1/detect/text/health', { timeout: 15000 });
  return response.data;
}

// --------------------------------------------------------------------------
// Image Detection (Member 1: Divisha Manak Bohra - Sprint 2 & Sprint 3)
// --------------------------------------------------------------------------
export interface DetectImageOptions {
  threshold?: number;
  profile?: 'balanced' | 'high_precision' | 'high_recall' | 'max_f1' | 'youden_j' | string;
}

function buildImageQueryParams(options?: DetectImageOptions): Record<string, string | number> {
  const params: Record<string, string | number> = {};
  if (options?.threshold !== undefined) params.threshold = options.threshold;
  if (options?.profile) params.profile = options.profile;
  return params;
}

/**
 * Fetch available calibrated threshold operating profiles from the backend.
 */
export async function getThresholdProfiles(): Promise<ThresholdProfilesResponse> {
  const response = await imageApiClient.get<ThresholdProfilesResponse>(
    '/api/detect/image/profiles'
  );
  return response.data;
}

/** Model and device currently loaded by the image service. */
export async function getImageServiceInfo(): Promise<ImageServiceInfo> {
  const response = await imageApiClient.get<ImageServiceInfo>('/api/detect/image/health', {
    timeout: 30000,
  });
  return response.data;
}

/**
 * Turn the service's batch answer into the gallery's shape. The service lists scored
 * images in input order without an index, so the index is the next position that is
 * not reported as an error.
 */
export function normaliseBatchResponse(
  raw: RawBatchImageDetectionResponse
): BatchImageDetectionResponse {
  const failed = new Set(raw.errors.map((e) => e.index));
  const positions = Array.from({ length: raw.summary.total_submitted }, (_, i) => i).filter(
    (i) => !failed.has(i)
  );
  return {
    batch_size: raw.summary.total_submitted,
    successful_count: raw.summary.successful_count,
    failed_count: raw.summary.failed_count,
    results: raw.results.map((item, i) => ({ ...item, index: positions[i] })),
    errors: raw.errors.map(({ message, ...e }) => ({ ...e, error_message: message })),
    total_latency_ms: raw.batch_latency_ms,
    avg_latency_ms: raw.avg_latency_per_image_ms,
    throughput_fps:
      raw.batch_latency_ms > 0
        ? (raw.summary.successful_count * 1000) / raw.batch_latency_ms
        : 0,
    device: raw.device,
    request_id: raw.batch_id,
  };
}

/** Readable message for a failed image request. */
export function describeImageError(err: unknown): string {
  if (!axios.isAxiosError(err)) {
    return 'An unexpected error occurred while analysing the image.';
  }
  if (!err.response) {
    return (
      `The image service at ${IMAGE_SERVICE_URL} did not answer (${err.message}). ` +
      'No result is available. Start the service and try again.'
    );
  }
  const detail = err.response.data?.detail;
  const message = typeof detail === 'string' ? detail : detail?.message;
  return message || `The image service answered with error ${err.response.status}.`;
}

/**
 * Analyze a single image file via multipart form-data upload.
 * Supports calibrated threshold profiles and custom decision boundaries.
 */
export async function detectImage(
  file: File,
  options?: DetectImageOptions
): Promise<ImageDetectionResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  const params = buildImageQueryParams(options);

  const response = await imageApiClient.post<ImageDetectionResponse>(
    '/api/detect/image',
    formData,
    {
      params,
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      timeout: 30000,
    }
  );
  return response.data;
}

/**
 * Analyze a Base64-encoded image string or RFC 2397 Data URI.
 * Supports calibrated threshold profiles and custom decision boundaries.
 */
export async function detectImageBase64(
  imageBase64: string,
  filename: string = 'upload.png',
  options?: DetectImageOptions
): Promise<ImageDetectionResponse> {
  const params = buildImageQueryParams(options);

  const response = await imageApiClient.post<ImageDetectionResponse>(
    '/api/detect/image/base64',
    {
      image_data: imageBase64,
      filename,
    },
    {
      params,
      headers: {
        'Content-Type': 'application/json',
      },
      timeout: 30000,
    }
  );
  return response.data;
}

/**
 * Analyze multiple image files concurrently via batched tensor inference.
 */
export async function detectImageBatch(
  files: File[],
  options?: DetectImageOptions
): Promise<BatchImageDetectionResponse> {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file, file.name);
  }

  const params = buildImageQueryParams(options);

  const response = await imageApiClient.post<RawBatchImageDetectionResponse>(
    '/api/detect/image/batch',
    formData,
    {
      params,
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      timeout: 180000,
    }
  );
  return normaliseBatchResponse(response.data);
}

// --------------------------------------------------------------------------
// Audio Detection (Team Lead: Dev Khandelwal - Sprint 2 & Sprint 3)
// --------------------------------------------------------------------------

/** Fetch available AASIST-L calibrated audio threshold profiles. */
export async function getAudioThresholdProfiles(): Promise<AudioThresholdProfilesResponse> {
  const response = await apiClient.get<AudioThresholdProfilesResponse>(
    '/v1/detect/audio/thresholds',
    { timeout: 15000 }
  );
  return response.data;
}

/** Check live AASIST-L readiness and active decision threshold via the API Gateway. */
export async function getAudioServiceInfo(): Promise<AudioServiceInfo> {
  const response = await apiClient.get<AudioServiceInfo>('/v1/detect/audio/health', {
    timeout: 15000,
  });
  return response.data;
}

/** Synchronously analyze an uploaded audio file with the chosen threshold profile. */
export async function detectAudioDirect(
  file: File,
  thresholdMode: AudioThresholdMode = 'balanced'
): Promise<AudioDetectionResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  const response = await apiClient.post<AudioDetectionResponse>(
    '/v1/detect/audio/direct',
    formData,
    {
      params: { threshold_mode: thresholdMode },
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      timeout: 60000,
    }
  );
  return response.data;
}

/** Fetch status and parsed detection result for an async queued job. */
export async function getJobStatus(jobId: string): Promise<AudioJobStatusResponse> {
  const response = await apiClient.get<AudioJobStatusResponse>(`/v1/jobs/${jobId}`, {
    timeout: 15000,
  });
  return response.data;
}

/** Readable message for a failed audio detection request. */
export function describeAudioError(err: unknown): string {
  if (!axios.isAxiosError(err)) {
    return 'An unexpected error occurred while analyzing the audio.';
  }
  if (!err.response) {
    return (
      `The audio gateway at ${API_URL} did not answer (${err.message}). ` +
      'No prediction is available. Start the API Gateway and audio-service and try again.'
    );
  }
  const detail = err.response.data?.detail || err.response.data?.error;
  if (typeof detail === 'string') {
    return detail;
  }
  return `The audio detection service returned HTTP ${err.response.status}.`;
}
