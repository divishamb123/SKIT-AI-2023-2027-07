import { describe, it, expect, vi, beforeEach } from 'vitest';
import axios, { InternalAxiosRequestConfig } from 'axios';
import {
  apiClient,
  describeAudioError,
  detectAudioDirect,
  getAudioServiceInfo,
  getAudioThresholdProfiles,
  getJobStatus,
} from '../api';
import {
  AudioDetectionResponse,
  AudioServiceInfo,
  AudioThresholdProfilesResponse,
} from '@/types/audio-detection';

describe('Audio Detection API client (Team Lead: Dev Khandelwal)', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('fetches calibrated audio threshold profiles and EER reference', async () => {
    const mockProfiles: AudioThresholdProfilesResponse = {
      default_mode: 'balanced',
      temperature: 1.5,
      eer_reference: {
        eer_percent: 0.992,
        eer_threshold: 1.7633,
        total_samples: 71237,
        dataset: 'ASVspoof 2019 LA eval',
      },
      profiles: {
        balanced: {
          mode: 'balanced',
          threshold: 1.7633,
          description: 'Balanced EER point',
          target_metric: 'EER = 0.992%',
        },
      },
    };

    const mockGet = vi.spyOn(apiClient, 'get').mockResolvedValueOnce({ data: mockProfiles });
    const res = await getAudioThresholdProfiles();

    expect(mockGet).toHaveBeenCalledWith('/v1/detect/audio/thresholds', { timeout: 15000 });
    expect(res.eer_reference.eer_percent).toBe(0.992);
    expect(res.profiles.balanced.threshold).toBe(1.7633);
  });

  it('fetches live AASIST-L readiness metadata via /v1/detect/audio/health', async () => {
    const mockInfo: AudioServiceInfo = {
      status: 'healthy',
      model_loaded: true,
      device: 'cpu',
      threshold_mode: 'balanced',
      decision_threshold: 1.7633,
    };

    const mockGet = vi.spyOn(apiClient, 'get').mockResolvedValueOnce({ data: mockInfo });
    const info = await getAudioServiceInfo();

    expect(mockGet).toHaveBeenCalledWith('/v1/detect/audio/health', { timeout: 15000 });
    expect(info.model_loaded).toBe(true);
    expect(info.decision_threshold).toBe(1.7633);
  });

  it('uploads audio via detectAudioDirect forwarding requested threshold_mode', async () => {
    const mockRes: AudioDetectionResponse = {
      filename: 'voice_memo.m4a',
      file_size_bytes: 32000,
      model_name: 'AASIST-L',
      verdict: 'AI_GENERATED',
      ai_probability: 0.914,
      confidence_score: 0.914,
      calibrated_verdict: 'spoof',
      calibrated_probability: 0.086,
      confidence_tier: 'high',
      active_mode: 'high_security',
      active_threshold: 2.4,
      raw_score: -1.14,
      processing_time_ms: 42,
      device_used: 'cpu',
      anomaly_flags: ['unnatural_f0_continuity'],
    };

    const mockPost = vi.spyOn(apiClient, 'post').mockResolvedValueOnce({ data: mockRes });
    const file = new File(['fake-m4a'], 'voice_memo.m4a', { type: 'audio/mp4' });
    const result = await detectAudioDirect(file, 'high_security');

    expect(mockPost).toHaveBeenCalledWith(
      '/v1/detect/audio/direct',
      expect.any(FormData),
      expect.objectContaining({
        params: { threshold_mode: 'high_security' },
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 60000,
      })
    );
    expect(result.calibrated_verdict).toBe('spoof');
    expect(result.active_threshold).toBe(2.4);
  });

  it('polls parsed async job status cleanly', async () => {
    const mockGet = vi.spyOn(apiClient, 'get').mockResolvedValueOnce({
      data: {
        id: '11111111-1111-1111-1111-111111111111',
        status: 'completed',
        modality: 'audio',
        file_name: 'sample.wav',
        created_at: '2026-12-13T10:00:00Z',
        result: {
          verdict: 'LIKELY_HUMAN',
          ai_probability: 0.04,
          confidence_score: 0.96,
          model_name: 'AASIST-L',
          processing_time_ms: 21,
          device_used: 'cpu',
        },
        error_message: null,
      },
    });

    const job = await getJobStatus('11111111-1111-1111-1111-111111111111');
    expect(mockGet).toHaveBeenCalledWith('/v1/jobs/11111111-1111-1111-1111-111111111111', {
      timeout: 15000,
    });
    expect(job.result?.model_name).toBe('AASIST-L');
  });

  it('maps degraded HTTP 503 and rate-limit errors cleanly via describeAudioError', () => {
    const error503 = new axios.AxiosError(
      'Service Unavailable',
      'ERR_BAD_RESPONSE',
      undefined,
      undefined,
      {
        status: 503,
        statusText: 'Service Unavailable',
        data: { detail: 'AASIST-L pretrained weights are not mounted.' },
        headers: {},
        config: { headers: {} } as unknown as InternalAxiosRequestConfig,
      }
    );
    expect(describeAudioError(error503)).toBe('AASIST-L pretrained weights are not mounted.');
  });
});
