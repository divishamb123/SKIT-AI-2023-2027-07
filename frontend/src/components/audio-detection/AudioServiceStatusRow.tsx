'use client';

import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { describeAudioError, getAudioServiceInfo } from '@/lib/api';

type State = { status: 'checking' | 'ready' | 'degraded' | 'down'; text: string };

const DOT_COLOUR: Record<State['status'], string> = {
  checking: 'bg-gray-300',
  ready: 'bg-green-500',
  degraded: 'bg-amber-500',
  down: 'bg-red-500',
};

/** Health page row that queries the AASIST-L audio service via the API Gateway. */
export function AudioServiceStatusRow() {
  const [state, setState] = useState<State>({ status: 'checking', text: 'Checking…' });

  useEffect(() => {
    let active = true;
    getAudioServiceInfo()
      .then((info) => {
        if (!active) return;
        if (info.model_loaded) {
          const threshold =
            info.decision_threshold !== undefined ? `τ=${info.decision_threshold}` : 'τ=n/a';
          const mode = info.threshold_mode ? `${info.threshold_mode} (${threshold})` : threshold;
          setState({
            status: 'ready',
            text: `Ready on ${info.device || 'cpu'}: ${mode}`,
          });
        } else {
          setState({
            status: 'degraded',
            text: info.error ? `Degraded: ${info.error}` : 'Degraded (weights not loaded)',
          });
        }
      })
      .catch((err: unknown) => {
        if (!active) return;
        if (
          axios.isAxiosError(err) &&
          err.response?.status === 503 &&
          err.response?.data?.status === 'degraded'
        ) {
          const reason = err.response.data.error;
          setState({
            status: 'degraded',
            text: typeof reason === 'string' ? `Degraded: ${reason}` : describeAudioError(err),
          });
          return;
        }
        setState({ status: 'down', text: describeAudioError(err) });
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="flex items-center justify-between gap-6 py-3 border-b border-gray-200">
      <div className="flex items-center shrink-0">
        <div className={`h-2.5 w-2.5 rounded-full mr-2 ${DOT_COLOUR[state.status]}`}></div>
        <span className="text-sm font-medium text-gray-900">Audio Model Microservice</span>
      </div>
      <span className="text-sm text-gray-500 text-right" role="status">
        {state.text}
      </span>
    </div>
  );
}
