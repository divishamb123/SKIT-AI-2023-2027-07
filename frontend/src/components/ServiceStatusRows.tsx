'use client';

import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { getGatewayHealth, getTextServiceInfo } from '@/lib/api';

const DOT_COLOUR = { checking: 'bg-gray-300', ready: 'bg-green-500', down: 'bg-red-500' };

/** Health page row that asks a service for its state when the page opens. */
function StatusRow({ name, check }: { name: string; check: () => Promise<string> }) {
  const [state, setState] = useState<{ status: keyof typeof DOT_COLOUR; text: string }>({
    status: 'checking',
    text: 'Checking…',
  });

  useEffect(() => {
    let active = true;
    check()
      .then((text) => {
        if (active) setState({ status: 'ready', text });
      })
      .catch((err: unknown) => {
        if (!active) return;
        const data = axios.isAxiosError(err) ? err.response?.data : undefined;
        const reason = data?.error ?? data?.detail;
        setState({
          status: 'down',
          text: typeof reason === 'string' ? reason : 'Not available. The service did not answer.',
        });
      });
    return () => {
      active = false;
    };
  }, [check]);

  return (
    <div className="flex items-center justify-between gap-6 py-3 border-b border-gray-200">
      <div className="flex items-center shrink-0">
        <div className={`h-2.5 w-2.5 rounded-full mr-2 ${DOT_COLOUR[state.status]}`}></div>
        <span className="text-sm font-medium text-gray-900">{name}</span>
      </div>
      <span className="text-sm text-gray-500 text-right" role="status">
        {state.text}
      </span>
    </div>
  );
}

const checkGateway = async () => `Ready (version ${(await getGatewayHealth()).version})`;

const checkText = async () => {
  const info = await getTextServiceInfo();
  return `Ready: ${info.model_version} (threshold ${info.threshold.toFixed(3)})`;
};

export const GatewayStatusRow = () => <StatusRow name="API Backend" check={checkGateway} />;

export const TextServiceStatusRow = () => (
  <StatusRow name="Text Model Microservice" check={checkText} />
);
