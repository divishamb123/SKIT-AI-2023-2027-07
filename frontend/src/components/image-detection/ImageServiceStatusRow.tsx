'use client';

import React, { useEffect, useState } from 'react';
import { describeImageError, getImageServiceInfo } from '@/lib/api';

type State = { status: 'checking' | 'ready' | 'down'; text: string };

const DOT_COLOUR: Record<State['status'], string> = {
  checking: 'bg-gray-300',
  ready: 'bg-green-500',
  down: 'bg-red-500',
};

/** Health page row that asks the image service for its status when the page opens. */
export function ImageServiceStatusRow() {
  const [state, setState] = useState<State>({ status: 'checking', text: 'Checking…' });

  useEffect(() => {
    let active = true;
    getImageServiceInfo()
      .then((info) => {
        if (active) {
          setState({ status: 'ready', text: `Ready on ${info.device}: ${info.model_version}` });
        }
      })
      .catch((err: unknown) => {
        if (active) setState({ status: 'down', text: describeImageError(err) });
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="flex items-center justify-between gap-6 py-3 border-b border-gray-200">
      <div className="flex items-center shrink-0">
        <div className={`h-2.5 w-2.5 rounded-full mr-2 ${DOT_COLOUR[state.status]}`}></div>
        <span className="text-sm font-medium text-gray-900">Image Model Microservice</span>
      </div>
      <span className="text-sm text-gray-500 text-right" role="status">
        {state.text}
      </span>
    </div>
  );
}
