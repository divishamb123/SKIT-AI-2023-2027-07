import React from 'react';
import Link from 'next/link';
import { Button } from '@/components/ui/Button';

export default function HomePage() {
  return (
    <div className="bg-white">
      <div className="max-w-7xl mx-auto py-16 px-4 sm:py-24 sm:px-6 lg:px-8">
        <div className="text-center">
          <h1 className="text-4xl font-extrabold text-gray-900 sm:text-5xl sm:tracking-tight lg:text-6xl">
            Detect AI-Generated Content
          </h1>
          <p className="max-w-xl mt-5 mx-auto text-xl text-gray-500">
            Estimates whether a text, an image or a voice recording was made by AI. Results can be wrong and are not proof.
          </p>
          <div className="mt-8 flex justify-center gap-4">
            <Link href="/dashboard">
              <Button variant="primary" className="text-lg px-8 py-3">
                Go to Dashboard
              </Button>
            </Link>
            <Link href="/register">
              <Button variant="outline" className="text-lg px-8 py-3">
                Create Account
              </Button>
            </Link>
          </div>
        </div>
      </div>
      
      <div className="bg-gray-50 py-16">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8 text-center">
            <Link href="/text-detection" className="block hover:shadow-md transition-shadow">
              <div className="bg-white p-6 rounded-lg shadow-sm h-full">
                <div className="text-blue-500 text-4xl mb-4">📝</div>
                <h3 className="text-lg font-medium text-gray-900 mb-2">Text Analysis</h3>
                <p className="text-gray-500">Scores English text with a model trained on GPT, Llama, Mistral and other generators up to 2023.</p>
              </div>
            </Link>
            <Link href="/image-detection" className="block hover:shadow-md transition-shadow">
              <div className="bg-white p-6 rounded-lg shadow-sm h-full border-2 border-blue-500/20">
                <div className="text-blue-500 text-4xl mb-4">🖼️</div>
                <h3 className="text-lg font-medium text-gray-900 mb-2">Image Analysis</h3>
                <p className="text-gray-500">Scores images for signs of GAN or diffusion generation with two published detectors.</p>
              </div>
            </Link>
            <Link href="/audio-detection" className="block hover:shadow-md transition-shadow">
              <div className="bg-white p-6 rounded-lg shadow-sm h-full">
                <div className="text-blue-500 text-4xl mb-4">🎙️</div>
                <h3 className="text-lg font-medium text-gray-900 mb-2">Audio Analysis</h3>
                <p className="text-gray-500">Scores voice recordings with the published AASIST-L model. Often wrong on everyday recordings.</p>
              </div>
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
