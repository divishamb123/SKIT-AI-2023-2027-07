'use client';

import React, { useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { AuthCard } from '@/components/auth/AuthCard';
import { Input } from '@/components/ui/Input';
import { Button } from '@/components/ui/Button';
import { FormAlert } from '@/components/ui/FormAlert';
import { useIsClient } from '@/lib/useIsClient';
import { validateEmail } from '@/lib/validation';
import { useAuth } from '@/context/AuthContext';

export default function LoginPage() {
  const router = useRouter();
  const { login, isAuthenticated, user } = useAuth();
  const isClient = useIsClient();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');

  // Field validation error states
  const [emailError, setEmailError] = useState<string | null>(null);
  const [passwordError, setPasswordError] = useState<string | null>(null);

  // Form level states
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [formSuccess, setFormSuccess] = useState<string | null>(null);

  const handleBlurEmail = () => {
    if (email) {
      setEmailError(validateEmail(email));
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    setFormSuccess(null);

    // Validate inputs
    const eErr = validateEmail(email);
    const pErr = !password ? 'Password is required to sign in.' : null;

    setEmailError(eErr);
    setPasswordError(pErr);

    if (eErr || pErr) {
      return;
    }

    setIsSubmitting(true);

    try {
      const result = await login(email, password);
      if (!result.success) {
        setFormError(result.error || 'Authentication failed. Please verify credentials.');
        setIsSubmitting(false);
      } else {
        setFormSuccess('Authentication successful! Opening the dashboard...');
        setTimeout(() => {
          router.push('/dashboard');
        }, 800);
      }
    } catch {
      setFormError('An unexpected network error occurred. Please try again.');
      setIsSubmitting(false);
    }
  };

  return (
    <div className="flex-1 flex items-center justify-center py-12 px-4 sm:px-6 lg:px-8 bg-gradient-to-b from-gray-50 to-gray-100">
      <AuthCard
        title="Sign in to your account"
        subtitle="Detects AI-generated text, images and audio"
        badge="Student project"
        footer={
          <p>
            Don&apos;t have an account yet?{' '}
            <Link
              href="/register"
              className="font-semibold text-blue-600 hover:text-blue-500 hover:underline transition-colors"
            >
              Create an account
            </Link>
          </p>
        }
      >
        {/* If already authenticated notice */}
        {isClient && isAuthenticated && user && !formSuccess && (
          <div className="mb-6 p-3 bg-blue-50 border border-blue-200 rounded-lg text-xs text-blue-800 flex items-center justify-between">
            <div>
              <p className="font-semibold">Currently signed in as:</p>
              <p className="text-gray-700">{user.name} ({user.email})</p>
            </div>
            <Link
              href="/dashboard"
              className="px-2.5 py-1 bg-blue-600 text-white rounded font-medium hover:bg-blue-700 transition-colors"
            >
              Go to Dashboard
            </Link>
          </div>
        )}

        {/* Form Alerts */}
        {formError && (
          <FormAlert
            type="error"
            message={formError}
            className="mb-6"
            onDismiss={() => setFormError(null)}
          />
        )}

        {formSuccess && (
          <FormAlert
            type="success"
            message={formSuccess}
            className="mb-6"
          />
        )}

        <form onSubmit={handleSubmit} className="space-y-5" noValidate>
          <Input
            id="login-email"
            name="email"
            type="email"
            label="Email address"
            placeholder="e.g., analyst@aiforensics.io"
            value={email}
            onChange={(e) => {
              setEmail(e.target.value);
              if (emailError) setEmailError(null);
            }}
            onBlur={handleBlurEmail}
            error={emailError || undefined}
            required
            disabled={isSubmitting}
            autoComplete="email"
            leftIcon={
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z" />
                <polyline points="22,6 12,13 2,6" />
              </svg>
            }
          />

          <div>
            <Input
              id="login-password"
              name="password"
              type="password"
              label="Password"
              placeholder="••••••••"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (passwordError) setPasswordError(null);
              }}
              error={passwordError || undefined}
              required
              showPasswordToggle
              disabled={isSubmitting}
              autoComplete="current-password"
              leftIcon={
                <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="3" y="11" width="18" height="11" rx="2" ry="2" />
                  <path d="M7 11V7a5 5 0 0 1 10 0v4" />
                </svg>
              }
            />

          </div>

          <Button
            type="submit"
            variant="primary"
            size="lg"
            fullWidth
            isLoading={isSubmitting}
          >
            {isSubmitting ? 'Authenticating...' : 'Sign in'}
          </Button>
        </form>
      </AuthCard>
    </div>
  );
}
