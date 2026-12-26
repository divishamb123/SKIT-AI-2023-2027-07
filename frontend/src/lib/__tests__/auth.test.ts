import { afterEach, describe, expect, it, vi } from 'vitest';
import { AxiosError, AxiosHeaders, InternalAxiosRequestConfig } from 'axios';
import { apiClient } from '../api';
import { describeAuthError, fetchCurrentUser, loginUser, registerUser } from '../auth';

const originalAdapter = apiClient.defaults.adapter;

/** Fake backend: answers each request with [status, body] and records it. */
function backend(answer: (url: string, calls: string[]) => [number, unknown]) {
  const calls: string[] = [];
  const bodies: unknown[] = [];
  apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
    calls.push(config.url ?? '');
    bodies.push(config.data ? JSON.parse(config.data) : undefined);
    await new Promise((resolve) => setTimeout(resolve, 5));
    const [status, data] = answer(config.url ?? '', calls);
    const response = { status, data, statusText: '', headers: new AxiosHeaders(), config };
    if (status >= 400) {
      throw new AxiosError(`status ${status}`, undefined, config, undefined, response);
    }
    return response;
  };
  return { calls, bodies };
}

const me = { user: { sub: 'u1', name: 'Test User', email: 'test@example.com', role: 'user' } };

afterEach(() => {
  apiClient.defaults.adapter = originalAdapter;
  vi.restoreAllMocks();
});

describe('sign-in client', () => {
  it('sends cookies with every gateway request', () => {
    expect(apiClient.defaults.withCredentials).toBe(true);
  });

  it('sends a trimmed name and a lower-case email', async () => {
    const { calls, bodies } = backend(() => [200, {}]);
    await registerUser('  Test User ', ' Test@Example.com ', 'long-enough-1');
    await loginUser('Test@Example.com', 'long-enough-1');
    expect(calls).toEqual(['/v1/auth/register', '/v1/auth/login']);
    expect(bodies).toEqual([
      { name: 'Test User', email: 'test@example.com', password: 'long-enough-1' },
      { email: 'test@example.com', password: 'long-enough-1' },
    ]);
  });

  it('reads the signed-in user, using the email when an older session has no name', async () => {
    backend(() => [200, me]);
    expect(await fetchCurrentUser()).toEqual({
      id: 'u1',
      name: 'Test User',
      email: 'test@example.com',
      role: 'user',
    });
    backend(() => [200, { user: { ...me.user, name: undefined } }]);
    expect((await fetchCurrentUser()).name).toBe('test@example.com');
  });

  it('renews an expired session once for several failed requests', async () => {
    const { calls } = backend((url, seen) => {
      if (url === '/v1/auth/refresh') return [200, {}];
      return seen.includes('/v1/auth/refresh') ? [200, me] : [401, { detail: 'Token has expired' }];
    });
    await Promise.all([fetchCurrentUser(), fetchCurrentUser()]);
    expect(calls.filter((url) => url === '/v1/auth/refresh')).toHaveLength(1);
  });

  it('gives up when the session cannot be renewed', async () => {
    const { calls } = backend(() => [401, { detail: 'Not authenticated' }]);
    await expect(fetchCurrentUser()).rejects.toMatchObject({ response: { status: 401 } });
    expect(calls).toEqual(['/v1/auth/me', '/v1/auth/refresh']);
  });

  it('does not try to renew the session after a wrong password', async () => {
    const { calls } = backend(() => [401, { detail: 'Incorrect email or password' }]);
    const error = await loginUser('test@example.com', 'wrong').catch((err: unknown) => err);
    expect(calls).toEqual(['/v1/auth/login']);
    expect(describeAuthError(error)).toBe('Incorrect email or password');
  });

  it('says so when the backend is not running', () => {
    expect(describeAuthError(new AxiosError('Network Error'))).toContain('did not answer');
    expect(describeAuthError(new Error('x'))).toContain('unexpected');
  });
});
