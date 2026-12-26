import axios from 'axios';
import { apiClient } from './api';

export interface User {
  id: string;
  name: string;
  email: string;
  role: string;
}

const normaliseEmail = (email: string) => email.trim().toLowerCase();

export async function registerUser(name: string, email: string, password: string): Promise<void> {
  await apiClient.post('/v1/auth/register', {
    name: name.trim(),
    email: normaliseEmail(email),
    password,
  });
}

/** Sign in. The backend answers with session cookies, not with a token in the body. */
export async function loginUser(email: string, password: string): Promise<void> {
  await apiClient.post('/v1/auth/login', { email: normaliseEmail(email), password });
}

export async function logoutUser(): Promise<void> {
  await apiClient.post('/v1/auth/logout');
}

/** The signed-in user. Rejects with status 401 when nobody is signed in. */
export async function fetchCurrentUser(): Promise<User> {
  const response = await apiClient.get('/v1/auth/me');
  const { sub, name, email, role } = response.data.user;
  return { id: sub, name: name || email, email, role };
}

/** Readable message for a failed sign-in or registration. */
export function describeAuthError(err: unknown): string {
  if (!axios.isAxiosError(err)) {
    return 'An unexpected error occurred. Please try again.';
  }
  if (!err.response) {
    return 'The server did not answer. Start the backend and try again.';
  }
  const { status, data } = err.response;
  if (status === 429) {
    return 'Too many attempts. Please wait a minute and try again.';
  }
  if (status === 503) {
    return 'The sign-in service is not running. Please try again later.';
  }
  if (typeof data?.detail === 'string') {
    return data.detail;
  }
  if (status === 422) {
    return 'The server did not accept these details. Check the email address and password.';
  }
  return `The server answered with error ${status}.`;
}
