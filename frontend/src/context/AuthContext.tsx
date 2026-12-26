'use client';

import React, { createContext, useContext, useEffect, useState } from 'react';
import {
  describeAuthError,
  fetchCurrentUser,
  loginUser,
  logoutUser,
  registerUser,
  User,
} from '@/lib/auth';

export type { User } from '@/lib/auth';

type AuthResult = { success: boolean; error?: string };

interface AuthContextType {
  user: User | null;
  isAuthenticated: boolean;
  login: (email: string, password: string) => Promise<AuthResult>;
  register: (name: string, email: string, password: string) => Promise<AuthResult>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

// Written by the earlier demo sign-in, which kept passwords as plain text in the browser
const OLD_DEMO_KEYS = ['aiforensics_user', 'aiforensics_token', 'aiforensics_registered_users'];

/**
 * Sign-in state of the current visitor. The session lives in cookies that page scripts
 * cannot read, so the backend is asked who is signed in and nothing is stored here.
 */
export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);

  useEffect(() => {
    let active = true;
    try {
      OLD_DEMO_KEYS.forEach((key) => localStorage.removeItem(key));
    } catch {
      // Storage is blocked, so there is nothing to clear
    }
    fetchCurrentUser()
      .then((current) => {
        if (active) setUser(current);
      })
      .catch(() => {
        // Not signed in, or the backend is not running
      });
    return () => {
      active = false;
    };
  }, []);

  const login = async (email: string, password: string): Promise<AuthResult> => {
    try {
      await loginUser(email, password);
      setUser(await fetchCurrentUser());
      return { success: true };
    } catch (err: unknown) {
      return { success: false, error: describeAuthError(err) };
    }
  };

  const register = async (name: string, email: string, password: string): Promise<AuthResult> => {
    try {
      await registerUser(name, email, password);
    } catch (err: unknown) {
      return { success: false, error: describeAuthError(err) };
    }
    return login(email, password);
  };

  const logout = async () => {
    try {
      await logoutUser();
      setUser(null);
    } catch {
      // The session cookie can only be removed by the backend, so stay signed in
    }
  };

  return (
    <AuthContext.Provider value={{ user, isAuthenticated: user !== null, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextType {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}
