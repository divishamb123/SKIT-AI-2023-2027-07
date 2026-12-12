import { describe, expect, it } from 'vitest';
import { evaluatePasswordRules } from '@/components/auth/PasswordRequirements';
import { validateEmail, validateName, validatePasswordMatch } from '@/lib/validation';

describe('login and registration rules', () => {
  it.each([
    ['', 0, 'Too Weak'],
    ['abc', 1, 'Weak'],
    ['Abcdefgh', 3, 'Moderate'],
    ['Abcdefg1', 4, 'Strong'],
    ['Password@123', 5, 'Very Strong'],
  ])('scores the password "%s" as %i', (password, score, label) => {
    const result = evaluatePasswordRules(password);
    expect(result.score).toBe(score);
    expect(result.strengthLabel).toBe(label);
    expect(result.isSatisfied).toBe(score === 5);
  });

  it.each(['', 'invalid-email', 'divisha@'])('rejects the email "%s"', (email) => {
    expect(validateEmail(email)).not.toBeNull();
  });

  it.each(['divisha@skit.ac.in', 'student.ai@example.com'])('accepts the email "%s"', (email) => {
    expect(validateEmail(email)).toBeNull();
  });

  it('checks names', () => {
    expect(validateName('')).not.toBeNull();
    expect(validateName('A')).not.toBeNull();
    expect(validateName('Name123')).not.toBeNull();
    expect(validateName('Divisha Manak Bohra')).toBeNull();
  });

  it('requires both passwords to match', () => {
    expect(validatePasswordMatch('Password@123', 'Password@321')).not.toBeNull();
    expect(validatePasswordMatch('Password@123', '')).not.toBeNull();
    expect(validatePasswordMatch('Password@123', 'Password@123')).toBeNull();
  });
});
