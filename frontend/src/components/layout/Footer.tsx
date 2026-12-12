import React from 'react';

export function Footer() {
  return (
    <footer className="bg-white border-t border-gray-200 mt-auto">
      <div className="max-w-7xl mx-auto py-6 px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-500 font-medium">
            Results are automated estimates, not proof.
          </span>
        </div>
        <p className="text-center text-xs text-gray-500">
          &copy; {new Date().getFullYear()} AIForensics, a final-year student project.
        </p>
      </div>
    </footer>
  );
}
