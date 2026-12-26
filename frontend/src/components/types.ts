export interface DetectionVerdict {
  isAI: boolean;
  confidence: number;
  label: string;
  modelVersion?: string;
  aiProbability?: number;
  threshold?: number;
}
