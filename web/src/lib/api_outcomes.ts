// Typed client for the track-record routes (app/routes_outcomes.py): live outcomes, labelled export, job status.
import { request } from './api';

export interface ScoreBlock {
  n: number; n_large: number; expected_large: number; brier: number | null; roc_auc: number | null;
  pr_auc: number | null; base_rate: number | null; flagged: number; precision: number | null; recall: number | null;
}
export interface CalibrationBin { lo: number; hi: number; n: number; p_mean: number; observed: number }
export interface OutcomesSummary {
  model: {
    version: string; family: string | null; source: string | null; train_years: string | null;
    calibration_years: string | null; threshold: number; features: string[]; target: string;
    test_metrics: Record<string, number | null>;
  };
  live: boolean;
  resolved: ScoreBlock & {
    calibration: CalibrationBin[];
    by_month: (ScoreBlock & { month: string })[];
    by_version: (ScoreBlock & { version: string })[];
    reasons?: Record<string, number>;
  };
  pending: number;
  tracked: number;
  drift: { available: boolean; reason?: string; n?: number; share_outside?: number | null;
    by_input?: { input: string; share: number; n: number }[]; reference?: string };
  limits: string[];
}
export interface JobStatus { name: string; interval_s: number; last_run_ms: number | null; ok: boolean | null; message: string }

export const EXPORT_CSV_URL = '/api/outcomes/export.csv';

export const outcomesApi = {
  summary: () => request<OutcomesSummary>('/api/outcomes/summary'),
  jobs: () => request<JobStatus[]>('/api/jobs/status'),
};
