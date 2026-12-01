// Typed client for the model registry route (GET /api/models): every registered model version and how it scored.
import { request } from './api';

export interface ModelMetrics {
  pr_auc: number | null; roc_auc: number | null; f1: number | null;
  precision: number | null; recall: number | null; brier: number | null;
}
export interface ModelVersion {
  version: string; label: string | null; feature_set: string | null; active: boolean;
  scope: string | null; train_years: string | null; test_rows: number | null;
  metrics: ModelMetrics | null;
  /** The active model's scores on this version's own test rows (shape `{ same: metrics }`, or the metrics directly). */
  baseline_same_rows: { same?: ModelMetrics | null } | ModelMetrics | null;
  group_share: Record<string, number> | null;
  top_features: [string, number][] | null;
  /** Typical uncertainty range width on the test fires, as a probability. */
  band: { median: number | null; mean: number | null } | null;
  notes: string[] | null;
}
export interface ModelsResponse { active: string | null; models: ModelVersion[] }

/** The current model's metrics on the same rows, whichever of the two shapes the server sends. */
export function baselineMetrics(m: ModelVersion): ModelMetrics | null {
  const b = m.baseline_same_rows;
  if (!b) return null;
  if ('same' in b) return b.same ?? null;
  return 'pr_auc' in b ? b : null;
}

export const modelsApi = {
  list: () => request<ModelsResponse>('/api/models'),
};
