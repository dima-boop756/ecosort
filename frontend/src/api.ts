import { useCallback, useEffect, useState } from 'react'

export const classIds = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash'] as const
export type ClassId = typeof classIds[number]
export type Split = 'train' | 'validation' | 'test'
export type ModelId = 'dummy' | 'knn' | 'svm'
export type Status = 'pending' | 'confirmed' | 'corrected'

export interface PhotoScore { class_id: ClassId; score: number }
export interface RecordItem {
  id: string; created_at: string; filename: string; predicted: ClassId; score: number
  alternatives: PhotoScore[]; processing_ms: number; model_version: string; status: Status
  corrected_class: ClassId | null; needs_review: boolean; threshold: number; image: string
}
export interface HistoryData { items: RecordItem[]; total: number; limit: number; offset: number }
export interface DatasetSample { class_id: ClassId; path: string; image: string; split: Split; demo: boolean }
export interface Dataset {
  source: string; license: string; archive_sha256: string; seed: number; original: number; retained: number
  corrupt: number; class_ratio: number; splits: Record<Split, number>; group_overlap: number
  groups: number; related_groups: number; max_group_size: number; split_group_counts: Record<Split, number>
  duplicates: { exact_sets: number; exact_removed: number; conflicting_removed: number; near_pairs: number; cross_label_pairs: number; phash_distance: number }
  classes: ({ id: ClassId; original: number; retained: number } & Record<Split, number>)[]
  gallery: DatasetSample[]
}
export interface ScorePair { accuracy: number; macro_f1: number }
export interface Experiment extends ScorePair {
  id: string; stage: 'baseline' | 'features' | 'parameters' | 'weights'; model: ModelId
  features: string[]; params: Record<string, string | number | null>
}
export interface ExperimentData { runs: Experiment[]; feature_names: Record<string, { label: string; dimensions: number }> }
export interface ModelStat {
  id: ModelId; name: string; params: Experiment['params']; features: string[]; validation: ScorePair
  test: ScorePair & { top3_accuracy: number }; matrix: number[][]
  classes: { class_id: ClassId; precision: number; recall: number; f1: number; support: number }[]
}
export interface Threshold { threshold: number; coverage: number; accepted: number; accuracy: number | null }
export interface Metrics {
  classes: ClassId[]; models: ModelStat[]; selected: ModelId; model_version: string; threshold: Threshold
  threshold_curve: Threshold[]; seed: number; weights_comparison: Experiment[]; test_size: number; validation_size: number
}
export interface FailedPrediction {
  path: string; actual: ClassId; predicted: ClassId; score: number; split: 'test' | 'validation'
  image: string; reason: string
}
export interface RobustExample {
  kind: 'background' | 'multiple'; classes: ClassId[]; paths: string[]; sources: string[]
  before: ClassId[]; before_scores: number[]; image: string; prediction: ClassId; score: number
  hit: boolean; mask_area: number | null
}
export interface Errors {
  errors: FailedPrediction[]
  robustness: {
    examples: RobustExample[]
    summary: {
      background_count: number; background_original_correct: number; background_changed_correct: number
      background_changed_predictions: number; multiple_count: number; multiple_hits: number
    }
  }
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new Error('Не удалось связаться с сервером. Проверьте подключение и попробуйте снова.')
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : null
    throw new Error(detail || (response.status >= 500 ? 'Сервис временно недоступен.' : 'Не удалось выполнить запрос. Проверьте введённые данные.'))
  }
  if (response.status === 204) return undefined as T
  return response.json()
}

export function useApi<T>(url: string) {
  const [revision, setRevision] = useState(0)
  const [state, setState] = useState<{ key: string; revision: number; data?: T; error?: string }>()
  useEffect(() => {
    const controller = new AbortController()
    request<T>(url, { signal: controller.signal }).then(
      (data) => setState({ key: url, revision, data }),
      (error: Error) => {
        if (!controller.signal.aborted) setState({ key: url, revision, error: error.message })
      },
    )
    return () => controller.abort()
  }, [url, revision])
  const retry = useCallback(() => setRevision((current) => current + 1), [])
  const current = state?.key === url && state.revision === revision ? state : undefined
  return { data: current?.data, error: current?.error, loading: !current, retry }
}

export function review(id: string, status: Status, classId?: ClassId) {
  return request<RecordItem>(`/api/history/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status, class_id: classId }),
  })
}

export function percent(value: number, digits = 1) {
  return new Intl.NumberFormat('ru-RU', { style: 'percent', maximumFractionDigits: digits }).format(value)
}

export const number = new Intl.NumberFormat('ru-RU')

export function readableError(error: unknown) {
  return error instanceof Error ? error.message : 'Не удалось выполнить операцию.'
}
