import { AlertTriangle, CheckCircle2, RefreshCw, Terminal } from 'lucide-react'

export default function ModelStatusBanner({ modelStatus, backendError, onRefresh }) {
  if (backendError) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-rose-900 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
            <div>
              <h3 className="text-sm font-semibold">Backend Connection Unavailable</h3>
              <p className="mt-0.5 text-sm text-rose-800">{backendError}</p>
            </div>
          </div>
          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 rounded-xl bg-white px-3 py-1.5 text-xs font-semibold text-rose-700 ring-1 ring-rose-200 transition hover:bg-rose-100"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          )}
        </div>
      </div>
    )
  }

  if (!modelStatus) return null

  if (!modelStatus.model_loaded) {
    return (
      <div className="rounded-2xl border border-amber-200 bg-amber-50/90 p-4 text-amber-950 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
            <div className="space-y-1.5">
              <h3 className="text-sm font-bold">
                Fine-Tuned EfficientNet-B0 Weights Not Loaded
              </h3>
              <p className="text-sm text-amber-900">
                FreshVision AI never fabricates predictions using untrained weights. Train the
                model on your produce dataset to enable live inference and Grad-CAM explanations:
              </p>
              <div className="inline-flex items-center gap-2 rounded-lg bg-amber-950 px-3 py-1.5 font-mono text-xs text-amber-100">
                <Terminal className="h-3.5 w-3.5 text-emerald-400" />
                <span>python models/train.py</span>
              </div>
            </div>
          </div>
          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 rounded-xl bg-white px-3 py-1.5 text-xs font-semibold text-amber-900 ring-1 ring-amber-300 transition hover:bg-amber-100"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Recheck Model
            </button>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/80 px-4 py-3 text-emerald-950">
      <div className="flex items-center gap-2.5 text-sm">
        <CheckCircle2 className="h-5 w-5 text-emerald-600" />
        <span className="font-semibold">EfficientNet-B0 Active</span>
        <span className="hidden text-emerald-700 sm:inline">•</span>
        <span className="text-xs font-medium text-emerald-800">
          Device: {(modelStatus.device || 'cpu').toUpperCase()} • Classes:{' '}
          {modelStatus.produce_classes?.length || 0} produce types
        </span>
      </div>
      {modelStatus.training_metrics?.val_freshness_accuracy != null && (
        <span className="rounded-full bg-white px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
          Val Freshness Acc: {modelStatus.training_metrics.val_freshness_accuracy}%
        </span>
      )}
    </div>
  )
}
