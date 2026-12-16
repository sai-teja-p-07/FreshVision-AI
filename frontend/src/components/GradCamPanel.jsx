import { Flame, Loader2, Sparkles } from 'lucide-react'
import { resolveMediaUrl } from '../services/api'

export default function GradCamPanel({
  originalUrl,
  gradcamUrl,
  targetHead = 'freshness',
  onChangeTargetHead,
  loadingHead = false,
}) {
  return (
    <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-slate-900">AI Visual Explanation</h3>
            <p className="text-xs text-slate-500">
              Grad-CAM highlights image regions driving the EfficientNet-B0 decision
            </p>
          </div>
        </div>

        {onChangeTargetHead && (
          <div className="flex items-center gap-1 rounded-xl bg-slate-100 p-1">
            {['freshness', 'produce'].map((head) => (
              <button
                key={head}
                type="button"
                disabled={loadingHead}
                onClick={() => onChangeTargetHead(head)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold capitalize transition ${
                  targetHead === head
                    ? 'bg-forest-900 text-white shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                } disabled:opacity-60`}
              >
                {head} Focus
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="mt-5 grid grid-cols-1 gap-6 md:grid-cols-2">
        {/* Original Image */}
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
          <div className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-2.5">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-600">
              Original Uploaded Image
            </span>
          </div>
          <div className="flex aspect-[4/3] items-center justify-center p-3">
            {originalUrl ? (
              <img
                src={resolveMediaUrl(originalUrl)}
                alt="Original produce inspection"
                className="max-h-full max-w-full rounded-lg object-contain"
              />
            ) : (
              <span className="text-sm text-slate-400">Image unavailable</span>
            )}
          </div>
        </div>

        {/* Grad-CAM Overlay */}
        <div className="overflow-hidden rounded-xl border border-emerald-200 bg-emerald-50/30">
          <div className="flex items-center justify-between border-b border-emerald-200 bg-white px-4 py-2.5">
            <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-800">
              <Flame className="h-3.5 w-3.5 text-orange-500" />
              Grad-CAM Heatmap Overlay
            </span>
            {loadingHead && <Loader2 className="h-4 w-4 animate-spin text-emerald-600" />}
          </div>
          <div className="flex aspect-[4/3] items-center justify-center p-3">
            {gradcamUrl ? (
              <img
                src={resolveMediaUrl(gradcamUrl)}
                alt="Grad-CAM AI explanation heatmap"
                className="max-h-full max-w-full rounded-lg object-contain"
              />
            ) : (
              <span className="text-sm text-slate-400">Grad-CAM unavailable</span>
            )}
          </div>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-slate-50 px-4 py-2.5 text-xs text-slate-600">
        <span>
          Warm colors (red / yellow) indicate regions with high neural activation; cool blue regions
          had minimal influence.
        </span>
        <div className="flex items-center gap-2">
          <span>Low</span>
          <div className="h-2.5 w-28 rounded-full bg-gradient-to-r from-blue-600 via-emerald-400 via-yellow-400 to-red-600" />
          <span>High</span>
        </div>
      </div>
    </div>
  )
}
