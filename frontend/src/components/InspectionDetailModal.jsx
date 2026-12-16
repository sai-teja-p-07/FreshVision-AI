import { Download, X } from 'lucide-react'
import { useState } from 'react'
import { downloadFileFromApi, getPdfReportUrl } from '../services/api'
import GradCamPanel from './GradCamPanel'
import StatusBadge from './StatusBadge'

export default function InspectionDetailModal({ inspection, onClose }) {
  const [downloading, setDownloading] = useState(false)
  const [error, setError] = useState(null)

  if (!inspection) return null

  const handleDownloadPdf = async () => {
    setDownloading(true)
    setError(null)
    try {
      await downloadFileFromApi(
        getPdfReportUrl(inspection.id),
        `FreshVision_Report_${inspection.id}.pdf`
      )
    } catch (err) {
      setError(err.message || 'Unable to download PDF report.')
    } finally {
      setDownloading(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-slate-900/60 p-4 backdrop-blur-sm">
      <div className="my-8 w-full max-w-4xl rounded-2xl bg-white shadow-2xl ring-1 ring-slate-200">
        <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
          <div>
            <div className="flex items-center gap-3">
              <h2 className="text-xl font-bold text-slate-900">
                Inspection {inspection.id}
              </h2>
              <StatusBadge status={inspection.freshness_status} size="sm" />
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              {inspection.original_filename} •{' '}
              {new Date(inspection.created_at).toLocaleString()}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl p-2 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
            aria-label="Close modal"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-6 p-6">
          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
              {error}
            </div>
          )}

          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl bg-leaf-50 p-3.5 ring-1 ring-emerald-100">
              <p className="text-xs font-medium text-slate-500">Product</p>
              <p className="mt-1 text-lg font-bold text-slate-900">{inspection.product_name}</p>
            </div>
            <div className="rounded-xl bg-leaf-50 p-3.5 ring-1 ring-emerald-100">
              <p className="text-xs font-medium text-slate-500">Freshness</p>
              <p className="mt-1 text-lg font-bold text-slate-900">
                {inspection.freshness_status}
              </p>
            </div>
            <div className="rounded-xl bg-leaf-50 p-3.5 ring-1 ring-emerald-100">
              <p className="text-xs font-medium text-slate-500">Confidence</p>
              <p className="mt-1 text-lg font-bold text-emerald-700">
                {Number(inspection.confidence_score).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-xl bg-leaf-50 p-3.5 ring-1 ring-emerald-100">
              <p className="text-xs font-medium text-slate-500">Product Conf.</p>
              <p className="mt-1 text-lg font-bold text-slate-900">
                {Number(inspection.product_confidence).toFixed(1)}%
              </p>
            </div>
          </div>

          <GradCamPanel
            originalUrl={inspection.image_url}
            gradcamUrl={inspection.gradcam_url}
          />
        </div>

        <div className="flex items-center justify-end gap-3 border-t border-slate-100 px-6 py-4">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50"
          >
            Close
          </button>
          <button
            type="button"
            disabled={downloading}
            onClick={handleDownloadPdf}
            className="inline-flex items-center gap-2 rounded-xl bg-forest-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-forest-800 disabled:opacity-60"
          >
            <Download className="h-4 w-4" />
            {downloading ? 'Generating PDF...' : 'Download PDF Report'}
          </button>
        </div>
      </div>
    </div>
  )
}
