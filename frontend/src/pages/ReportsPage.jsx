import { Download, Eye, FileSpreadsheet, FileText } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import InspectionDetailModal from '../components/InspectionDetailModal'
import StatusBadge from '../components/StatusBadge'
import {
  downloadFileFromApi,
  getCsvReportUrl,
  getHistory,
  getPdfReportUrl,
  resolveMediaUrl,
} from '../services/api'

export default function ReportsPage() {
  const [items, setItems] = useState([])
  const [statusFilter, setStatusFilter] = useState('All')
  const [loading, setLoading] = useState(true)
  const [downloadingCsv, setDownloadingCsv] = useState(false)
  const [downloadingPdfId, setDownloadingPdfId] = useState(null)
  const [error, setError] = useState(null)
  const [selectedInspection, setSelectedInspection] = useState(null)

  const loadRecords = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await getHistory({ status: statusFilter, limit: 200 })
      setItems(res.items || [])
    } catch (err) {
      setError(err.message || 'Failed to load inspection records for reports.')
    } finally {
      setLoading(false)
    }
  }, [statusFilter])

  useEffect(() => {
    loadRecords()
  }, [loadRecords])

  const handleDownloadCsv = async () => {
    setDownloadingCsv(true)
    setError(null)
    try {
      await downloadFileFromApi(
        getCsvReportUrl({ status: statusFilter }),
        'freshvision_inspections.csv'
      )
    } catch (err) {
      setError(err.message || 'Failed to download CSV report.')
    } finally {
      setDownloadingCsv(false)
    }
  }

  const handleDownloadPdf = async (id) => {
    setDownloadingPdfId(id)
    setError(null)
    try {
      await downloadFileFromApi(getPdfReportUrl(id), `FreshVision_Report_${id}.pdf`)
    } catch (err) {
      setError(err.message || 'Failed to download PDF report.')
    } finally {
      setDownloadingPdfId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
            Inspection Reports
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Generate individual ReportLab PDF certificates (with Grad-CAM) or export bulk CSV
            inspection logs
          </p>
        </div>

        <button
          type="button"
          disabled={downloadingCsv}
          onClick={handleDownloadCsv}
          className="inline-flex items-center gap-2 rounded-xl bg-forest-900 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-forest-800 disabled:opacity-60"
        >
          <FileSpreadsheet className="h-4 w-4" />
          {downloadingCsv ? 'Exporting CSV...' : 'Download CSV'}
        </button>
      </div>

      {/* Filter & Summary */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-emerald-100 bg-white p-4 shadow-sm">
        <div className="text-sm text-slate-600">
          <strong className="text-slate-900">{items.length}</strong> inspection records ready for
          export
        </div>
        <div className="flex items-center gap-1.5 rounded-xl bg-slate-100 p-1">
          {['All', 'Fresh', 'Rotten'].map((status) => (
            <button
              key={status}
              type="button"
              onClick={() => setStatusFilter(status)}
              className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
                statusFilter === status
                  ? 'bg-forest-900 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {status}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {/* Report Cards */}
      <div className="rounded-2xl border border-emerald-100 bg-white shadow-sm overflow-hidden">
        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">Loading report list...</div>
        ) : items.length === 0 ? (
          <div className="p-12 text-center text-sm text-slate-500">
            No inspections available yet. Analyze an image first to generate PDF and CSV reports.
          </div>
        ) : (
          <div className="divide-y divide-slate-100">
            {items.map((item) => (
              <div
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 transition hover:bg-leaf-50/40"
              >
                <div className="flex items-center gap-4">
                  <img
                    src={resolveMediaUrl(item.image_url)}
                    alt={item.product_name}
                    className="h-14 w-14 rounded-xl border border-slate-200 object-cover"
                  />
                  <div>
                    <div className="flex items-center gap-2.5">
                      <span className="font-bold text-slate-900">{item.product_name}</span>
                      <StatusBadge status={item.freshness_status} size="sm" />
                      <span className="font-mono text-xs text-slate-400">{item.id}</span>
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      Confidence: <strong>{Number(item.confidence_score).toFixed(1)}%</strong> •{' '}
                      {item.original_filename} • {new Date(item.created_at).toLocaleString()}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => setSelectedInspection(item)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Preview
                  </button>
                  <button
                    type="button"
                    disabled={downloadingPdfId === item.id}
                    onClick={() => handleDownloadPdf(item.id)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-emerald-700 disabled:opacity-60"
                  >
                    {downloadingPdfId === item.id ? (
                      'Generating...'
                    ) : (
                      <>
                        <FileText className="h-3.5 w-3.5" />
                        Download PDF
                        <Download className="h-3 w-3" />
                      </>
                    )}
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <InspectionDetailModal
        inspection={selectedInspection}
        onClose={() => setSelectedInspection(null)}
      />
    </div>
  )
}
