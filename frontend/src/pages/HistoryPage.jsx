import { Eye, FileText, Search, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import ConfirmModal from '../components/ConfirmModal'
import InspectionDetailModal from '../components/InspectionDetailModal'
import StatusBadge from '../components/StatusBadge'
import {
  deleteHistory,
  downloadFileFromApi,
  getHistory,
  getPdfReportUrl,
  resolveMediaUrl,
} from '../services/api'

const FILTERS = ['All', 'Fresh', 'Rotten']

export default function HistoryPage() {
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('All')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [selectedInspection, setSelectedInspection] = useState(null)
  const [deleteTarget, setDeleteTarget] = useState(null)
  const [deleting, setDeleting] = useState(false)

  const loadHistory = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await getHistory({ search, status: statusFilter })
      setItems(data.items || [])
      setTotal(data.total || 0)
    } catch (err) {
      setError(err.message || 'Failed to load inspection history.')
    } finally {
      setLoading(false)
    }
  }, [search, statusFilter])

  useEffect(() => {
    const timer = setTimeout(() => {
      loadHistory()
    }, 200)
    return () => clearTimeout(timer)
  }, [loadHistory])

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return
    setDeleting(true)
    try {
      await deleteHistory(deleteTarget.id)
      setDeleteTarget(null)
      await loadHistory()
    } catch (err) {
      setError(err.message || 'Failed to delete inspection record.')
    } finally {
      setDeleting(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
          Inspection History
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Search, filter, inspect Grad-CAM explanations, or manage stored inspection records
        </p>
      </div>

      {/* Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-emerald-100 bg-white p-4 shadow-sm">
        <div className="relative flex-1 min-w-[240px]">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by Inspection ID, product name, or filename..."
            className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2.5 pl-10 pr-4 text-sm text-slate-900 placeholder:text-slate-400 focus:border-emerald-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-emerald-200"
          />
        </div>

        <div className="flex items-center gap-1.5 rounded-xl bg-slate-100 p-1">
          {FILTERS.map((status) => (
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

      {/* Records Table */}
      <div className="rounded-2xl border border-emerald-100 bg-white shadow-sm overflow-hidden">
        <div className="border-b border-slate-100 px-6 py-3.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
          Showing {items.length} of {total} inspections
        </div>

        {loading ? (
          <div className="p-10 text-center text-sm text-slate-500">Loading inspections...</div>
        ) : items.length === 0 ? (
          <div className="p-12 text-center">
            <p className="text-sm font-medium text-slate-600">No matching inspection records.</p>
            <p className="mt-1 text-xs text-slate-400">
              Try adjusting your search query or filter, or run a new detection.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-100 text-left text-sm">
              <thead className="bg-slate-50/70 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-6 py-3.5">Image</th>
                  <th className="px-4 py-3.5">Inspection ID</th>
                  <th className="px-4 py-3.5">Filename</th>
                  <th className="px-4 py-3.5">Product</th>
                  <th className="px-4 py-3.5">Freshness</th>
                  <th className="px-4 py-3.5">Confidence</th>
                  <th className="px-4 py-3.5">Date & Time</th>
                  <th className="px-6 py-3.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((item) => (
                  <tr key={item.id} className="transition hover:bg-leaf-50/40">
                    <td className="px-6 py-3">
                      <img
                        src={resolveMediaUrl(item.image_url)}
                        alt={item.product_name}
                        className="h-12 w-12 rounded-xl border border-slate-200 object-cover"
                      />
                    </td>
                    <td className="px-4 py-3 font-mono text-xs font-semibold text-slate-700">
                      {item.id}
                    </td>
                    <td className="px-4 py-3 max-w-[180px] truncate text-slate-600">
                      {item.original_filename}
                    </td>
                    <td className="px-4 py-3 font-semibold text-slate-900">
                      {item.product_name}
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge status={item.freshness_status} size="sm" />
                    </td>
                    <td className="px-4 py-3 font-semibold text-emerald-700">
                      {Number(item.confidence_score).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-xs text-slate-500 whitespace-nowrap">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-6 py-3 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => setSelectedInspection(item)}
                          className="inline-flex items-center gap-1 rounded-lg bg-emerald-50 px-2.5 py-1.5 text-xs font-semibold text-emerald-700 hover:bg-emerald-100"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          View
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            downloadFileFromApi(
                              getPdfReportUrl(item.id),
                              `FreshVision_Report_${item.id}.pdf`
                            )
                          }
                          className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-emerald-700"
                          title="Download PDF"
                        >
                          <FileText className="h-4 w-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setDeleteTarget(item)}
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                          title="Delete Record"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <InspectionDetailModal
        inspection={selectedInspection}
        onClose={() => setSelectedInspection(null)}
      />

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete Inspection Record"
        message={
          deleteTarget
            ? `Are you sure you want to permanently delete inspection ${deleteTarget.id} (${deleteTarget.product_name}) and its stored images?`
            : ''
        }
        loading={deleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  )
}
