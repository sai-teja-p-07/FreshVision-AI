import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Eye,
  FileText,
  Leaf,
  Percent,
  ScanSearch,
  XCircle,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import InspectionDetailModal from '../components/InspectionDetailModal'
import ModelStatusBanner from '../components/ModelStatusBanner'
import StatCard from '../components/StatCard'
import StatusBadge from '../components/StatusBadge'
import {
  downloadFileFromApi,
  getAnalytics,
  getPdfReportUrl,
  resolveMediaUrl,
} from '../services/api'

const PIE_COLORS = ['#16a34a', '#e11d48']

export default function DashboardPage({ modelStatus, backendError, onRefreshStatus }) {
  const [analytics, setAnalytics] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [selectedInspection, setSelectedInspection] = useState(null)

  const fetchDashboard = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await getAnalytics()
      setAnalytics(data)
    } catch (err) {
      setError(err.message || 'Failed to load dashboard metrics.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchDashboard()
  }, [])

  const total = analytics?.total_inspections ?? 0
  const freshCount = analytics?.fresh_count ?? 0
  const rottenCount = analytics?.rotten_count ?? 0
  const freshPct = analytics?.fresh_percentage ?? 0
  const pieData = (analytics?.fresh_vs_rotten || []).filter((item) => item.value > 0)
  const dailyData = analytics?.daily_trends || []
  const recent = analytics?.recent_inspections || []

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
            Quality Inspection Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Real-time overview of produce freshness classifications and AI inspection trends
          </p>
        </div>
        <Link
          to="/detect"
          className="inline-flex items-center gap-2 rounded-xl bg-forest-900 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-forest-800"
        >
          <ScanSearch className="h-4 w-4" />
          New Inspection
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>

      <ModelStatusBanner
        modelStatus={modelStatus}
        backendError={backendError}
        onRefresh={() => {
          onRefreshStatus?.()
          fetchDashboard()
        }}
      />

      {error && !backendError && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Total Images Inspected"
          value={loading ? '—' : total}
          subtitle="Stored in SQLite inspection log"
          icon={Activity}
          accent="emerald"
        />
        <StatCard
          title="Fresh Products Count"
          value={loading ? '—' : freshCount}
          subtitle="Passed freshness threshold"
          icon={CheckCircle2}
          accent="green"
        />
        <StatCard
          title="Rotten Products Count"
          value={loading ? '—' : rottenCount}
          subtitle="Flagged for quality rejection"
          icon={XCircle}
          accent="red"
        />
        <StatCard
          title="Freshness Percentage"
          value={loading ? '—' : `${freshPct}%`}
          subtitle={
            analytics?.average_confidence
              ? `Avg confidence: ${analytics.average_confidence}%`
              : 'No inspections recorded yet'
          }
          icon={Percent}
          accent="teal"
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        {/* Fresh vs Rotten Pie Chart */}
        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm lg:col-span-2">
          <h2 className="text-lg font-bold text-slate-900">Fresh vs Rotten Ratio</h2>
          <p className="text-xs text-slate-500">Distribution across all inspected produce</p>

          <div className="mt-4 h-72">
            {pieData.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 text-center">
                <Leaf className="h-8 w-8 text-emerald-400" />
                <p className="mt-2 text-sm font-medium text-slate-600">No inspection data yet</p>
                <p className="text-xs text-slate-400">
                  Run an image inspection to populate this chart
                </p>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={analytics.fresh_vs_rotten}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={58}
                    outerRadius={92}
                    paddingAngle={4}
                  >
                    {analytics.fresh_vs_rotten.map((entry, idx) => (
                      <Cell key={entry.name} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend verticalAlign="bottom" height={36} />
                </PieChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        {/* Daily Inspection Bar Chart */}
        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm lg:col-span-3">
          <h2 className="text-lg font-bold text-slate-900">Daily Inspection Volume</h2>
          <p className="text-xs text-slate-500">Daily breakdown of Fresh vs Rotten results</p>

          <div className="mt-4 h-72">
            {dailyData.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 text-center">
                <Activity className="h-8 w-8 text-emerald-400" />
                <p className="mt-2 text-sm font-medium text-slate-600">No daily trends yet</p>
                <p className="text-xs text-slate-400">
                  Daily counts appear automatically as images are analyzed
                </p>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dailyData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="date" tick={{ fontSize: 12 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="fresh" name="Fresh" fill="#16a34a" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="rotten" name="Rotten" fill="#e11d48" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Recent Inspection History */}
      <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold text-slate-900">Recent Inspection History</h2>
            <p className="text-xs text-slate-500">Latest produce quality checks recorded</p>
          </div>
          <Link
            to="/history"
            className="text-sm font-semibold text-emerald-700 hover:text-emerald-800"
          >
            View all →
          </Link>
        </div>

        {recent.length === 0 ? (
          <div className="mt-5 rounded-xl border border-dashed border-slate-200 bg-slate-50/70 py-10 text-center">
            <p className="text-sm font-medium text-slate-600">
              No inspections have been performed yet.
            </p>
            <Link
              to="/detect"
              className="mt-3 inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
            >
              <ScanSearch className="h-4 w-4" />
              Inspect Your First Image
            </Link>
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-100 text-left text-sm">
              <thead>
                <tr className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <th className="py-3 pr-4">Sample</th>
                  <th className="py-3 pr-4">Inspection ID</th>
                  <th className="py-3 pr-4">Product</th>
                  <th className="py-3 pr-4">Status</th>
                  <th className="py-3 pr-4">Confidence</th>
                  <th className="py-3 pr-4">Date</th>
                  <th className="py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {recent.map((item) => (
                  <tr key={item.id} className="hover:bg-leaf-50/50">
                    <td className="py-3 pr-4">
                      <img
                        src={resolveMediaUrl(item.image_url)}
                        alt={item.product_name}
                        className="h-11 w-11 rounded-lg border border-slate-200 object-cover"
                      />
                    </td>
                    <td className="py-3 pr-4 font-mono text-xs font-semibold text-slate-700">
                      {item.id}
                    </td>
                    <td className="py-3 pr-4 font-semibold text-slate-900">
                      {item.product_name}
                    </td>
                    <td className="py-3 pr-4">
                      <StatusBadge status={item.freshness_status} size="sm" />
                    </td>
                    <td className="py-3 pr-4 font-semibold text-emerald-700">
                      {Number(item.confidence_score).toFixed(1)}%
                    </td>
                    <td className="py-3 pr-4 text-xs text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setSelectedInspection(item)}
                          className="rounded-lg p-1.5 text-slate-500 hover:bg-emerald-50 hover:text-emerald-700"
                          title="View Details"
                        >
                          <Eye className="h-4 w-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            downloadFileFromApi(
                              getPdfReportUrl(item.id),
                              `FreshVision_Report_${item.id}.pdf`
                            )
                          }
                          className="rounded-lg p-1.5 text-slate-500 hover:bg-emerald-50 hover:text-emerald-700"
                          title="Download PDF"
                        >
                          <FileText className="h-4 w-4" />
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
    </div>
  )
}
