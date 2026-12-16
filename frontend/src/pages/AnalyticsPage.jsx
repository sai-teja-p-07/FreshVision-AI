import { Activity, Award, CheckCircle2, XCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import {
  Area,
  AreaChart,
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
import StatCard from '../components/StatCard'
import { getAnalytics } from '../services/api'

const PIE_COLORS = ['#16a34a', '#e11d48']

export default function AnalyticsPage() {
  const [analytics, setAnalytics] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    let active = true
    getAnalytics()
      .then((data) => {
        if (active) setAnalytics(data)
      })
      .catch((err) => {
        if (active) setError(err.message || 'Failed to load analytics.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const total = analytics?.total_inspections ?? 0
  const freshPct = analytics?.fresh_percentage ?? 0
  const rottenPct = analytics?.rotten_percentage ?? 0
  const avgConfidence = analytics?.average_confidence ?? 0
  const productData = analytics?.product_distribution || []
  const dailyData = analytics?.daily_trends || []
  const hasPieData = (analytics?.fresh_vs_rotten || []).some((d) => d.value > 0)

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
          Quality Analytics
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Interactive breakdown of freshness rates, produce category distribution, and inspection
          trends
        </p>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {/* Summary KPIs */}
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Total Inspections"
          value={loading ? '—' : total}
          subtitle="All-time inspected samples"
          icon={Activity}
          accent="emerald"
        />
        <StatCard
          title="Fresh Product %"
          value={loading ? '—' : `${freshPct}%`}
          subtitle={`${analytics?.fresh_count ?? 0} fresh items`}
          icon={CheckCircle2}
          accent="green"
        />
        <StatCard
          title="Rotten Product %"
          value={loading ? '—' : `${rottenPct}%`}
          subtitle={`${analytics?.rotten_count ?? 0} rotten items`}
          icon={XCircle}
          accent="red"
        />
        <StatCard
          title="Avg Model Confidence"
          value={loading ? '—' : `${avgConfidence}%`}
          subtitle="Across all classifications"
          icon={Award}
          accent="teal"
        />
      </div>

      {/* Product Distribution + Fresh/Rotten Comparison */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Product Category Distribution</h2>
          <p className="text-xs text-slate-500">Fresh vs Rotten counts per produce category</p>

          <div className="mt-4 h-80">
            {productData.length === 0 ? (
              <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 text-sm text-slate-500">
                No product category data available yet.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={productData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="product" tick={{ fontSize: 12 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="fresh" name="Fresh" stackId="a" fill="#16a34a" />
                  <Bar
                    dataKey="rotten"
                    name="Rotten"
                    stackId="a"
                    fill="#e11d48"
                    radius={[6, 6, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-bold text-slate-900">Fresh vs Rotten Comparison</h2>
          <p className="text-xs text-slate-500">Overall quality share across inspected produce</p>

          <div className="mt-4 h-80">
            {!hasPieData ? (
              <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 text-sm text-slate-500">
                No comparison data available yet.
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
                    innerRadius={62}
                    outerRadius={105}
                    paddingAngle={4}
                    label
                  >
                    {analytics.fresh_vs_rotten.map((entry, idx) => (
                      <Cell key={entry.name} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Daily Inspection Trends */}
      <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-bold text-slate-900">Daily Inspection Trends</h2>
        <p className="text-xs text-slate-500">
          Time-series inspection volume comparing Fresh and Rotten detections
        </p>

        <div className="mt-4 h-80">
          {dailyData.length === 0 ? (
            <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 text-sm text-slate-500">
              No daily trend data recorded yet.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={dailyData}>
                <defs>
                  <linearGradient id="freshFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#16a34a" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#16a34a" stopOpacity={0.02} />
                  </linearGradient>
                  <linearGradient id="rottenFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#e11d48" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#e11d48" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="date" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Area
                  type="monotone"
                  dataKey="fresh"
                  name="Fresh"
                  stroke="#16a34a"
                  strokeWidth={2.5}
                  fill="url(#freshFill)"
                />
                <Area
                  type="monotone"
                  dataKey="rotten"
                  name="Rotten"
                  stroke="#e11d48"
                  strokeWidth={2.5}
                  fill="url(#rottenFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>
    </div>
  )
}
