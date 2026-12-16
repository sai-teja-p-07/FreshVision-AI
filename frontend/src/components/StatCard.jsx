export default function StatCard({ title, value, subtitle, icon: Icon, accent = 'emerald' }) {
  const accentStyles = {
    emerald: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    green: 'bg-green-50 text-green-700 ring-green-200',
    red: 'bg-rose-50 text-rose-700 ring-rose-200',
    teal: 'bg-teal-50 text-teal-700 ring-teal-200',
  }

  return (
    <div className="group rounded-2xl border border-emerald-100 bg-white p-5 shadow-sm transition-all duration-200 hover:-translate-y-0.5 hover:shadow-md">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-sm font-medium text-slate-500">{title}</p>
          <p className="mt-2 text-3xl font-bold tracking-tight text-slate-900">{value}</p>
          {subtitle && <p className="mt-1.5 text-xs font-medium text-slate-500">{subtitle}</p>}
        </div>
        {Icon && (
          <div
            className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-xl ring-1 transition-transform duration-200 group-hover:scale-105 ${
              accentStyles[accent] || accentStyles.emerald
            }`}
          >
            <Icon className="h-6 w-6" />
          </div>
        )}
      </div>
    </div>
  )
}
