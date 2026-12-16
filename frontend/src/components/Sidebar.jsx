import {
  BarChart3,
  FileSpreadsheet,
  History,
  Info,
  LayoutDashboard,
  Leaf,
  ScanSearch,
  X,
} from 'lucide-react'
import { NavLink } from 'react-router-dom'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/detect', label: 'Freshness Detection', icon: ScanSearch },
  { to: '/history', label: 'Inspection History', icon: History },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/reports', label: 'Reports', icon: FileSpreadsheet },
  { to: '/about', label: 'About Project', icon: Info },
]

export default function Sidebar({ isOpen, onClose, modelStatus }) {
  const isModelReady = Boolean(modelStatus?.model_loaded)

  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/50 backdrop-blur-sm lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col bg-gradient-to-b from-forest-950 via-forest-900 to-forest-950 text-white shadow-2xl transition-transform duration-300 lg:static lg:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between border-b border-emerald-800/60 px-6 py-5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20 ring-1 ring-emerald-400/40">
              <Leaf className="h-6 w-6 text-emerald-300" />
            </div>
            <div>
              <span className="block text-lg font-bold tracking-tight text-white">
                FreshVision AI
              </span>
              <span className="block text-[11px] font-medium uppercase tracking-wider text-emerald-300/80">
                Quality Inspection
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-emerald-200 hover:bg-emerald-800/60 lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 space-y-1.5 overflow-y-auto px-4 py-5">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={onClose}
              className={({ isActive }) =>
                `group flex items-center gap-3 rounded-xl px-4 py-3 text-sm font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-emerald-500 text-white shadow-lg shadow-emerald-950/40'
                    : 'text-emerald-100/80 hover:bg-emerald-800/50 hover:text-white'
                }`
              }
            >
              <Icon className="h-5 w-5 shrink-0 transition-transform duration-200 group-hover:scale-105" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        {/* Model Readiness Footer */}
        <div className="border-t border-emerald-800/60 p-4">
          <div className="rounded-xl bg-forest-950/70 p-3.5 ring-1 ring-emerald-800/60">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-emerald-300/80">
                EfficientNet-B0
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  isModelReady
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-amber-500/20 text-amber-200'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    isModelReady ? 'bg-emerald-400' : 'bg-amber-400'
                  }`}
                />
                {isModelReady ? 'Ready' : 'Setup Needed'}
              </span>
            </div>
            <p className="mt-1.5 text-xs text-emerald-100/70">
              {modelStatus
                ? `Compute: ${(modelStatus.device || 'cpu').toUpperCase()}`
                : 'Connecting to backend...'}
            </p>
          </div>
        </div>
      </aside>
    </>
  )
}
