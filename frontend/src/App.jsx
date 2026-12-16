import { Leaf, Menu } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import Sidebar from './components/Sidebar'
import AboutPage from './pages/AboutPage'
import AnalyticsPage from './pages/AnalyticsPage'
import DashboardPage from './pages/DashboardPage'
import DetectionPage from './pages/DetectionPage'
import HistoryPage from './pages/HistoryPage'
import ReportsPage from './pages/ReportsPage'
import { getModelStatus } from './services/api'

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [modelStatus, setModelStatus] = useState(null)
  const [backendError, setBackendError] = useState(null)

  const refreshModelStatus = useCallback(async () => {
    try {
      const status = await getModelStatus()
      setModelStatus(status)
      setBackendError(null)
    } catch (err) {
      setBackendError(err.message || 'Unable to connect to FreshVision AI backend.')
    }
  }, [])

  useEffect(() => {
    refreshModelStatus()
  }, [refreshModelStatus])

  return (
    <BrowserRouter>
      <div className="flex min-h-screen bg-leaf-50/50 text-slate-900">
        <Sidebar
          isOpen={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          modelStatus={modelStatus}
        />

        <div className="flex min-w-0 flex-1 flex-col">
          {/* Mobile Top Bar */}
          <header className="sticky top-0 z-20 flex items-center justify-between border-b border-emerald-100 bg-white/95 px-4 py-3 backdrop-blur lg:hidden">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-forest-900 text-emerald-300">
                <Leaf className="h-5 w-5" />
              </div>
              <span className="text-base font-bold text-slate-900">FreshVision AI</span>
            </div>
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-xl border border-slate-200 p-2 text-slate-700 hover:bg-slate-50"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
          </header>

          {/* Main Workspace */}
          <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6 lg:p-8">
            <Routes>
              <Route
                path="/"
                element={
                  <DashboardPage
                    modelStatus={modelStatus}
                    backendError={backendError}
                    onRefreshStatus={refreshModelStatus}
                  />
                }
              />
              <Route
                path="/detect"
                element={
                  <DetectionPage
                    modelStatus={modelStatus}
                    backendError={backendError}
                    onRefreshStatus={refreshModelStatus}
                  />
                }
              />
              <Route path="/history" element={<HistoryPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/reports" element={<ReportsPage />} />
              <Route path="/about" element={<AboutPage />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  )
}
