const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

export class ApiError extends Error {
  constructor(message, { status = 0, code = null, setupHint = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.setupHint = setupHint
  }
}

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`
  let response
  try {
    response = await fetch(url, options)
  } catch {
    throw new ApiError(
      'Unable to reach FreshVision AI backend server. Ensure FastAPI is running on port 8000.',
      { status: 0, code: 'BACKEND_UNREACHABLE' }
    )
  }

  const contentType = response.headers.get('content-type') || ''
  const isJson = contentType.includes('application/json')
  const payload = isJson ? await response.json().catch(() => null) : null

  if (!response.ok) {
    const detail = payload?.detail
    if (detail && typeof detail === 'object') {
      throw new ApiError(detail.message || 'Request failed.', {
        status: response.status,
        code: detail.code || null,
        setupHint: detail.setup_hint || null,
      })
    }
    throw new ApiError(
      typeof detail === 'string' ? detail : `Request failed with status ${response.status}.`,
      { status: response.status }
    )
  }

  return payload
}

export function resolveMediaUrl(path) {
  if (!path) return ''
  if (path.startsWith('http://') || path.startsWith('https://') || path.startsWith('blob:')) {
    return path
  }
  return `${API_BASE}${path}`
}

export async function getHealth() {
  return request('/api/health')
}

export async function getModelStatus() {
  return request('/api/model/status')
}

export async function predictImage(file) {
  const formData = new FormData()
  formData.append('file', file)
  return request('/api/predict', {
    method: 'POST',
    body: formData,
  })
}

export async function generateGradcam({ file = null, inspectionId = null, targetHead = 'freshness' }) {
  const formData = new FormData()
  if (file) formData.append('file', file)
  if (inspectionId) formData.append('inspection_id', inspectionId)
  formData.append('target_head', targetHead)
  return request('/api/gradcam', {
    method: 'POST',
    body: formData,
  })
}

export async function getHistory({ search = '', status = 'All', limit = 100, offset = 0 } = {}) {
  const params = new URLSearchParams()
  if (search.trim()) params.set('search', search.trim())
  if (status && status !== 'All') params.set('status', status)
  params.set('limit', String(limit))
  params.set('offset', String(offset))
  return request(`/api/history?${params.toString()}`)
}

export async function getHistoryById(id) {
  return request(`/api/history/${encodeURIComponent(id)}`)
}

export async function deleteHistory(id) {
  return request(`/api/history/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
}

export async function getAnalytics() {
  return request('/api/analytics')
}

export function getPdfReportUrl(id) {
  return `${API_BASE}/api/reports/pdf/${encodeURIComponent(id)}`
}

export function getCsvReportUrl({ status = 'All', search = '' } = {}) {
  const params = new URLSearchParams()
  if (status && status !== 'All') params.set('status', status)
  if (search.trim()) params.set('search', search.trim())
  const query = params.toString()
  return `${API_BASE}/api/reports/csv${query ? `?${query}` : ''}`
}

export async function downloadFileFromApi(url, fallbackFilename) {
  let response
  try {
    response = await fetch(url)
  } catch {
    throw new ApiError('Unable to reach FreshVision AI backend server to download file.', {
      status: 0,
      code: 'BACKEND_UNREACHABLE',
    })
  }

  if (!response.ok) {
    const errJson = await response.json().catch(() => null)
    throw new ApiError(errJson?.detail || 'Failed to download report.', {
      status: response.status,
    })
  }

  const blob = await response.blob()
  const disposition = response.headers.get('content-disposition') || ''
  const match = disposition.match(/filename="?([^"]+)"?/i)
  const filename = match ? match[1] : fallbackFilename

  const objectUrl = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = objectUrl
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  URL.revokeObjectURL(objectUrl)
}
