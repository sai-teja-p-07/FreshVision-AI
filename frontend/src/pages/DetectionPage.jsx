import {
  AlertCircle,
  Download,
  ImagePlus,
  Loader2,
  RotateCcw,
  ScanSearch,
  Sparkles,
  UploadCloud,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import GradCamPanel from '../components/GradCamPanel'
import ModelStatusBanner from '../components/ModelStatusBanner'
import StatusBadge from '../components/StatusBadge'
import {
  downloadFileFromApi,
  generateGradcam,
  getPdfReportUrl,
  predictImage,
} from '../services/api'

const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/jpg']
const MAX_SIZE_BYTES = 10 * 1024 * 1024

export default function DetectionPage({ modelStatus, backendError, onRefreshStatus }) {
  const fileInputRef = useRef(null)
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [targetHead, setTargetHead] = useState('freshness')
  const [updatingGradcam, setUpdatingGradcam] = useState(false)
  const [downloadingPdf, setDownloadingPdf] = useState(false)

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const handleFileSelection = (file) => {
    setError(null)
    setResult(null)
    setTargetHead('freshness')

    if (!file) return

    const lowerName = file.name.toLowerCase()
    const validExt =
      lowerName.endsWith('.jpg') || lowerName.endsWith('.jpeg') || lowerName.endsWith('.png')
    if (!ALLOWED_TYPES.includes(file.type) && !validExt) {
      setError('Unsupported file format. Please upload a JPG, JPEG, or PNG image.')
      return
    }
    if (file.size > MAX_SIZE_BYTES) {
      setError('Image exceeds the 10 MB upload limit. Please select a smaller image.')
      return
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragging(false)
    const droppedFile = e.dataTransfer.files?.[0]
    handleFileSelection(droppedFile)
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setAnalyzing(true)
    setError(null)
    try {
      const prediction = await predictImage(selectedFile)
      setResult(prediction)
      setTargetHead('freshness')
    } catch (err) {
      setError(err.message || 'Image analysis failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  const handleGradcamHeadChange = async (nextHead) => {
    if (!result || nextHead === targetHead) return
    setUpdatingGradcam(true)
    setError(null)
    try {
      const updated = await generateGradcam({
        inspectionId: result.id,
        targetHead: nextHead,
      })
      setTargetHead(nextHead)
      setResult((prev) => ({
        ...prev,
        gradcam_url: `${updated.gradcam_url}?t=${Date.now()}`,
      }))
    } catch (err) {
      setError(err.message || 'Failed to update Grad-CAM visualization.')
    } finally {
      setUpdatingGradcam(false)
    }
  }

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(null)
    setPreviewUrl('')
    setResult(null)
    setError(null)
    setTargetHead('freshness')
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const handleDownloadPdf = async () => {
    if (!result) return
    setDownloadingPdf(true)
    setError(null)
    try {
      await downloadFileFromApi(
        getPdfReportUrl(result.id),
        `FreshVision_Report_${result.id}.pdf`
      )
    } catch (err) {
      setError(err.message || 'Unable to download PDF report.')
    } finally {
      setDownloadingPdf(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
            Freshness Detection & Explainability
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Upload a fruit or vegetable photo for EfficientNet-B0 quality classification and
            Grad-CAM visual explanation
          </p>
        </div>

        {(selectedFile || result) && (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-2 rounded-xl border border-emerald-200 bg-white px-4 py-2 text-sm font-semibold text-emerald-800 shadow-sm transition hover:bg-emerald-50"
          >
            <RotateCcw className="h-4 w-4" />
            Analyze Another Image
          </button>
        )}
      </div>

      <ModelStatusBanner
        modelStatus={modelStatus}
        backendError={backendError}
        onRefresh={onRefreshStatus}
      />

      {error && (
        <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-rose-900">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
          <div className="text-sm">
            <p className="font-semibold">Analysis Error</p>
            <p className="mt-0.5 text-rose-800">{error}</p>
          </div>
        </div>
      )}

      {/* Upload & Preview Section */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Dropzone / Preview Card */}
        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm lg:col-span-6">
          <h2 className="text-lg font-bold text-slate-900">1. Upload Produce Image</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Supports JPG, JPEG, and PNG formats up to 10 MB
          </p>

          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            className="hidden"
            onChange={(e) => handleFileSelection(e.target.files?.[0])}
          />

          {!previewUrl ? (
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setIsDragging(true)
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click()
              }}
              className={`mt-4 flex min-h-[290px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-8 text-center transition-all ${
                isDragging
                  ? 'border-emerald-500 bg-emerald-50/80'
                  : 'border-emerald-200 bg-leaf-50/50 hover:border-emerald-400 hover:bg-leaf-50'
              }`}
            >
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-emerald-100 text-emerald-700">
                <UploadCloud className="h-8 w-8" />
              </div>
              <p className="mt-4 text-base font-semibold text-slate-800">
                Drag and drop your image here
              </p>
              <p className="mt-1 text-sm text-slate-500">or click to browse from your device</p>
              <span className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-white px-4 py-2 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
                <ImagePlus className="h-4 w-4" />
                Select JPG / PNG Image
              </span>
            </div>
          ) : (
            <div className="mt-4 space-y-4">
              <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-950/5">
                <img
                  src={previewUrl}
                  alt="Selected produce preview"
                  className="mx-auto max-h-72 w-full object-contain p-2"
                />
                {analyzing && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center bg-forest-950/60 backdrop-blur-[2px]">
                    <div className="absolute inset-x-0 top-0 h-1 bg-emerald-400 shadow-[0_0_16px_#34d399] animate-scan-line" />
                    <Loader2 className="h-10 w-10 animate-spin text-emerald-300" />
                    <p className="mt-3 text-sm font-semibold text-white">
                      Running EfficientNet-B0 & Grad-CAM...
                    </p>
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-slate-50 px-4 py-3 text-xs text-slate-600">
                <div>
                  <span className="font-semibold text-slate-800">{selectedFile?.name}</span>
                  <span className="ml-2 text-slate-400">
                    ({((selectedFile?.size || 0) / 1024).toFixed(1)} KB)
                  </span>
                </div>
                <button
                  type="button"
                  disabled={analyzing}
                  onClick={() => fileInputRef.current?.click()}
                  className="font-semibold text-emerald-700 hover:underline disabled:opacity-50"
                >
                  Change image
                </button>
              </div>

              <button
                type="button"
                disabled={analyzing}
                onClick={handleAnalyze}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-forest-900 px-5 py-3.5 text-sm font-bold text-white shadow-md transition hover:bg-forest-800 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="h-5 w-5 animate-spin" />
                    Analyzing Image...
                  </>
                ) : (
                  <>
                    <ScanSearch className="h-5 w-5" />
                    Analyze Image
                  </>
                )}
              </button>
            </div>
          )}
        </div>

        {/* Result Card */}
        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm lg:col-span-6">
          <h2 className="text-lg font-bold text-slate-900">2. Inspection Result</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Multi-task prediction: produce type + freshness classification
          </p>

          {!result ? (
            <div className="mt-4 flex min-h-[290px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-200 bg-slate-50/70 p-8 text-center">
              <Sparkles className="h-10 w-10 text-emerald-400" />
              <p className="mt-3 text-sm font-semibold text-slate-700">
                Ready for AI Quality Inspection
              </p>
              <p className="mt-1 max-w-sm text-xs text-slate-500">
                Upload an image and click <span className="font-semibold">Analyze Image</span> to
                view product identification, freshness status, confidence score, and Grad-CAM.
              </p>
            </div>
          ) : (
            <div className="mt-4 space-y-5">
              {/* Primary Result Banner */}
              <div
                className={`rounded-2xl border p-5 ${
                  result.freshness_status === 'Fresh'
                    ? 'border-emerald-200 bg-emerald-50/70'
                    : 'border-rose-200 bg-rose-50/70'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Identified Product
                    </span>
                    <h3 className="mt-0.5 text-3xl font-extrabold text-slate-900">
                      {result.product_name}
                    </h3>
                    <p className="mt-0.5 text-xs font-medium text-slate-600">
                      Product confidence: {Number(result.product_confidence).toFixed(1)}% • ID:{' '}
                      <span className="font-mono">{result.id}</span>
                    </p>
                  </div>
                  <StatusBadge status={result.freshness_status} />
                </div>

                {/* Confidence Progress */}
                <div className="mt-5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-semibold text-slate-700">Confidence Score</span>
                    <span className="text-lg font-extrabold text-slate-900">
                      {Number(result.confidence_score).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-white ring-1 ring-slate-200">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        result.freshness_status === 'Fresh' ? 'bg-emerald-600' : 'bg-rose-600'
                      }`}
                      style={{ width: `${Math.min(100, Number(result.confidence_score))}%` }}
                    />
                  </div>
                </div>
              </div>

              {/* Class Probability Breakdown */}
              <div className="grid grid-cols-2 gap-4">
                <div className="rounded-xl border border-slate-200 p-3.5">
                  <span className="text-xs font-medium text-slate-500">Fresh Probability</span>
                  <p className="mt-1 text-xl font-bold text-emerald-700">
                    {Number(result.fresh_probability).toFixed(1)}%
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 p-3.5">
                  <span className="text-xs font-medium text-slate-500">Rotten Probability</span>
                  <p className="mt-1 text-xl font-bold text-rose-700">
                    {Number(result.rotten_probability).toFixed(1)}%
                  </p>
                </div>
              </div>

              {/* Top Produce Candidates */}
              {result.top_produce_predictions?.length > 0 && (
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Top Produce Predictions
                  </p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {result.top_produce_predictions.slice(0, 4).map((cand) => (
                      <span
                        key={cand.product}
                        className="rounded-lg bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700"
                      >
                        {cand.product}: <strong>{cand.probability.toFixed(1)}%</strong>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Actions */}
              <div className="flex flex-wrap gap-3 pt-1">
                <button
                  type="button"
                  disabled={downloadingPdf}
                  onClick={handleDownloadPdf}
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-emerald-700 disabled:opacity-60"
                >
                  <Download className="h-4 w-4" />
                  {downloadingPdf ? 'Preparing PDF...' : 'Download PDF Report'}
                </button>
                <button
                  type="button"
                  onClick={handleReset}
                  className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-slate-50"
                >
                  <RotateCcw className="h-4 w-4" />
                  Analyze Another
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Grad-CAM Visual Explanation */}
      {result && (
        <GradCamPanel
          originalUrl={result.image_url}
          gradcamUrl={result.gradcam_url}
          targetHead={targetHead}
          onChangeTargetHead={handleGradcamHeadChange}
          loadingHead={updatingGradcam}
        />
      )}
    </div>
  )
}
