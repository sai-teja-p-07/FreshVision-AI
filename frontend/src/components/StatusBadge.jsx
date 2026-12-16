import { CheckCircle2, XCircle } from 'lucide-react'

export default function StatusBadge({ status, size = 'md' }) {
  const isFresh = status === 'Fresh'
  const sizeClass = size === 'sm' ? 'px-2.5 py-0.5 text-xs' : 'px-3 py-1 text-sm'

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full font-semibold ${sizeClass} ${
        isFresh
          ? 'bg-emerald-100 text-emerald-800 ring-1 ring-emerald-300/70'
          : 'bg-rose-100 text-rose-800 ring-1 ring-rose-300/70'
      }`}
    >
      {isFresh ? (
        <CheckCircle2 className={size === 'sm' ? 'h-3.5 w-3.5' : 'h-4 w-4'} />
      ) : (
        <XCircle className={size === 'sm' ? 'h-3.5 w-3.5' : 'h-4 w-4'} />
      )}
      {status}
    </span>
  )
}
