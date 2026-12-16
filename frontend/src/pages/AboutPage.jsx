import { Cpu, Database, FileText, Flame, Layers, Leaf, ShieldCheck, Terminal } from 'lucide-react'

const STACK = [
  {
    title: 'Deep Learning & Explainability',
    items: ['PyTorch & Torchvision', 'Fine-Tuned Multi-Task EfficientNet-B0', 'Custom Grad-CAM Heatmap Overlay', 'OpenCV, NumPy & Pillow'],
    icon: Cpu,
  },
  {
    title: 'Backend & Persistence',
    items: ['FastAPI REST API & Uvicorn', 'SQLite Persistent Inspection Log', 'ReportLab PDF Report Engine', 'Pandas CSV Bulk Exporter'],
    icon: Database,
  },
  {
    title: 'Frontend Dashboard',
    items: ['React 18 & Vite', 'Tailwind CSS (Green & White Theme)', 'Recharts Interactive Analytics', 'Lucide React Icons'],
    icon: Layers,
  },
]

export default function AboutPage() {
  return (
    <div className="space-y-6">
      {/* Hero */}
      <div className="rounded-3xl bg-gradient-to-br from-forest-950 via-forest-900 to-emerald-800 p-8 text-white shadow-lg">
        <div className="flex items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-emerald-400/20 ring-1 ring-emerald-300/40">
            <Leaf className="h-6 w-6 text-emerald-300" />
          </div>
          <div>
            <span className="text-xs font-semibold uppercase tracking-widest text-emerald-300">
              B.Tech Final-Year Capstone Project
            </span>
            <h1 className="text-2xl font-extrabold sm:text-3xl">FreshVision AI</h1>
          </div>
        </div>
        <p className="mt-4 max-w-3xl text-sm leading-relaxed text-emerald-100/90">
          FreshVision AI is an end-to-end intelligent food freshness detection and quality
          inspection system. It combines a multi-task EfficientNet-B0 neural network with Grad-CAM
          visual explainability to identify produce varieties, classify freshness (Fresh vs Rotten),
          persist inspection logs in SQLite, and generate auditable PDF and CSV quality reports.
        </p>
      </div>

      {/* Architecture Highlights */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
        {STACK.map(({ title, items, icon: Icon }) => (
          <div
            key={title}
            className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm"
          >
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200">
              <Icon className="h-5 w-5" />
            </div>
            <h2 className="mt-4 text-base font-bold text-slate-900">{title}</h2>
            <ul className="mt-3 space-y-2 text-sm text-slate-600">
              {items.map((item) => (
                <li key={item} className="flex items-center gap-2">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  {item}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      {/* Pipeline Walkthrough */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2.5">
            <Flame className="h-5 w-5 text-orange-500" />
            <h2 className="text-lg font-bold text-slate-900">
              Multi-Task EfficientNet-B0 + Grad-CAM
            </h2>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            The model extracts spatial representations using the pretrained EfficientNet-B0
            convolutional backbone and branches into two specialized classification heads:
          </p>
          <ul className="mt-3 space-y-2 text-sm text-slate-700">
            <li>
              <strong>1. Produce Identification Head:</strong> Classifies the fruit or vegetable
              type (e.g., Apple, Banana, Orange, Tomato, Potato).
            </li>
            <li>
              <strong>2. Freshness Classification Head:</strong> Evaluates quality into{' '}
              <span className="font-semibold text-emerald-700">Fresh</span> or{' '}
              <span className="font-semibold text-rose-700">Rotten</span> with calibrated softmax
              probabilities.
            </li>
            <li>
              <strong>3. Grad-CAM Explainability:</strong> Hooks into the final convolutional block
              to compute gradient-weighted class activation maps overlaid on the original image.
            </li>
          </ul>
        </div>

        <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2.5">
            <Terminal className="h-5 w-5 text-emerald-700" />
            <h2 className="text-lg font-bold text-slate-900">Dataset & Training Pipeline</h2>
          </div>
          <p className="mt-2 text-sm text-slate-600">
            FreshVision AI requires genuine trained weights—it never simulates predictions. To
            fine-tune EfficientNet-B0 on a Kaggle fruit & vegetable freshness dataset:
          </p>
          <pre className="mt-3 overflow-x-auto rounded-xl bg-forest-950 p-4 font-mono text-xs leading-relaxed text-emerald-100">
{`cd freshvision-ai
python prepare_dataset.py
python models/train.py --epochs 10 --batch-size 16`}
          </pre>
          <div className="mt-3 flex items-start gap-2 text-xs text-slate-500">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            <span>
              Automatically uses CUDA GPU when available and falls back cleanly to CPU. Best
              weights are saved to{' '}
              <code className="rounded bg-slate-100 px-1 py-0.5">
                models/efficientnet_b0.pth
              </code>
              .
            </span>
          </div>
        </div>
      </div>

      {/* Report & Security Summary */}
      <div className="rounded-2xl border border-emerald-100 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2.5">
          <FileText className="h-5 w-5 text-emerald-700" />
          <h2 className="text-lg font-bold text-slate-900">Security, Persistence & Reporting</h2>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          Every uploaded image is validated for extension, MIME/Pillow format integrity, and 10 MB
          size limits before being stored under UUID-based filenames to eliminate path-traversal
          risks. Inspection history persists across restarts in SQLite, and downloadable PDF and CSV
          reports are generated dynamically with ReportLab and Pandas.
        </p>
      </div>
    </div>
  )
}
