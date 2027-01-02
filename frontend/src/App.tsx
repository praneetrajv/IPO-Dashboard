import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import Checklist from './components/Checklist'
import IpoProceeds from './components/IpoProceeds'
import RiskFactors from './components/RiskFactors'
import { apiGet, type DbHealth, type DocumentSummary } from './services/api'

function StatusDot({ label, ok }: { label: string; ok: boolean | undefined }) {
  const color = ok === undefined ? 'bg-gray-400' : ok ? 'bg-green-500' : 'bg-red-500'
  const state = ok === undefined ? 'checking' : ok ? 'ok' : 'down'
  return (
    <li className="flex items-center gap-2">
      <span className={`h-2 w-2 rounded-full ${color}`} />
      {label}: {state}
    </li>
  )
}

function SystemStatus() {
  const api = useQuery({ queryKey: ['health'], queryFn: () => apiGet<{ status: string }>('/health') })
  const db = useQuery({ queryKey: ['health', 'db'], queryFn: () => apiGet<DbHealth>('/health/db') })
  return (
    <ul className="mt-10 flex flex-wrap gap-5 text-sm text-gray-500">
      <StatusDot label="Backend API" ok={api.isPending ? undefined : api.data?.status === 'ok'} />
      <StatusDot label="PostgreSQL" ok={db.isPending ? undefined : Boolean(db.data && db.data.status !== 'error')} />
      <StatusDot label="pgvector" ok={db.isPending ? undefined : Boolean(db.data?.pgvector)} />
    </ul>
  )
}

function Company({ documentId }: { documentId: number }) {
  const [price, setPrice] = useState('')
  return (
    <>
      <IpoProceeds documentId={documentId} appliedPrice={price} onApplyPrice={setPrice} />
      <Checklist documentId={documentId} appliedPrice={price} />
      <RiskFactors documentId={documentId} />
    </>
  )
}

export default function App() {
  const [selected, setSelected] = useState<number | null>(null)
  const documents = useQuery({ queryKey: ['documents'], queryFn: () => apiGet<DocumentSummary[]>('/documents') })
  const ready = documents.data?.filter((d) => d.processing_status === 'completed') ?? []
  const documentId = selected ?? ready[0]?.id

  return (
    <main className="mx-auto max-w-4xl p-8 font-sans text-gray-900">
      <h1 className="text-2xl font-semibold">IPO Intelligence</h1>
      {documents.isPending && <p className="mt-6 text-gray-500">Loading documents…</p>}
      {documents.isError && <p className="mt-6 text-red-700">Could not load the documents. Is the backend running?</p>}
      {documents.isSuccess && ready.length === 0 && (
        <p className="mt-6 text-gray-600">No processed RHPs yet. Upload one through the API at localhost:8000/docs.</p>
      )}
      {documentId !== undefined && (
        <>
          <label className="mt-6 flex items-center gap-3">
            <span className="text-gray-500">Document</span>
            <select
              value={documentId}
              onChange={(e) => setSelected(Number(e.target.value))}
              className="rounded border border-gray-300 px-2 py-1"
            >
              {ready.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.original_filename}
                </option>
              ))}
            </select>
          </label>
          <Company key={documentId} documentId={documentId} />
        </>
      )}
      <SystemStatus />
    </main>
  )
}
