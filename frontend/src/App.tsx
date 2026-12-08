import { useQuery } from '@tanstack/react-query'
import { apiGet, type DbHealth } from './services/api'

function StatusRow({ label, ok, detail }: { label: string; ok: boolean | undefined; detail?: string }) {
  const color = ok === undefined ? 'bg-gray-400' : ok ? 'bg-green-500' : 'bg-red-500'
  return (
    <li className="flex items-center gap-3 py-2">
      <span className={`h-3 w-3 rounded-full ${color}`} />
      <span className="font-medium">{label}</span>
      {detail && <span className="text-sm text-gray-500">{detail}</span>}
    </li>
  )
}

export default function App() {
  const api = useQuery({ queryKey: ['health'], queryFn: () => apiGet<{ status: string }>('/health') })
  const db = useQuery({ queryKey: ['health', 'db'], queryFn: () => apiGet<DbHealth>('/health/db') })

  return (
    <main className="mx-auto max-w-xl p-8 font-sans">
      <h1 className="text-2xl font-semibold">IPO Intelligence</h1>
      <p className="mt-1 text-gray-500">System status</p>
      <ul className="mt-6 divide-y divide-gray-200 rounded-lg border border-gray-200 px-4">
        <StatusRow label="Backend API" ok={api.isPending ? undefined : api.data?.status === 'ok'} />
        <StatusRow label="PostgreSQL" ok={db.isPending ? undefined : db.data?.status !== 'error'} detail={db.data?.database} />
        <StatusRow
          label="pgvector"
          ok={db.isPending ? undefined : Boolean(db.data?.pgvector)}
          detail={db.data?.pgvector ? `v${db.data.pgvector}` : undefined}
        />
      </ul>
    </main>
  )
}
