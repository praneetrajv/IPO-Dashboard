import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiGet, pageLabel, type Risk, type RiskFactors as RiskFactorsData } from '../services/api'

// What each category covers, in the words of the labelling rules (ml_training/datasets/README.md).
const CATEGORIES: Record<string, { label: string; covers: string }> = {
  operational: { label: 'Operational', covers: 'Plants, people, growth plans, reliance on one product or region' },
  financial: { label: 'Financial', covers: 'Debt, cash flow, losses, unpaid dues, auditor remarks' },
  legal_regulatory: { label: 'Legal and regulatory', covers: 'Laws, approvals, litigation, compliance' },
  industry: { label: 'Industry and economy', covers: 'Demand in the whole market or the economy' },
  promoter_related: { label: 'Promoters and related parties', covers: 'Promoters, directors, related-party deals' },
  supply_chain: { label: 'Supply chain', covers: 'Suppliers, raw materials, logistics, distribution' },
  customer: { label: 'Customers', covers: 'Customers leaving or ordering less, reliance on a few' },
  technology: { label: 'Technology', covers: 'IT systems, cyber security, keeping up with technology' },
  competition: { label: 'Competition', covers: 'Rivals' },
  general: { label: 'About the shares and the offer', covers: 'Share price, listing, taxes, disclaimers' },
}
const LOW_CONFIDENCE = 0.6 // below this the model was unsure: worth reading yourself
const BAR = '#257de0' // one series, one colour; "general" is set apart in grey

function RiskList({ risks }: { risks: Risk[] }) {
  return (
    <ol className="mt-2 mb-4 space-y-2 pl-1 text-sm">
      {risks.map((r) => (
        <li key={r.number}>
          <details>
            <summary className="cursor-pointer">
              <span className="text-gray-500">{r.number}.</span> {r.heading}{' '}
              <span className="whitespace-nowrap text-gray-500">· page {pageLabel(r)}</span>
              {r.confidence !== null && r.confidence < LOW_CONFIDENCE && (
                <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-xs text-amber-900">model unsure</span>
              )}
            </summary>
            <p className="mt-1 ml-5 text-gray-700">{r.text}</p>
          </details>
        </li>
      ))}
    </ol>
  )
}

function CategoryRow({ category, count, max, total, risks }: {
  category: string; count: number; max: number; total: number; risks: Risk[]
}) {
  const [open, setOpen] = useState(false)
  const { label, covers } = CATEGORIES[category] ?? { label: category, covers: '' }
  const general = category === 'general'
  const share = `${Math.round((100 * count) / total)}% of the business risks`
  return (
    <li>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="group grid w-full grid-cols-[13rem_1fr] items-center gap-3 rounded py-1 text-left text-sm hover:bg-gray-50"
      >
        <span className="truncate">
          <span className="text-gray-400">{open ? '▾' : '▸'}</span> {label}
        </span>
        <span className="relative flex items-center gap-2">
          <span
            className="h-3 rounded-r"
            style={{ width: `${(100 * count) / max}%`, minWidth: 4, background: general ? '#b5b5b5' : BAR }}
          />
          <span className="tabular-nums text-gray-700">{count}</span>
          <span className="pointer-events-none absolute bottom-full left-0 z-10 mb-1 hidden rounded bg-gray-900 px-2 py-1 text-xs whitespace-nowrap text-white group-hover:block group-focus:block">
            {label}: {count} {count === 1 ? 'risk' : 'risks'}
            {general ? '' : `, ${share}`}. {covers}
          </span>
        </span>
      </button>
      {open && <RiskList risks={risks} />}
    </li>
  )
}

export default function RiskFactors({ documentId }: { documentId: number }) {
  const { data, isPending, isError } = useQuery({
    queryKey: ['risks', documentId],
    queryFn: () => apiGet<RiskFactorsData>(`/documents/${documentId}/risks`),
    retry: false,
  })

  return (
    <section className="mt-6 rounded-lg border border-gray-200 p-6">
      <h2 className="text-lg font-semibold">Risk factors by type</h2>
      {isPending && <p className="mt-4 text-gray-500">Loading…</p>}
      {isError && <p className="mt-4 text-red-700">Could not load the risk factors.</p>}
      {data && data.total === 0 && <p className="mt-4 text-gray-600">{data.reason}</p>}
      {data && data.total > 0 && !data.classified && (
        <>
          <p className="mt-4 text-gray-600">
            {data.total} risk factors, not sorted by type: {data.reason}
          </p>
          <RiskList risks={data.unclassified} />
        </>
      )}
      {data && data.classified && <Classified data={data} />}
    </section>
  )
}

function Classified({ data }: { data: RiskFactorsData }) {
  const business = data.categories.filter((c) => c.category !== 'general')
  const general = data.categories.find((c) => c.category === 'general')
  const businessTotal = business.reduce((sum, c) => sum + c.count, 0)
  const max = Math.max(...data.categories.map((c) => c.count))
  return (
    <>
      <p className="mt-4 text-gray-700">
        The RHP lists {data.total} risk factors. {businessTotal} are about the business, sorted below by type;{' '}
        {general?.count ?? 0} are about the shares and the offer. Select a type to read its risks.
      </p>
      <ul className="mt-5 space-y-0.5" aria-label="Number of risk factors of each type">
        {business.map((c) => (
          <CategoryRow key={c.category} {...c} max={max} total={businessTotal} />
        ))}
        {general && (
          <>
            <li aria-hidden className="my-2 border-t border-gray-200" />
            <CategoryRow {...general} max={max} total={businessTotal} />
          </>
        )}
      </ul>
      <p className="mt-4 text-xs text-gray-500">
        Sorted by a model ({data.classifier}) that scored 0.84 macro F1 when tested on companies it had not seen, so
        some risks will be in the wrong group. The RHP orders its risks by what it considers most important; a count is not a measure
        of how serious the risks are.
      </p>
    </>
  )
}
