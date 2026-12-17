import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { apiGet, ApiError, pageLabel, type ChecklistItem } from '../services/api'

// Every status has its own sign and words, so colour is never the only clue.
const STATUS: Record<ChecklistItem['status'], { sign: string; label: string; style: string }> = {
  meets: { sign: '✓', label: 'Meets the benchmark', style: 'border-green-700 text-green-800' },
  watch: { sign: '!', label: 'Look closer', style: 'border-amber-600 text-amber-800' },
  outside: { sign: '✕', label: 'Red flag', style: 'border-red-700 text-red-800' },
  needs_price: { sign: '₹', label: 'Needs a price', style: 'border-gray-400 text-gray-600' },
  not_available: { sign: '–', label: 'Not available', style: 'border-gray-400 text-gray-600' },
  check_yourself: { sign: '?', label: 'Check yourself', style: 'border-gray-400 text-gray-600' },
}

function Item({ item }: { item: ChecklistItem }) {
  const status = STATUS[item.status]
  return (
    <li className="py-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <span className="font-medium">{item.title}</span>
        <span className={`rounded border px-2 py-0.5 text-xs whitespace-nowrap ${status.style}`}>
          <span aria-hidden="true">{status.sign} </span>
          {status.label}
        </span>
      </div>
      <p className="mt-1 text-sm text-gray-700">
        {item.finding}
        {item.page_number !== null && <span className="text-gray-500"> {item.printed_page_label ? `Page ${pageLabel(item)}` : `PDF page ${item.page_number}`}.</span>}
      </p>
      <p className="mt-1 text-sm text-gray-500">Rule: {item.rule}</p>
    </li>
  )
}

export default function Checklist({ documentId, appliedPrice }: { documentId: number; appliedPrice: string }) {
  const { data, error, isPending } = useQuery({
    queryKey: ['checklist', documentId, appliedPrice],
    queryFn: () =>
      apiGet<ChecklistItem[]>(`/documents/${documentId}/checklist${appliedPrice && `?issue_price=${appliedPrice}`}`),
    placeholderData: keepPreviousData,
    retry: false,
  })
  if (isPending) return <p className="mt-6 text-gray-500">Loading the checklist…</p>
  if (error || !data) {
    // The section above already explains an impossible price.
    if (error instanceof ApiError && error.status === 422) return null
    return <p className="mt-6 text-red-700">Could not load the checklist: {error?.message}</p>
  }

  const sections = [...new Set(data.map((item) => item.section))]
  return (
    <section className="mt-6 rounded-lg border border-gray-200 p-6">
      <h2 className="text-lg font-semibold">IPO checklist</h2>
      <p className="mt-1 text-gray-600">
        Rules of thumb from your evaluation framework. They point to what deserves a closer look and are not a
        recommendation to apply or stay away.
      </p>
      {sections.map((section) => (
        <div key={section} className="mt-5">
          <h3 className="border-b border-gray-300 pb-1 text-sm font-semibold text-gray-600">{section}</h3>
          <ul className="divide-y divide-gray-100">
            {data
              .filter((item) => item.section === section)
              .map((item) => (
                <Item key={item.name} item={item} />
              ))}
          </ul>
        </div>
      ))}
    </section>
  )
}
