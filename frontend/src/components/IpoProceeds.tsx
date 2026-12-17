import { useState, type FormEvent } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { apiGet, ApiError, pageLabel, type Offer, type ProceedsSlice } from '../services/api'

// A category keeps its colour in every company. Money without a stated purpose is grey.
// `ink` is the text colour that stays readable on the fill.
const CATEGORIES: Record<string, { label: string; color: string; ink: string }> = {
  expansion: { label: 'Expansion', color: '#257de0', ink: '#ffffff' },
  technology: { label: 'Technology', color: '#00b894', ink: '#191919' },
  acquisitions: { label: 'Acquisitions', color: '#f2a600', ink: '#191919' },
  working_capital: { label: 'Working capital', color: '#ee7fac', ink: '#191919' },
  running_costs: { label: 'Running costs', color: '#008a17', ink: '#ffffff' },
  debt_repayment: { label: 'Loan repayment', color: '#6a4ce2', ink: '#ffffff' },
  other: { label: 'Other', color: '#666666', ink: '#ffffff' },
  general: { label: 'General purposes and issue costs', color: '#b5b5b5', ink: '#191919' },
  existing_shareholders: { label: 'Existing shareholders', color: '#f47230', ink: '#191919' },
}
const ORDER = Object.keys(CATEGORIES)

const SOURCE: Record<ProceedsSlice['source'], string> = {
  printed: 'Printed in the RHP',
  calculated: 'Calculated',
  not_stated: 'Not stated',
}

const crore = (value: number | null) =>
  value === null ? 'Not stated' : `₹${value.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} crore`
const percent = (value: number) => `${value < 1 ? value.toFixed(1) : Math.round(value)}%`

type Part = { category: string; percent: number; amount: number | null }

/** One block per category, in a fixed order. Empty when the shares of the whole are not known. */
function toParts(slices: ProceedsSlice[]): Part[] {
  if (slices.some((s) => s.percent === null)) return []
  return ORDER.flatMap((category) => {
    const own = slices.filter((s) => s.category === category)
    const total = own.reduce((sum, s) => sum + (s.percent ?? 0), 0)
    if (total <= 0) return []
    const amount = own.some((s) => s.amount_crore === null)
      ? null
      : own.reduce((sum, s) => sum + (s.amount_crore ?? 0), 0)
    return [{ category, percent: total, amount }]
  })
}

function SplitBar({ parts }: { parts: Part[] }) {
  const describe = (p: Part) =>
    `${CATEGORIES[p.category].label}: ${percent(p.percent)}${p.amount === null ? '' : `, ${crore(p.amount)}`}`
  return (
    <figure className="mt-5">
      <div className="flex h-7 gap-0.5" role="group" aria-label={`Where the money goes. ${parts.map(describe).join('. ')}`}>
        {parts.map((p, i) => {
          const { color, ink } = CATEGORIES[p.category]
          return (
            <div
              key={p.category}
              tabIndex={0}
              aria-label={describe(p)}
              className="group relative flex min-w-1 items-center rounded text-sm font-medium outline-offset-2"
              style={{ flexGrow: p.percent, flexBasis: 0, background: color, color: ink }}
            >
              {p.percent >= 9 && <span className="pl-2">{percent(p.percent)}</span>}
              <span
                className={`pointer-events-none absolute bottom-full z-10 mb-2 hidden rounded bg-gray-900 px-2 py-1 text-xs whitespace-nowrap text-white group-hover:block group-focus:block ${
                  i >= parts.length / 2 ? 'right-0' : 'left-0'
                }`}
              >
                {describe(p)}
              </span>
            </div>
          )
        })}
      </div>
      <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-gray-700">
        {parts.map((p) => (
          <span key={p.category} className="flex items-center gap-2">
            <span className="h-3 w-3 rounded-sm" style={{ background: CATEGORIES[p.category].color }} />
            {CATEGORIES[p.category].label}
            {p.percent < 9 && ` (${percent(p.percent)})`}
          </span>
        ))}
      </figcaption>
    </figure>
  )
}

function headline(offer: Offer): string {
  if (!offer.has_fresh_issue) return 'The company receives nothing. All the money goes to shareholders who are selling.'
  if (!offer.has_offer_for_sale) return 'All the money goes to the company. No existing shareholder is selling in this IPO.'
  return 'The money is split between the company and existing shareholders who are selling.'
}

type Props = {
  documentId: number
  appliedPrice: string // shared with the checklist
  onApplyPrice: (price: string) => void
}

export default function IpoProceeds({ documentId, appliedPrice, onApplyPrice }: Props) {
  const [price, setPrice] = useState(appliedPrice)
  const { data: offer, error, isPending } = useQuery({
    queryKey: ['offer', documentId, appliedPrice],
    queryFn: () => apiGet<Offer>(`/documents/${documentId}/offer${appliedPrice && `?issue_price=${appliedPrice}`}`),
    placeholderData: keepPreviousData, // keeps the section on screen while a new price loads
    retry: false,
  })

  const apply = (event: FormEvent) => {
    event.preventDefault()
    onApplyPrice(price)
  }

  if (isPending) return <p className="mt-6 text-gray-500">Loading…</p>
  const badPrice = error instanceof ApiError && error.status === 422
  if (!offer && !badPrice) {
    const missing = error instanceof ApiError && error.status === 404
    return (
      <p className="mt-6 text-gray-600">
        {missing
          ? 'No offer details were found in this document. If it was processed before this section existed, run the extraction again.'
          : `Could not load this section: ${error?.message}`}
      </p>
    )
  }

  const parts = offer && !badPrice ? toParts(offer.slices) : []
  return (
    <section className="mt-6 rounded-lg border border-gray-200 p-6">
      <h2 className="text-lg font-semibold">Where the IPO money goes</h2>
      {offer && !badPrice && <p className="mt-1 text-gray-600">{headline(offer)}</p>}

      <form onSubmit={apply} className="mt-4 flex flex-wrap items-center gap-3 text-sm">
        <label htmlFor="issue-price">Share price (₹)</label>
        <input
          id="issue-price"
          type="number"
          min="0.01"
          step="any"
          value={price}
          onChange={(e) => setPrice(e.target.value)}
          className="w-28 rounded border border-gray-300 px-2 py-1"
        />
        <button type="submit" className="rounded bg-gray-900 px-3 py-1 text-white">
          Calculate
        </button>
        <span className="text-gray-500">
          {offer && !offer.needs_price && !offer.issue_price
            ? 'Enter the announced price to see the valuation in the checklist below.'
            : 'The RHP leaves the price blank. Enter the announced one to see amounts, percentages and the valuation.'}
        </span>
      </form>
      {badPrice && (
        <p role="alert" className="mt-3 text-sm text-red-700">
          {error.message}. Check the price.
        </p>
      )}

      {parts.length > 0 && <SplitBar parts={parts} />}
      {offer && !badPrice && (
        <>
          {offer.reason && !offer.needs_price && (
            <p className="mt-4 text-sm text-gray-600">Percentages cannot be worked out. {offer.reason}.</p>
          )}
          <div className="mt-5 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-gray-300 text-gray-500">
                <tr>
                  <th className="py-2 pr-4 font-medium">Use</th>
                  <th className="py-2 pr-4 text-right font-medium">Amount</th>
                  <th className="py-2 pr-4 text-right font-medium">% of total</th>
                  <th className="py-2 pr-4 font-medium">Source</th>
                  <th className="py-2 font-medium">Page</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100">
                {offer.slices.map((s, i) => (
                  <tr key={i} className="align-top">
                    <td className="py-2 pr-4">
                      <div className="font-medium">{CATEGORIES[s.category]?.label ?? s.category}</div>
                      <div className="text-gray-500">{s.description}</div>
                    </td>
                    <td className="py-2 pr-4 text-right whitespace-nowrap tabular-nums">{crore(s.amount_crore)}</td>
                    <td className="py-2 pr-4 text-right tabular-nums">{s.percent === null ? '–' : percent(s.percent)}</td>
                    <td className="py-2 pr-4 whitespace-nowrap text-gray-500">{SOURCE[s.source]}</td>
                    <td className="py-2 whitespace-nowrap text-gray-500">
                      {pageLabel(s)}
                    </td>
                  </tr>
                ))}
              </tbody>
              {offer.total_crore !== null && (
                <tfoot className="border-t border-gray-300 font-medium">
                  <tr>
                    <td className="py-2 pr-4">Total</td>
                    <td className="py-2 pr-4 text-right whitespace-nowrap tabular-nums">{crore(offer.total_crore)}</td>
                    <td className="py-2 pr-4 text-right tabular-nums">100%</td>
                    <td colSpan={2} />
                  </tr>
                </tfoot>
              )}
            </table>
          </div>
        </>
      )}
    </section>
  )
}
