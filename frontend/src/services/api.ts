// Thin wrapper over fetch for the backend API. All calls go through the Vite /api proxy.

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`/api/v1${path}`)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : `GET ${path} failed: ${response.status}`
    throw new ApiError(response.status, detail)
  }
  return response.json() as Promise<T>
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export type DbHealth = {
  status: 'ok' | 'degraded' | 'error'
  database: string
  pgvector?: string | null
}

export type DocumentSummary = {
  id: number
  original_filename: string
  processing_status: string
}

export type ProceedsSlice = {
  category: string
  description: string
  amount_crore: number | null
  percent: number | null
  source: 'printed' | 'calculated' | 'not_stated'
  page_number: number
  printed_page_label: string | null
}

export type ChecklistItem = {
  name: string
  section: string
  title: string
  status: 'meets' | 'watch' | 'outside' | 'needs_price' | 'not_available' | 'check_yourself'
  finding: string
  rule: string
  page_number: number | null
  printed_page_label: string | null
}

/** "121 (PDF 125)": the number printed on the page, then its position in the PDF file. */
export const pageLabel = (page: { page_number: number | null; printed_page_label: string | null }) =>
  page.printed_page_label ? `${page.printed_page_label} (PDF ${page.page_number})` : `PDF ${page.page_number}`

export type Offer = {
  has_fresh_issue: boolean
  has_offer_for_sale: boolean
  fresh_crore: number | null
  sale_crore: number | null
  total_crore: number | null
  issue_price: number | null
  needs_price: boolean
  reason: string | null
  slices: ProceedsSlice[]
}

export type Risk = {
  number: number
  heading: string
  text: string
  page_number: number
  printed_page_label: string | null
  confidence: number | null
}

export type RiskFactors = {
  total: number
  classified: boolean
  classifier: string | null
  reason: string | null
  categories: { category: string; count: number; risks: Risk[] }[]
  unclassified: Risk[]
}
