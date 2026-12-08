// Thin wrapper over fetch for the backend API. All calls go through the Vite /api proxy.

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`/api/v1${path}`)
  if (!response.ok) {
    throw new Error(`GET ${path} failed: ${response.status}`)
  }
  return response.json() as Promise<T>
}

export type DbHealth = {
  status: 'ok' | 'degraded' | 'error'
  database: string
  pgvector?: string | null
}
