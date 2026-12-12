export const API = process.env.NEXT_PUBLIC_API ??
  (typeof window !== "undefined" && window.location.port !== "3000" ? window.location.origin : "http://localhost:8000")

export type GatewayStatus = {
  enabled: boolean
  url: string | null
  source: "session" | "environment" | "none"
}

export type DocInfo = {
  id: string
  name: string
  words: number
  tokens: number
  context_limit: number
  fits_in_context: boolean
  windows_needed: number
}

export type Source = { chunk: number; score: number; text: string }

export type Answer = {
  answer: string
  grounded: boolean
  top_similarity: number
  sources: Source[]
}

export type Summary = {
  summary: string
  chunks: number
  levels: number
  tokens: number
  seconds: number
}

export type Progress = {
  stage: string
  done: number | null
  total: number | null
  detail: string | null
  finished: boolean
  elapsed: number
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API}${path}`, init)
  } catch {
    throw new Error("Cannot reach the server. Is it running on port 8000?")
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail ?? res.statusText)
  }
  return res.json()
}

export const api = {
  getGateway() {
    return call<GatewayStatus>("/gateway")
  },
  setGateway(url: string, api_key: string) {
    return call<GatewayStatus>("/gateway", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, api_key }),
    })
  },
  resetGateway() {
    return call<GatewayStatus>("/gateway", { method: "DELETE" })
  },
  upload(file: File) {
    const form = new FormData()
    form.append("file", file)
    return call<DocInfo>("/upload", { method: "POST", body: form })
  },
  summarize(id: string, mode: "short" | "detailed") {
    return call<Summary>(`/docs/${id}/summarize?mode=${mode}`, { method: "POST" })
  },
  ask(id: string, question: string) {
    return call<Answer>(`/docs/${id}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    })
  },
  progress(id: string, mode: "short" | "detailed" | "ask", signal?: AbortSignal) {
    return fetch(`${API}/docs/${id}/progress?mode=${mode}`, { signal })
      .then((res) => (res.ok ? (res.json() as Promise<Progress>) : null))
      .catch(() => null)
  },
  /** Fire-and-forget: build the retrieval index early so the first question is fast. */
  warmIndex(id: string) {
    return fetch(`${API}/docs/${id}/index`, { method: "POST" }).catch(() => null)
  },
}
