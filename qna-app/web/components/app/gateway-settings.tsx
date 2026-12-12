"use client"

import { useEffect, useRef, useState, type FormEvent } from "react"
import { ShieldCheck } from "@phosphor-icons/react"
import { Button } from "@/components/ui/button"
import { api, type GatewayStatus } from "@/lib/api"

const DEFAULT_URL = "http://127.0.0.1:8001"

export function GatewaySettings() {
  const [status, setStatus] = useState<GatewayStatus | null>(null)
  const [url, setUrl] = useState(DEFAULT_URL)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const keyRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    let active = true
    api.getGateway().then((result) => {
      if (!active) return
      setStatus(result)
      if (result.url) setUrl(result.url)
    }).catch((err: unknown) => {
      if (active) setError(err instanceof Error ? err.message : "Could not load gateway settings.")
    }).finally(() => {
      if (active) setBusy(false)
    })
    return () => { active = false }
  }, [])

  async function connect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const key = keyRef.current?.value ?? ""
    if (keyRef.current) keyRef.current.value = ""
    setBusy(true)
    setError(null)
    setNotice(null)
    try {
      const result = await api.setGateway(url.trim(), key)
      setStatus(result)
      setNotice("Gateway settings saved.")
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save gateway settings.")
    } finally {
      setBusy(false)
    }
  }

  async function reset() {
    setBusy(true)
    setError(null)
    setNotice(null)
    if (keyRef.current) keyRef.current.value = ""
    try {
      const result = await api.resetGateway()
      setStatus(result)
      setUrl(result.url ?? DEFAULT_URL)
      setNotice("Gateway disconnected for this server session.")
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not reset gateway settings.")
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-12 md:px-8">
      <div className="max-w-xl space-y-8">
        <div className="space-y-3">
          <span className="grid size-11 place-items-center rounded-xl bg-muted"><ShieldCheck size={22} /></span>
          <h1 className="text-3xl font-semibold tracking-tight">Gateway settings</h1>
          <p className="text-sm leading-6 text-muted-foreground">
            Connect the application to a separately running security gateway. The gateway must be running before you connect.
          </p>
        </div>

        <section aria-label="Gateway status" className="rounded-xl border border-border bg-card p-5">
          <p className="text-sm font-medium">Gateway status</p>
          <p className="mt-1 text-sm text-muted-foreground" aria-live="polite">
            {busy ? "Loading gateway settings..." : status ? (status.enabled ? `Enabled (${status.source})${status.url ? `: ${status.url}` : ""}` : "Not configured") : "Status unavailable"}
          </p>
        </section>

        <form onSubmit={connect} className="space-y-5">
          <div className="space-y-2">
            <label htmlFor="gateway-url" className="text-sm font-medium">Gateway URL</label>
            <input id="gateway-url" type="url" required value={url} onChange={(e) => setUrl(e.target.value)} disabled={busy} className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-60" />
          </div>
          <div className="space-y-2">
            <label htmlFor="gateway-key" className="text-sm font-medium">API key</label>
            <input id="gateway-key" ref={keyRef} type="password" autoComplete="off" required disabled={busy} className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-60" />
            <p className="text-xs leading-5 text-muted-foreground">The key is cleared from this form on submit and is not stored in browser storage.</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button type="submit" disabled={busy}>{busy ? "Working..." : "Save gateway"}</Button>
            <Button type="button" variant="outline" disabled={busy} onClick={() => void reset()}>Disconnect</Button>
          </div>
        </form>
        {notice && <p role="status" className="text-sm text-foreground">{notice}</p>}
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        <div className="space-y-2 text-sm leading-6 text-muted-foreground">
          <p>Settings entered here last only for this server session. Disconnecting disables the gateway until you reconnect or restart the server; environment configuration may apply after a restart.</p>
          <p>Documents uploaded without gateway protection must be uploaded again to be screened.</p>
        </div>
      </div>
    </main>
  )
}
