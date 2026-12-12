"use client"

import { useEffect, useState } from "react"
import { api, type Progress } from "@/lib/api"
import { Skeleton } from "@/components/ui/skeleton"

type StageMode = "short" | "detailed" | "ask"
type Group = "summary" | "search" | "upload"

const POLL_MS = 600
const ROTATE_MS = 2500

const PHRASES: Record<Group, string[]> = {
  summary: [
    "condensing the section",
    "pulling out the key claims",
    "stitching the sections together",
    "keeping names and numbers intact",
  ],
  search: [
    "checking the answer against the passages",
    "ranking the closest passages",
    "matching your question to the text",
  ],
  upload: ["extracting the text", "counting tokens", "checking the page layout"],
}

/** Human label for a server-reported stage; `fallback` covers "no stage yet" and unknown stages. */
export function stageLabel(
  stage: string | null | undefined,
  done: number | null | undefined,
  total: number | null | undefined,
  detail: string | null | undefined,
  fallback: string,
): string {
  switch (stage) {
    case "chunking":
      return total && total > 1 ? `Splitting the document into ${total} sections` : "Reading the whole document"
    case "summarising":
      return `Summarising section ${done ?? 0} of ${total ?? "?"}`
    case "merging":
      return `Merging section summaries (round ${detail ?? 1})`
    case "finalising":
      return "Writing the final summary"
    case "indexing":
      return `Embedding the document (${done ?? 0}/${total ?? "?"} chunks)`
    case "embedding":
      return "Embedding your question"
    case "answering":
      return "Writing the answer"
    default:
      return fallback
  }
}

/**
 * Polls the server's stage for one doc+mode while `active`. Keeps the last stage on null/failed
 * polls (so a restart or 404 never blanks the label) and resets only when the load ends.
 */
export function useStage(docId: string | null, mode: StageMode, active: boolean): Progress | null {
  const [progress, setProgress] = useState<Progress | null>(null)

  useEffect(() => {
    if (!active || !docId) return
    const controller = new AbortController()
    let inFlight = false
    const tick = async () => {
      if (inFlight) return
      inFlight = true
      const p = await api.progress(docId, mode, controller.signal)
      inFlight = false
      // a finished entry is a previous run's leftover; the render derives from `loading` anyway
      if (p && !p.finished && !controller.signal.aborted) setProgress(p)
    }
    void tick()
    const timer = setInterval(() => void tick(), POLL_MS)
    return () => {
      clearInterval(timer)
      controller.abort()
      setProgress(null)
    }
  }, [docId, mode, active])

  return progress
}

export function StageStatus({
  stage,
  done,
  total,
  detail,
  fallback,
  group,
  skeleton = false,
}: {
  stage?: string | null
  done?: number | null
  total?: number | null
  detail?: string | null
  fallback: string
  group: Group
  /** Show placeholder bars until the first stage arrives (first paint only). */
  skeleton?: boolean
}) {
  const [tick, setTick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setTick((n) => n + 1), ROTATE_MS)
    return () => clearInterval(t)
  }, [])
  const pool = PHRASES[group]
  const label = stageLabel(stage, done, total, detail, fallback)

  return (
    <div aria-busy="true" className="space-y-2">
      <div className="flex items-center gap-2 text-sm">
        <span className="size-2 shrink-0 animate-pulse rounded-full bg-foreground/60" aria-hidden="true" />
        <span className="font-medium tabular-nums" role="status">
          {label}
        </span>
      </div>
      <p aria-hidden="true" className="pl-4 text-xs text-muted-foreground">
        {pool[tick % pool.length]}…
      </p>
      {skeleton && !stage && (
        <div className="space-y-2 pt-1" aria-hidden="true">
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-[92%]" />
          <Skeleton className="h-4 w-[78%]" />
        </div>
      )}
    </div>
  )
}
