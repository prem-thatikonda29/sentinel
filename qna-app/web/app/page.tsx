"use client"

import { useRef, useState } from "react"
import { FileText, Gauge, UploadSimple } from "@phosphor-icons/react"
import {
  Conversation,
  ConversationContent,
  ConversationEmptyState,
  ConversationScrollButton,
} from "@/components/ai-elements/conversation"
import { Message, MessageContent } from "@/components/ai-elements/message"
import {
  PromptInput,
  PromptInputBody,
  PromptInputFooter,
  PromptInputSubmit,
  PromptInputTextarea,
  PromptInputTools,
} from "@/components/ai-elements/prompt-input"
import { Source, Sources, SourcesContent, SourcesTrigger } from "@/components/ai-elements/sources"
import { Suggestion } from "@/components/ai-elements/suggestion"
import { CitedText } from "@/components/app/cited-text"
import { StageStatus, useStage } from "@/components/app/stage-status"
import { GatewaySettings } from "@/components/app/gateway-settings"
import { Button } from "@/components/ui/button"
import { ResearchReport, type ResearchReportSection } from "@/components/ui/research-report"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { api, type Answer, type DocInfo, type Summary } from "@/lib/api"

type Turn = { id: number; q: string; a?: Answer; error?: string }
type Mode = "short" | "detailed"
type Entry = { info: DocInfo; summaries: Partial<Record<Mode, Summary>>; turns: Turn[] }
type Loading = { kind: Mode | "upload"; docId?: string } | null

const SUGGESTIONS = [
  "What problem does this document address?",
  "Which methods or datasets does it use?",
  "What are the main results?",
  "What limitations does it mention?",
]

/** Turn the model's bullet list into report blocks. */
function toSections(detailed: Summary): ResearchReportSection[] {
  const lines = detailed.summary.split("\n").map((l) => l.trim()).filter(Boolean)
  const marker = /^([-*•]|\d+\.)\s+/
  const bullets = lines.filter((l) => marker.test(l)).map((l) => l.replace(marker, ""))
  const blocks: ResearchReportSection["blocks"] =
    bullets.length >= 3 ? [{ type: "list", items: bullets }] : lines.map((text) => ({ type: "p" as const, text }))
  return [
    { id: "summary", title: "Detailed summary", blocks },
    {
      id: "processing",
      title: "How this was produced",
      blocks: [
        `The document is ${detailed.tokens.toLocaleString()} tokens. It was split into ${detailed.chunks} ${
          detailed.chunks === 1 ? "chunk" : "chunks"
        } to fit the model window, summarized in ${detailed.levels} ${
          detailed.levels === 1 ? "pass" : "passes"
        }, and finished in ${detailed.seconds} seconds.`,
      ],
    },
  ]
}

const SECTIONS = [
  { id: "app", label: "Application" },
  { id: "gateway", label: "Gateway" },
] as const

/** Top-level shell for the workspace and gateway configuration. */
export default function Home() {
  const [section, setSection] = useState<(typeof SECTIONS)[number]["id"]>("app")
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="flex h-[3.25rem] shrink-0 items-center gap-6 border-b border-border px-5">
        <span className="font-heading text-sm font-semibold tracking-tight">Document Q&amp;A</span>
        <nav aria-label="Sections" className="flex gap-1">
          {SECTIONS.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => setSection(s.id)}
              aria-current={section === s.id ? "page" : undefined}
              className={`rounded-md px-3 py-1.5 text-sm transition-colors focus-visible:outline-2 focus-visible:outline-ring ${
                section === s.id ? "bg-muted font-medium text-foreground" : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {s.label}
            </button>
          ))}
        </nav>
      </header>
      {/* The workspace stays mounted so an uploaded document and its chat survive switching sections. */}
      <div className={section === "app" ? "contents" : "hidden"}>
        <Workspace />
      </div>
      {section === "gateway" && <GatewaySettings />}
    </div>
  )
}

function Workspace() {
  const [library, setLibrary] = useState<Record<string, Entry>>({})
  const [activeId, setActiveId] = useState<string | null>(null)
  const [loading, setLoading] = useState<Loading>(null)
  const [uploadTotal, setUploadTotal] = useState(0)
  const [uploadIndex, setUploadIndex] = useState(1)
  const [error, setError] = useState<string | null>(null)
  const [asking, setAsking] = useState<string | null>(null)
  const [view, setView] = useState("chat")
  const fileRef = useRef<HTMLInputElement>(null)
  const nextId = useRef(1)

  const docIds = Object.keys(library)
  const docs = docIds.map((id) => library[id].info)
  const active: Entry | null =
    (activeId ? library[activeId] : undefined) ?? (docIds.length ? library[docIds[0]] : null) ?? null
  const doc = active?.info ?? null
  const summaries = active?.summaries ?? {}
  const turns = active?.turns ?? []

  async function uploadFiles(files: FileList | File[]) {
    const list = Array.from(files)
    if (!list.length) return
    setError(null)
    setLoading({ kind: "upload" })
    setUploadTotal(list.length)
    setUploadIndex(1)
    const failures: string[] = []
    let firstId: string | null = null
    for (const f of list) {
      try {
        const info = await api.upload(f)
        firstId ??= info.id
        setLibrary((prev) => {
          const next: Record<string, Entry> = {}
          for (const [id, entry] of Object.entries(prev)) {
            if (entry.info.name !== info.name) next[id] = entry
          }
          next[info.id] = { info, summaries: {}, turns: [] }
          return next
        })
      } catch (e) {
        failures.push(`${f.name}: ${e instanceof Error ? e.message : String(e)}`)
      } finally {
        setUploadIndex((i) => Math.min(i + 1, list.length))
      }
    }
    if (failures.length) setError(failures.join("; "))
    setLoading(null)
    if (firstId) {
      setActiveId(firstId)
      setView("chat")
      void loadSummary(firstId, "short")
    }
  }

  async function loadSummary(id: string, mode: Mode) {
    setLoading({ kind: mode, docId: id })
    try {
      const s = await api.summarize(id, mode)
      if (mode === "short") void api.warmIndex(id) // index after the summary, so they never compete
      setLibrary((prev) =>
        prev[id] ? { ...prev, [id]: { ...prev[id], summaries: { ...prev[id].summaries, [mode]: s } } } : prev,
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading((cur) => (cur?.kind === mode && cur.docId === id ? null : cur))
    }
  }

  async function ask(question: string) {
    if (!doc || !question.trim() || asking) return
    const target = doc.id
    const id = nextId.current++
    setLibrary((prev) =>
      prev[target]
        ? { ...prev, [target]: { ...prev[target], turns: [...prev[target].turns, { id, q: question.trim() }] } }
        : prev,
    )
    setAsking(target)
    const patch = (fn: (t: Turn) => Turn) =>
      setLibrary((prev) =>
        prev[target]
          ? { ...prev, [target]: { ...prev[target], turns: prev[target].turns.map((t) => (t.id === id ? fn(t) : t)) } }
          : prev,
      )
    try {
      const a = await api.ask(target, question.trim())
      patch((t) => ({ ...t, a }))
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e)
      patch((t) => ({ ...t, error: message }))
    }
    setAsking((cur) => (cur === target ? null : cur))
  }

  function changeView(next: string) {
    setView(next)
    const detailedBusy = loading?.kind === "detailed" && loading.docId === doc?.id
    if (next === "report" && doc && !summaries.detailed && !detailedBusy) {
      void loadSummary(doc.id, "detailed")
    }
  }

  const picker = (
    <input
      ref={fileRef}
      type="file"
      accept=".pdf,.txt"
      multiple
      className="hidden"
      onChange={(e) => {
        if (e.target.files?.length) void uploadFiles(e.target.files)
        e.target.value = ""
      }}
    />
  )

  const shortStage = useStage(doc?.id ?? null, "short", loading?.kind === "short" && loading.docId === doc?.id)
  const detailedStage = useStage(
    doc?.id ?? null,
    "detailed",
    loading?.kind === "detailed" && loading.docId === doc?.id,
  )
  const askStage = useStage(doc?.id ?? null, "ask", !!doc && asking === doc.id)
  const uploadLabel = `Reading file ${uploadIndex} of ${uploadTotal}`

  /* ---------------------------------- empty state ---------------------------------- */
  if (!doc) {
    return (
      <main className="mx-auto flex min-h-[calc(100dvh-3.25rem)] w-full max-w-5xl flex-col justify-center gap-10 px-4 py-16 md:px-8">
        <div className="max-w-xl">
          <h1 className="text-4xl font-semibold tracking-tight text-balance md:text-5xl">
            Upload a paper, then ask it anything.
          </h1>
          <p className="mt-4 max-w-[52ch] text-base leading-relaxed text-muted-foreground">
            Get a short summary, a detailed report, and answers that cite the exact passages they came from.
          </p>
        </div>

        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={loading?.kind === "upload"}
          className="group flex max-w-xl items-center gap-4 rounded-2xl border border-dashed border-border bg-card p-5 text-left transition-colors hover:border-foreground/30 hover:bg-accent/40 focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-60"
        >
          <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-muted text-foreground">
            <UploadSimple size={22} weight="regular" />
          </span>
          <span className="min-w-0">
            <span className="block font-medium">
              {loading?.kind === "upload"
                ? uploadLabel
                : "Choose PDF or text files"}
            </span>
            <span className="block text-sm text-muted-foreground">
              Select several at once. Long files are split to fit the model window.
            </span>
          </span>
        </button>
        {error && (
          <p role="alert" className="max-w-xl text-sm text-destructive">
            {error}
          </p>
        )}
        {picker}
      </main>
    )
  }

  /* ---------------------------------- workspace ---------------------------------- */
  const pct = Math.min(100, Math.round((doc.tokens / doc.context_limit) * 100))
  const short = summaries.short
  const detailed = summaries.detailed

  return (
    <div className="grid min-h-[calc(100dvh-3.25rem)] grid-cols-1 lg:h-[calc(100dvh-3.25rem)] lg:grid-cols-[22rem_minmax(0,1fr)]">
      {/* Sidebar */}
      <aside className="flex flex-col gap-6 border-b border-border p-5 lg:overflow-y-auto lg:border-r lg:border-b-0">
        <div className="flex items-start gap-3">
          <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-muted">
            <FileText size={18} />
          </span>
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium" title={doc.name}>
              {doc.name}
            </p>
            <p className="text-xs text-muted-foreground tabular-nums">
              {doc.words.toLocaleString()} words, {doc.tokens.toLocaleString()} tokens
            </p>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => fileRef.current?.click()}
            disabled={loading?.kind === "upload"}
          >
            Add files
          </Button>
        </div>

        {docs.length > 1 && (
          <section aria-label="Documents" className="space-y-1.5">
            <p className="text-xs text-muted-foreground">{docs.length} documents</p>
            <ul className="space-y-1">
              {docs.map((d) => {
                const isActive = d.id === doc.id
                return (
                  <li key={d.id}>
                    <button
                      type="button"
                      onClick={() => setActiveId(d.id)}
                      aria-current={isActive ? "true" : undefined}
                      className={`w-full rounded-md px-2 py-1.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-ring ${
                        isActive ? "bg-muted font-medium text-foreground" : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      <span className="block truncate text-sm">{d.name}</span>
                      <span className="block text-xs tabular-nums">{d.words.toLocaleString()} words</span>
                    </button>
                  </li>
                )
              })}
            </ul>
          </section>
        )}

        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <Gauge size={14} /> Context window
            </span>
            <span className="tabular-nums">{doc.context_limit.toLocaleString()} tokens</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-muted">
            <div className="h-full rounded-full bg-emerald-600" style={{ width: `${pct}%` }} />
          </div>
          <p className="text-xs text-muted-foreground text-pretty">
            {doc.fits_in_context
              ? "Fits in one pass."
              : `Too long for one pass. It is split into ${doc.windows_needed} sections and merged.`}
          </p>
        </div>

        <section aria-labelledby="short-heading" className="space-y-3">
          <h2 id="short-heading" className="text-sm font-medium">
            Summary
          </h2>
          {short ? (
            <>
              <p className="text-[15px] leading-7 text-pretty">{short.summary}</p>
              <p className="text-xs text-muted-foreground tabular-nums">
                {short.chunks} {short.chunks === 1 ? "chunk" : "chunks"}, {short.seconds}s
              </p>
            </>
          ) : loading?.kind === "upload" || (loading?.kind === "short" && loading.docId === doc.id) ? (
            <StageStatus
              {...(shortStage ?? {})}
              fallback={loading?.kind === "upload" ? uploadLabel : "Writing summary"}
              group={loading?.kind === "upload" ? "upload" : "summary"}
              skeleton
            />
          ) : (
            <Button variant="outline" size="sm" onClick={() => void loadSummary(doc.id, "short")}>
              Write summary
            </Button>
          )}
        </section>

        {error && (
          <p role="alert" className="text-sm text-destructive text-pretty">
            {error}
          </p>
        )}
        {picker}
      </aside>

      {/* Main */}
      <main className="flex min-h-[75dvh] min-w-0 flex-col lg:min-h-0">
        <Tabs value={view} onValueChange={(v) => changeView(String(v))} className="flex min-h-0 flex-1 flex-col gap-0">
          <div className="border-b border-border px-5 py-3">
            <TabsList>
              <TabsTrigger value="chat">Ask</TabsTrigger>
              <TabsTrigger value="report">Detailed report</TabsTrigger>
            </TabsList>
          </div>

          <TabsContent value="chat" className="flex min-h-0 flex-1 flex-col">
            <Conversation className="min-h-0 flex-1">
              <ConversationContent className="mx-auto w-full max-w-3xl gap-8 px-5 py-8">
                {turns.length === 0 && (
                  <ConversationEmptyState title="" description="" className="items-start p-0 text-left">
                    <div className="space-y-4 text-left">
                      <div className="space-y-1">
                        <h3 className="text-lg font-medium">Ask about this document</h3>
                        <p className="max-w-[52ch] text-sm text-muted-foreground text-pretty">
                          Answers cite the passages they came from. Questions the document cannot answer are flagged.
                        </p>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {SUGGESTIONS.map((s) => (
                          <Suggestion key={s} suggestion={s} onClick={(q) => void ask(q)} />
                        ))}
                      </div>
                    </div>
                  </ConversationEmptyState>
                )}

                {turns.map((t) => (
                  <div key={t.id} className="flex flex-col gap-5">
                    <Message from="user">
                      <MessageContent>{t.q}</MessageContent>
                    </Message>
                    <Message from="assistant">
                      <MessageContent className="w-full max-w-none">
                        {t.error ? (
                          <p role="alert" className="text-sm text-destructive">
                            {t.error}
                          </p>
                        ) : !t.a ? (
                          <StageStatus {...(askStage ?? {})} fallback="Searching the document" group="search" />
                        ) : t.a.grounded ? (
                          <div className="space-y-3">
                            <CitedText text={t.a.answer} sources={t.a.sources} />
                            <Sources>
                              <SourcesTrigger count={t.a.sources.length} />
                              <SourcesContent>
                                {t.a.sources.map((s, i) => (
                                  <Source key={s.chunk} href="#" onClick={(e) => e.preventDefault()}>
                                    <span className="text-xs text-muted-foreground tabular-nums">{i + 1}</span>
                                    <span className="line-clamp-2 text-xs leading-5 text-muted-foreground">{s.text}</span>
                                  </Source>
                                ))}
                              </SourcesContent>
                            </Sources>
                          </div>
                        ) : (
                          <div className="space-y-1">
                            <p className="text-[15px] leading-7">{t.a.answer}</p>
                            <p className="text-xs text-muted-foreground">
                              Best match was {Math.round(t.a.top_similarity * 100)}%, not enough for a confident answer.
                            </p>
                          </div>
                        )}
                      </MessageContent>
                    </Message>
                  </div>
                ))}
              </ConversationContent>
              <ConversationScrollButton />
            </Conversation>

            <div className="mx-auto w-full max-w-3xl px-5 pb-5">
              <PromptInput onSubmit={({ text }) => ask(text)}>
                <PromptInputBody>
                  <PromptInputTextarea placeholder="Ask a question about this document" aria-label="Question" />
                </PromptInputBody>
                <PromptInputFooter>
                  <PromptInputTools>
                    <span className="px-1 text-xs text-muted-foreground">Enter to send, Shift+Enter for a new line</span>
                  </PromptInputTools>
                  <PromptInputSubmit status={asking === doc.id ? "submitted" : "ready"} />
                </PromptInputFooter>
              </PromptInput>
            </div>
          </TabsContent>

          <TabsContent value="report" className="min-h-0 flex-1 overflow-y-auto">
            <div className="px-5 py-10 md:px-10">
              {detailed ? (
                <ResearchReport
                  title={doc.name.replace(/\.[^.]+$/, "")}
                  dek={short?.summary}
                  sections={toSections(detailed)}
                  sources={[]}
                  filename={doc.name.replace(/\.[^.]+$/, "")}
                />
              ) : (
                <div className="max-w-[68ch] space-y-3">
                  <StageStatus
                    {...(detailedStage ?? {})}
                    fallback="Writing the detailed report"
                    group="summary"
                    skeleton
                  />
                  <p className="pt-2 text-sm text-muted-foreground">
                    Long documents take a minute because each section is summarized separately.
                  </p>
                </div>
              )}
            </div>
          </TabsContent>
        </Tabs>
      </main>
    </div>
  )
}
