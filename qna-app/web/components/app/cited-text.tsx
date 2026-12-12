"use client"

import { Fragment } from "react"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import type { Source } from "@/lib/api"

/**
 * Renders an answer and turns "[2]" markers into chips that preview the retrieved passage.
 * Passage numbers are 1-based and match the order of `sources`.
 */
export function CitedText({ text, sources }: { text: string; sources: Source[] }) {
  const parts = text.split(/(\[\d+\](?:\[\d+\])*)/g)
  return (
    <p className="text-[15px] leading-7 text-pretty">
      {parts.map((part, i) => {
        const nums = part.match(/\d+/g)
        if (!/^\[\d+\]/.test(part) || !nums) return <Fragment key={i}>{part}</Fragment>
        return (
          <Fragment key={i}>
            {nums.map((n) => {
              const src = sources[Number(n) - 1]
              if (!src) return null
              return (
                <HoverCard key={n}>
                  <HoverCardTrigger
                    render={
                      <button
                        type="button"
                        aria-label={`Passage ${n}`}
                        className="mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-md bg-muted px-1 align-baseline text-xs font-medium tabular-nums text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:outline-2 focus-visible:outline-ring"
                      />
                    }
                  >
                    {n}
                  </HoverCardTrigger>
                  <HoverCardContent className="w-80 text-sm" side="top">
                    <p className="mb-1 text-xs font-medium text-muted-foreground">
                      Passage {n}, match {Math.round(src.score * 100)}%
                    </p>
                    <p className="line-clamp-6 leading-6 text-pretty">{src.text}</p>
                  </HoverCardContent>
                </HoverCard>
              )
            })}
          </Fragment>
        )
      })}
    </p>
  )
}
