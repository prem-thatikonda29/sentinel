import type { Metadata } from "next"
import { Geist, Geist_Mono, Outfit } from "next/font/google"
import { TooltipProvider } from "@/components/ui/tooltip"
import "./globals.css"

// Sans-serif pair: Geist for the interface, Outfit for headings. Mono is only for code.
const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] })
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] })
const outfit = Outfit({ variable: "--font-outfit", subsets: ["latin"] })

export const metadata: Metadata = {
  title: "Document Q&A",
  description: "Summarize a document and ask questions about it",
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} ${outfit.variable} h-full antialiased`}
      style={{ colorScheme: "light" }}
    >
      <body className="min-h-full bg-background font-sans text-foreground">
        <TooltipProvider>{children}</TooltipProvider>
      </body>
    </html>
  )
}
