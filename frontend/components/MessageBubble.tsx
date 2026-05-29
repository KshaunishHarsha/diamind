"use client";

import { useState } from "react";
import { ChevronDown, ChevronUp, Filter } from "lucide-react";
import { SourceCard } from "./SourceCard";
import type { Message } from "@/types";

function FiltersChips({ filters }: { filters: Record<string, unknown> }) {
  const [open, setOpen] = useState(false);
  const entries = Object.entries(filters);
  if (entries.length === 0) return null;

  return (
    <div className="mt-2">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1 text-[11px] text-slate-500 hover:text-slate-400 transition-colors"
      >
        <Filter className="w-3 h-3" />
        {entries.length} filter{entries.length !== 1 ? "s" : ""} applied
        {open ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
      </button>
      {open && (
        <pre className="mt-1.5 px-3 py-2 rounded-md bg-slate-900/60 border border-slate-700/50
                        text-[10px] font-mono text-slate-400 overflow-x-auto">
          {JSON.stringify(filters, null, 2)}
        </pre>
      )}
    </div>
  );
}

export function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const sources = message.sources ?? [];

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] px-4 py-2.5 rounded-2xl rounded-tr-sm
                        bg-blue-600 text-white text-sm leading-relaxed">
          {message.content}
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] space-y-2">
        {/* Gem avatar + answer */}
        <div className="flex items-start gap-2.5">
          <div className="flex-shrink-0 w-7 h-7 rounded-full bg-amber-500/20 border border-amber-500/30
                          flex items-center justify-center mt-0.5">
            <span className="text-sm">💎</span>
          </div>
          <div className="flex-1 px-4 py-3 rounded-2xl rounded-tl-sm
                          bg-slate-800 border border-slate-700/60
                          text-sm text-slate-100 leading-relaxed whitespace-pre-wrap">
            {message.content}

            {/* Filters */}
            {message.filters && <FiltersChips filters={message.filters} />}

            {/* Sources toggle */}
            {sources.length > 0 && (
              <button
                onClick={() => setSourcesOpen((v) => !v)}
                className="mt-3 flex items-center gap-1.5 text-[11px] text-slate-500
                           hover:text-slate-300 transition-colors"
              >
                {sourcesOpen ? (
                  <ChevronUp className="w-3 h-3" />
                ) : (
                  <ChevronDown className="w-3 h-3" />
                )}
                {sources.length} source{sources.length !== 1 ? "s" : ""}
              </button>
            )}
          </div>
        </div>

        {/* Sources */}
        {sourcesOpen && sources.length > 0 && (
          <div className="ml-9 space-y-1.5">
            {sources.map((src, i) => (
              <SourceCard key={src.id} source={src} index={i + 1} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}