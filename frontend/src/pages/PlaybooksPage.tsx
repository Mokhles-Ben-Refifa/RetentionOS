import { useEffect, useState } from "react";
import { BookOpen, FileText } from "lucide-react";
import { api } from "../lib/api";
import type { PlaybookDoc } from "../types/api";

export default function PlaybooksPage() {
  const [docs, setDocs] = useState<PlaybookDoc[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .playbooks()
      .then((res) => {
        setDocs(res);
        if (res.length > 0) setSelected(res[0].filename);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const currentDoc = docs.find((d) => d.filename === selected);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          Retention Playbooks (RAG Knowledge Base)
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Policy documents indexed into ChromaDB (<code className="text-indigo-300">gemini-embedding-001</code>) and enforced by the Critic Guardrail.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-4">
        <div className="space-y-2">
          {docs.map((doc) => {
            const active = doc.filename === selected;
            return (
              <button
                key={doc.filename}
                onClick={() => setSelected(doc.filename)}
                className={`flex w-full items-start gap-3 rounded-xl border p-3.5 text-left transition ${
                  active
                    ? "border-indigo-500/50 bg-indigo-600/15 text-white"
                    : "border-slate-800 bg-slate-900/60 text-slate-300 hover:bg-slate-800/70"
                }`}
              >
                <FileText className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
                <div>
                  <p className="text-sm font-semibold">{doc.title}</p>
                  <p className="mt-0.5 font-mono text-xs text-slate-400">{doc.filename}</p>
                </div>
              </button>
            );
          })}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 lg:col-span-3">
          {currentDoc ? (
            <div>
              <div className="mb-4 flex items-center gap-2 border-b border-slate-800 pb-3 text-sm font-medium text-indigo-300">
                <BookOpen className="h-4 w-4" />
                {currentDoc.filename}
              </div>
              <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-200">
                {currentDoc.content}
              </pre>
            </div>
          ) : (
            <p className="text-sm text-slate-400">Loading playbook documents...</p>
          )}
        </div>
      </div>
    </div>
  );
}
