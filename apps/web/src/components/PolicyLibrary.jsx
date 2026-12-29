import { useState } from "react";
import { api } from "../api";
import { Markdown, Note, SectionHead, SourceNote, docName, highlight } from "./ui";

const EXAMPLES = [
  "Which buildings does BEPS cover, and are all-electric buildings exempt from the GHGI targets?",
  "What are the conditions for alternative compliance Paths A, B and C?",
  "How do reporting duties and the first target year differ for a 35,000 SF and a 250,000 SF building?",
  "In what order does the EPA Building Upgrade Manual recommend the five upgrade stages?",
  "What are the 2031-2035 GHGI targets for offices, hotels and K-12 schools?",
  "What is the 2030 penalty for office buildings under New York's Local Law 97?",
];

export default function PolicyLibrary() {
  const [q, setQ] = useState(EXAMPLES[0]);
  const [res, setRes] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState(null);

  async function ask(question = q) {
    setLoading(true); setErr(null); setQ(question);
    try { setRes(await api.qa(question, 5)); } catch (e) { setErr(e.message); } finally { setLoading(false); }
  }
  const terms = (res?.search_queries || []).join(" ").split(/\s+/);

  return (
    <div>
      <SectionHead no="03" title="Rulebook" />
      <div className="mt-6 grid gap-10 lg:grid-cols-[1fr_300px]">
        <div>
          <textarea rows={2} value={q} onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } }}
            className="display w-full resize-none border-0 border-b-2 border-ink bg-transparent p-0 pb-2 text-[clamp(1.5rem,2.6vw,2.2rem)] leading-tight placeholder:text-ink-faint focus:border-ember focus:outline-none focus:ring-0"
            placeholder="Ask the rulebook..." />
          <div className="mt-3 flex items-center justify-between">
            <span className="font-mono text-[10.5px] text-ink-faint">Answers quote the three source documents only. If they say nothing, the answer says so.</span>
            <button onClick={() => ask()} disabled={loading} className="btn-ink">{loading ? "Searching" : "Ask"} <span aria-hidden>→</span></button>
          </div>
        </div>
        <div>
          <div className="label border-b border-ink pb-1 text-ink">Often asked</div>
          <ol>
            {EXAMPLES.map((e, i) => (
              <li key={e}>
                <button onClick={() => ask(e)} className="grid w-full grid-cols-[1.5rem_1fr] border-b border-ink/15 py-2 text-left text-[13px] leading-snug text-ink-soft hover:text-ink">
                  <span className="font-mono text-[10.5px] text-ember">{String(i + 1).padStart(2, "0")}</span>{e}
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>

      {err && <div className="mt-6"><Note tone="ember" title="Error">{err}</Note></div>}
      {loading && <p className="mt-10 font-mono text-[12px] text-ink-soft">Searching the documents<span className="blink">_</span></p>}

      {res && !loading && (
        <article className="rise mt-12 grid gap-10 lg:grid-cols-[1fr_300px]">
          <div className="min-w-0">
            <div className="flex items-baseline gap-4 border-b border-ink pb-2">
              <span className="label text-ink">Answer</span>
              <span className="font-mono text-[10.5px] text-ink-faint">
                {res.abstained ? "no supporting passage found" : `${res.citations.length} sources cited`}{res.partial ? " · partly answered" : ""}
              </span>
            </div>
            {res.status === "degraded" ? <div className="mt-4"><Note tone="ember" title="Offline">{res.message}</Note></div> : (
              <>
                {res.abstained && (
                  <p className="display-wonk mt-6 text-[2rem] leading-tight text-ember">The sources are silent on this.</p>
                )}
                <Markdown className="mt-4 max-w-[68ch] text-[16px]">{res.answer}</Markdown>
                {res.search_queries?.length > 1 && (
                  <p className="mt-6 font-mono text-[10.5px] text-ink-faint">Searched as: {res.search_queries.join(" / ")}</p>
                )}
              </>
            )}
          </div>
          <aside>
            {res.citations?.length > 0 && (
              <>
                <div className="label border-b border-ink pb-1 text-ink">Margin notes</div>
                {res.citations.map((c, i) => <SourceNote key={i} c={c} n={i + 1} terms={terms} />)}
              </>
            )}
          </aside>
        </article>
      )}

      {res?.retrieved?.length > 0 && !loading && (
        <section className="mt-14">
          <SectionHead no="03.1" title="Evidence retrieved" kicker={`top ${res.retrieved.length} passages, before the answer was written`} />
          <div className="mt-4 grid gap-x-10 md:grid-cols-2">
            {res.retrieved.map((r) => (
              <div key={r.id} className="border-b border-ink/15 py-4">
                <div className="flex items-baseline justify-between">
                  <span className="display text-[16px]">{docName(r.source)} <span className="font-mono text-[11px] text-ink-soft">p.{r.page}{r.page_end && r.page_end !== r.page ? `-${r.page_end}` : ""}</span></span>
                  <span className="font-mono text-[10px] text-ink-faint">{r.chunk_type} · sim {r.score}</span>
                </div>
                <p className="mt-2 line-clamp-6 whitespace-pre-wrap font-mono text-[11.5px] leading-relaxed text-ink-soft">{highlight(r.text, terms)}</p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
