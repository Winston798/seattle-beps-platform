import { useEffect, useState } from "react";
import Workbench from "./components/Workbench";
import Sandbox from "./components/Sandbox";
import PolicyLibrary from "./components/PolicyLibrary";
import AuditLedger from "./components/AuditLedger";

const VIEWS = [
  { key: "assess", no: "01", label: "Assess", blurb: "Ask the agent about a building", el: Workbench },
  { key: "model", no: "02", label: "Model", blurb: "Move the inputs, watch the estimate", el: Sandbox },
  { key: "rules", no: "03", label: "Rulebook", blurb: "Questions answered from the official texts", el: PolicyLibrary },
  { key: "ledger", no: "04", label: "Ledger", blurb: "Stored audits and agent conversations", el: AuditLedger },
];

export default function App() {
  const [view, setView] = useState(() => {
    const saved = localStorage.getItem("ledger:view");
    return VIEWS.some((v) => v.key === saved) ? saved : "assess";
  });
  useEffect(() => { try { localStorage.setItem("ledger:view", view); } catch { /* storage may be blocked */ } }, [view]);
  const current = VIEWS.find((v) => v.key === view) || VIEWS[0];
  const View = current.el;
  const today = new Date().toLocaleDateString("en-US", { weekday: "long", year: "numeric", month: "long", day: "numeric" });

  return (
    <div className="min-h-screen">
      <div className="mx-auto max-w-[1480px] px-5 md:px-10">
        {/* masthead */}
        <header className="pt-6">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-ink/20 pb-2 font-mono text-[10.5px] uppercase tracking-label text-ink-soft">
            <span>Seattle · Building Emissions Performance Standard</span>
            <span className="hidden md:inline">{today}</span>
          </div>
          <div className="flex flex-wrap items-end justify-between gap-6 pb-4 pt-5">
            <h1 className="display-wonk text-[clamp(3rem,8.5vw,7.6rem)] leading-[0.86] tracking-[-0.035em]">
              The GHGI <span className="italic text-ember">Ledger</span>
            </h1>
            <p className="max-w-[26rem] pb-2 text-[14px] leading-snug text-ink-soft">
              A pre-audit desk for property managers. Estimates a building's greenhouse-gas intensity from its
              physical profile alone, sets it against the city's targets, and drafts the paper trail.
              <span className="mt-1 block font-mono text-[10.5px] uppercase tracking-label text-ink-faint">No meter readings are used</span>
            </p>
          </div>
          <nav className="grid grid-cols-2 border-y-2 border-ink md:grid-cols-4">
            {VIEWS.map((v, i) => (
              <button key={v.key} onClick={() => setView(v.key)}
                className={`group relative px-4 py-3 text-left transition-colors ${i ? "md:border-l md:border-ink/25" : ""} ${view === v.key ? "bg-ink text-paper" : "hover:bg-paper-deep"}`}>
                <span className={`font-mono text-[10.5px] ${view === v.key ? "text-ember" : "text-ink-faint"}`}>{v.no}</span>
                <span className="display ml-2 text-[1.3rem]">{v.label}</span>
                <span className={`mt-0.5 block font-mono text-[10.5px] ${view === v.key ? "text-paper/60" : "text-ink-faint"}`}>{v.blurb}</span>
              </button>
            ))}
          </nav>
        </header>

        <main key={view} className="rise py-8"><View /></main>

        <footer className="mb-8 mt-6 flex flex-wrap justify-between gap-x-10 gap-y-2 border-t border-ink pt-3 font-mono text-[10.5px] uppercase tracking-label text-ink-faint">
          <span>Data: City of Seattle building benchmarking, 2015-2025</span>
          <span>Sources: BEPS Policy Guide · GHGI Targets · EPA Building Upgrade Manual</span>
        </footer>
      </div>
    </div>
  );
}
