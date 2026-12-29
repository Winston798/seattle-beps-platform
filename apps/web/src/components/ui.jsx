import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { STATUS, fmt } from "../api";

const TONE = {
  moss: "text-moss border-moss",
  ochre: "text-ochre border-ochre",
  ember: "text-ember border-ember",
  ink: "text-ink border-ink",
};

// Type & layout
export function SectionHead({ no, title, kicker, right, className = "" }) {
  return (
    <header className={`flex items-end gap-4 border-b border-ink pb-2 ${className}`}>
      {no && <span className="font-mono text-[11px] text-ember">§ {no}</span>}
      <h2 className="display text-[1.55rem] leading-none tracking-tight">{title}</h2>
      {kicker && <span className="label hidden pb-0.5 md:inline">{kicker}</span>}
      <div className="ml-auto">{right}</div>
    </header>
  );
}

export function Figure({ label, value, unit, sub, tone = "ink", big = false }) {
  return (
    <div className="min-w-0">
      <div className="label">{label}</div>
      <div className={`display mt-1 leading-none tracking-tight ${big ? "text-[3.4rem]" : "text-[2.2rem]"} ${TONE[tone].split(" ")[0]}`}>
        {value}
        {unit && <span className="ml-1.5 font-mono text-[11px] font-normal tracking-normal text-ink-soft">{unit}</span>}
      </div>
      {sub && <div className="mt-1.5 font-mono text-[11px] text-ink-faint">{sub}</div>}
    </div>
  );
}

export function Stamp({ status, className = "" }) {
  if (!status) return null;
  const s = STATUS[status] || { word: status, tone: "ink" };
  return (
    <span className={`inline-flex items-center border-[1.5px] px-2 py-0.5 font-mono text-[10.5px] font-medium uppercase tracking-label ${TONE[s.tone]} ${className}`}>
      {s.word}
    </span>
  );
}

export function Note({ tone = "ochre", title, children }) {
  const bar = { ochre: "border-ochre", ember: "border-ember", moss: "border-moss", ink: "border-ink" }[tone];
  return (
    <div className={`border-l-[3px] ${bar} bg-paper-deep/60 px-4 py-2.5 text-[13.5px] leading-snug text-ink`}>
      {title && <span className={`mr-2 font-mono text-[10.5px] uppercase tracking-label ${TONE[tone].split(" ")[0]}`}>{title}</span>}
      {children}
    </div>
  );
}

// Citations
const DOC_SHORT = { "BEPS-Policy-Guide.pdf": "Policy Guide", "BEPS-GHGI-Targets.pdf": "GHGI Targets", "EPA_BUM.pdf": "EPA Manual" };
export const docName = (source) => DOC_SHORT[source] || source;
const CITE_RE = /\[Source:\s*([^,\]]+?\.pdf)\s*,\s*p\.?\s*(\d+)\s*\]/gi;

export function Markdown({ children, className = "" }) {
  // Inline [Source: file, p.N] tags become compact margin-style markers.
  const text = (children || "").replace(CITE_RE, (_, src, page) => ` [${docName(src.trim())} ${page}](#cite)`);
  return (
    <div className={`article ${className}`}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={{
        a: ({ href, children: c }) => href === "#cite" ? <span className="cite">{c}</span> : <a href={href}>{c}</a>,
      }}>{text}</ReactMarkdown>
    </div>
  );
}

export function highlight(text, terms) {
  if (!terms?.length) return text;
  const esc = [...new Set(terms)].filter((t) => t.length > 3).map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!esc.length) return text;
  const re = new RegExp(`(${esc.join("|")})`, "gi");
  return text.split(re).map((part, i) => (i % 2 ? <mark key={i} className="bg-ember-wash px-0.5 text-ink">{part}</mark> : part));
}

export function SourceNote({ c, n, terms }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border-t border-ink/15 py-2.5">
      <button className="flex w-full items-baseline gap-2.5 text-left" onClick={() => setOpen(!open)}>
        <span className="font-mono text-[10.5px] text-ember">{String(n).padStart(2, "0")}</span>
        <span className="flex-1">
          <span className="display text-[15px]">{docName(c.source)}</span>
          <span className="ml-2 font-mono text-[11px] text-ink-soft">p.{c.page}</span>
        </span>
        <span className="font-mono text-[11px] text-ink-faint">{open ? "close" : "read"}</span>
      </button>
      {open && c.snippet && (
        <p className="mt-2 whitespace-pre-wrap pl-6 font-mono text-[11.5px] leading-relaxed text-ink-soft">
          {highlight(c.snippet, terms)}
        </p>
      )}
    </div>
  );
}

// Agent trace
export function DispatchLog({ trace, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  const [focus, setFocus] = useState(null);
  if (!trace?.length) return null;
  const tools = trace.filter((t) => t.type === "tool").length;
  return (
    <div className="border-t border-ink">
      <button onClick={() => setOpen(!open)} className="flex w-full items-baseline gap-3 py-2 text-left">
        <span className="label text-ink">Dispatch log</span>
        <span className="font-mono text-[11px] text-ink-faint">{trace.length} steps · {tools} tool calls</span>
        <span className="ml-auto font-mono text-[11px] text-ember">{open ? "fold" : "unfold"}</span>
      </button>
      {open && (
        <ol className="pb-2">
          {trace.map((t, i) => (
            <li key={i} className="border-t border-dashed border-ink/20">
              <button className="grid w-full grid-cols-[2rem_1fr_auto] items-baseline gap-2 py-1.5 text-left font-mono text-[11.5px]"
                onClick={() => setFocus(focus === i ? null : i)}>
                <span className="text-ink-faint">{String(i + 1).padStart(2, "0")}</span>
                <span className="truncate">
                  <span className={t.type === "tool" ? "text-ink" : "text-ink-soft"}>{t.step}</span>
                  <span className="ml-2 text-ink-faint">{t.type}</span>
                  {t.status !== "ok" && <span className="ml-2 text-ember">{t.status}</span>}
                </span>
                <span className="text-ink-faint">{t.duration_ms} ms</span>
              </button>
              {focus === i && (
                <pre className="mb-2 ml-8 max-h-48 overflow-auto bg-paper-deep p-2 font-mono text-[10.5px] leading-snug text-ink-soft">
                  {JSON.stringify(t.output, null, 1)}
                </pre>
              )}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

// Charts
const HATCH = (id, color) => (
  <pattern id={id} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <line x1="0" y1="0" x2="0" y2="6" stroke={color} strokeWidth="1.6" />
  </pattern>
);

/**
 * The building as an elevation. Its outline is the 2031-35 allowance (the target); the ink fill is the
 * estimated GHGI. Anything that rises above the outline is hatched in ember, unused allowance stays empty.
 */
export function Tower({ ghgi, target, floors = 10, label = "GHGI" }) {
  if (ghgi == null || target == null) return null;
  const W = 210, H = 290, top = 18, base = H - 30, x0 = 62, w = 82;
  const max = Math.max(ghgi, target) * 1.16 || 1;
  const Y = (v) => base - (v / max) * (base - top);
  const yG = Y(ghgi), yT = Y(target);
  const over = ghgi > target;
  const nFloors = Math.max(4, Math.min(22, Math.round(floors)));
  const floorLines = Array.from({ length: nFloors - 1 }, (_, i) => base - ((i + 1) / nFloors) * (base - yT));
  const id = `t${Math.round(ghgi * 1000)}-${Math.round(target * 1000)}`;
  const tone = over ? "#e5481f" : "#2e5d45";
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[210px]" role="img"
      aria-label={`Estimated ${label} ${ghgi} against an allowance of ${target}`}>
      <defs>{HATCH(id, "#e5481f")}</defs>
      <g className="grow-y">
        <rect x={x0} y={Math.max(yG, yT)} width={w} height={base - Math.max(yG, yT)} fill="#141310" />
        {over && <rect x={x0} y={yG} width={w} height={yT - yG} fill={`url(#${id})`} />}
        {over && <rect x={x0} y={yG} width={w} height={yT - yG} fill="none" stroke="#e5481f" strokeWidth="1.5" />}
      </g>
      {floorLines.map((fy, i) => (
        <line key={i} x1={x0} x2={x0 + w} y1={fy} y2={fy}
          stroke={fy > yG ? "#f1ece2" : "#141310"} strokeOpacity={fy > yG ? 0.2 : 0.14} />
      ))}
      <rect x={x0} y={yT} width={w} height={base - yT} fill="none" stroke="#141310" strokeWidth="1.25" />
      <line x1={x0 + w} x2={x0 + w + 12} y1={yT} y2={yT} stroke="#141310" />
      <text x={x0 + w + 15} y={yT + 3} className="tick">allowance</text>
      <text x={x0 + w + 15} y={yT + 15} className="tick" style={{ fill: "#141310" }}>{fmt(target, 2)}</text>
      <line x1={x0 - 12} x2={x0} y1={yG} y2={yG} stroke={tone} strokeWidth="1.5" />
      <text x={x0 - 15} y={yG + 4} textAnchor="end" className="tick" style={{ fill: tone, fontWeight: 500 }}>{fmt(ghgi, 2)}</text>
      <line x1={8} x2={W - 8} y1={base} y2={base} stroke="#141310" strokeWidth="2" />
      <text x={x0 + w / 2} y={H - 10} textAnchor="middle" className="tick">{label} · kgCO2e/SF·yr</text>
    </svg>
  );
}

/** Compliance horizon: the BEPS target staircase 2027-2050 against the building's flat GHGI line. */
export function Horizon({ assessment, ghgi, allElectric }) {
  const sched = assessment?.schedule;
  if (!sched?.length || ghgi == null) return null;
  const W = 680, H = 250, L = 40, R = 18, T = 22, B = 34;
  const y0 = 2027, y1 = 2051;
  const X = (yr) => L + ((yr - y0) / (y1 - y0)) * (W - L - R);
  const tmax = Math.max(...sched.map((s) => s.ghgit_kgco2e_sf ?? 0));
  const max = Math.max(ghgi, tmax) * 1.22 || 1;
  const Y = (v) => H - B - (v / max) * (H - T - B);
  const steps = sched.map((s) => {
    const [a, b] = s.interval.split("-").map(Number);
    return { ...s, a, b: b + 1, t: s.ghgit_kgco2e_sf };
  });
  const breach = allElectric ? null : steps.find((s) => s.t != null && ghgi > s.t);
  const lineColor = allElectric || !breach ? "#2e5d45" : "#e5481f";
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[820px]" role="img" aria-label="BEPS target schedule against the estimated GHGI">
      <defs>{HATCH("gapHatch", "#e5481f")}{HATCH("reportHatch", "#141310")}</defs>
      {[0, 0.5, 1].map((f) => (
        <g key={f}>
          <line x1={L} x2={W - R} y1={Y(max * f / 1.22)} y2={Y(max * f / 1.22)} stroke="#141310" strokeOpacity="0.08" />
          <text x={L - 6} y={Y(max * f / 1.22) + 3} textAnchor="end" className="tick">{(max * f / 1.22).toFixed(2)}</text>
        </g>
      ))}
      {steps.map((s) => (
        <g key={s.interval}>
          {s.t == null ? (
            <>
              <rect x={X(s.a)} y={T} width={X(s.b) - X(s.a)} height={H - T - B} fill="url(#reportHatch)" opacity="0.07" />
              <text x={(X(s.a) + X(s.b)) / 2} y={T + 12} textAnchor="middle" className="tick">report only</text>
            </>
          ) : (
            <>
              {!allElectric && ghgi > s.t && (
                <rect x={X(s.a)} y={Y(ghgi)} width={X(s.b) - X(s.a)} height={Y(s.t) - Y(ghgi)} fill="url(#gapHatch)" opacity="0.55" />
              )}
              <line x1={X(s.a)} x2={X(s.b)} y1={Y(s.t)} y2={Y(s.t)} stroke="#141310" strokeWidth="2.5" />
              <text x={X(s.a) + 4} y={Y(s.t) - 6} className="tick" style={{ fill: "#141310" }}>{s.t === 0 ? "net zero" : s.t}</text>
            </>
          )}
          <line x1={X(s.a)} x2={X(s.a)} y1={H - B} y2={H - B + 5} stroke="#141310" />
          <text x={X(s.a)} y={H - B + 17} textAnchor="middle" className="tick">{s.a}</text>
        </g>
      ))}
      {steps.slice(0, -1).map((s, i) => steps[i + 1].t != null && s.t != null && (
        <line key={`v${i}`} x1={X(s.b)} x2={X(s.b)} y1={Y(s.t)} y2={Y(steps[i + 1].t)} stroke="#141310" strokeWidth="2.5" />
      ))}
      <line x1={X(y0)} x2={X(y1)} y1={Y(ghgi)} y2={Y(ghgi)} stroke={lineColor} strokeWidth="2" />
      <circle cx={X(y0)} cy={Y(ghgi)} r="4" fill={lineColor} />
      <text x={X(y1)} y={Y(ghgi) - 7} textAnchor="end" className="tick" style={{ fill: lineColor }}>
        this building · {fmt(ghgi, 2)}
      </text>
      {breach && (
        <g>
          <line x1={X(breach.a)} x2={X(breach.a)} y1={T} y2={H - B} stroke="#e5481f" strokeDasharray="2 3" />
          <text x={X(breach.a) + 5} y={T + 26} className="tick" style={{ fill: "#e5481f" }}>first shortfall · due {breach.due}</text>
        </g>
      )}
      {allElectric && <text x={X(2031) + 5} y={T + 26} className="tick" style={{ fill: "#2e5d45" }}>all-electric · exempt once verified</text>}
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="#141310" />
    </svg>
  );
}

export function Meter({ value, max, tone = "ink" }) {
  const c = { ink: "bg-ink", ember: "bg-ember", moss: "bg-moss", ochre: "bg-ochre" }[tone];
  return (
    <div className="relative h-[7px] bg-ink/10">
      <div className={`absolute inset-y-0 left-0 ${c} transition-[width] duration-500`} style={{ width: `${Math.min(100, (value / max) * 100)}%` }} />
    </div>
  );
}

export { fmt };
