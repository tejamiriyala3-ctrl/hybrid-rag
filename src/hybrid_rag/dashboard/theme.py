"""The look of the dashboard: one dark, glassy, neon-accented style with restrained motion.

Everything here is plain CSS injected into the page. Motion respects the reader's
"reduce motion" setting. Numbers use tabular figures so columns line up.
"""

CSS = """
:root {
  --bg: #050813; --panel: rgba(255,255,255,.045); --panel-2: rgba(255,255,255,.07);
  --line: rgba(255,255,255,.09); --line-2: rgba(255,255,255,.16);
  --text: #E7ECF6; --muted: #8E98AD; --faint: #5E6880;
  --cyan: #22D3EE; --violet: #8B5CF6; --green: #34D399; --amber: #FBBF24; --red: #F87171;
  --sans: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}

/* ---- page ---- */
.stApp {
  background:
    radial-gradient(1100px 560px at 10% -12%, rgba(34,211,238,.11), transparent 60%),
    radial-gradient(900px 520px at 98% -4%, rgba(139,92,246,.13), transparent 58%),
    var(--bg);
  color: var(--text); font-family: var(--sans);
}
.stApp::before {  /* a faint engineering grid that fades toward the bottom */
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image: linear-gradient(var(--line) 1px, transparent 1px), linear-gradient(90deg, var(--line) 1px, transparent 1px);
  background-size: 56px 56px; opacity: .22;
  -webkit-mask-image: linear-gradient(180deg, #000 0%, transparent 70%); mask-image: linear-gradient(180deg, #000 0%, transparent 70%);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1280px; position: relative; z-index: 1; }
h1, h2, h3, h4 { font-family: var(--sans); letter-spacing: -.01em; }
p, li, label, span, div { font-variant-numeric: tabular-nums; }
::selection { background: rgba(34,211,238,.28); }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--line-2); border-radius: 8px; }

/* ---- sidebar ---- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(10,15,32,.92), rgba(6,9,20,.96));
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.side-label { font-size: .68rem; letter-spacing: .16em; text-transform: uppercase; color: var(--faint); margin: 1.1rem 0 .35rem; }

/* ---- header ---- */
.brand { display: flex; align-items: center; gap: .85rem; }
.logo {
  width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; flex: none;
  background: conic-gradient(from 210deg, var(--cyan), var(--violet), var(--cyan));
  box-shadow: 0 0 24px rgba(34,211,238,.35), inset 0 0 0 1px rgba(255,255,255,.25);
  animation: spin-glow 8s linear infinite;
}
.logo i { width: 22px; height: 22px; border-radius: 7px; background: var(--bg); display: block;
  box-shadow: inset 0 0 0 2px rgba(255,255,255,.15); position: relative; }
.logo i::after { content: ""; position: absolute; inset: 6px; border-radius: 3px; background: linear-gradient(135deg, var(--cyan), var(--violet)); }
.brand h1 { margin: 0; font-size: 1.55rem; line-height: 1.1; font-weight: 750; }
.brand h1 b { background: linear-gradient(90deg, var(--cyan), var(--violet)); -webkit-background-clip: text; background-clip: text; color: transparent; }
.brand p { margin: .15rem 0 0; color: var(--muted); font-size: .86rem; }
.topline { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.1rem; }

/* ---- pills and chips ---- */
.pill { display: inline-flex; align-items: center; gap: .4rem; padding: .22rem .65rem; border-radius: 999px; font-size: .74rem;
  border: 1px solid var(--line-2); background: var(--panel); color: var(--muted); white-space: nowrap; }
.pill.ok { color: var(--green); border-color: rgba(52,211,153,.35); background: rgba(52,211,153,.08); }
.pill.warn { color: var(--amber); border-color: rgba(251,191,36,.35); background: rgba(251,191,36,.08); }
.pill.bad { color: var(--red); border-color: rgba(248,113,113,.38); background: rgba(248,113,113,.08); }
.pill.info { color: var(--cyan); border-color: rgba(34,211,238,.35); background: rgba(34,211,238,.08); }
.pill.violet { color: #C4B5FD; border-color: rgba(139,92,246,.4); background: rgba(139,92,246,.1); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; box-shadow: 0 0 10px currentColor; }
.pill.ok .dot { animation: pulse 2s ease-in-out infinite; }
.chips { display: flex; flex-wrap: wrap; gap: .4rem; }

/* ---- cards ---- */
.card { position: relative; background: var(--panel); border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.25rem;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); animation: rise .5s ease both; animation-delay: calc(var(--i, 0) * 70ms); }
.card:hover { border-color: var(--line-2); }
.card h4 { margin: 0 0 .6rem; font-size: .7rem; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.card.answer::before { content: ""; position: absolute; left: 0; top: 14px; bottom: 14px; width: 3px; border-radius: 3px;
  background: linear-gradient(180deg, var(--cyan), var(--violet)); box-shadow: 0 0 14px rgba(34,211,238,.6); }
.card.refusal { border-color: rgba(251,191,36,.28); background: linear-gradient(180deg, rgba(251,191,36,.06), var(--panel)); }
.card.error { border-color: rgba(248,113,113,.32); background: linear-gradient(180deg, rgba(248,113,113,.07), var(--panel)); }
.muted { color: var(--muted); }
.mono { font-family: var(--mono); }
.section-title { display: flex; align-items: center; gap: .6rem; margin: 1.8rem 0 .8rem; font-size: .72rem; letter-spacing: .18em; text-transform: uppercase; color: var(--muted); }
.section-title::after { content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, var(--line-2), transparent); }

/* ---- citations inside the answer ---- */
a[href^="#source-"] {
  display: inline-flex; align-items: center; justify-content: center; min-width: 1.35rem; height: 1.35rem; padding: 0 .35rem;
  margin: 0 .12rem; border-radius: 7px; font-size: .74rem; font-weight: 650; text-decoration: none !important; vertical-align: .08em;
  color: var(--cyan) !important; background: rgba(34,211,238,.1); border: 1px solid rgba(34,211,238,.38); transition: all .15s ease;
}
a[href^="#source-"]:hover { background: rgba(34,211,238,.28); box-shadow: 0 0 14px rgba(34,211,238,.55); transform: translateY(-1px); }

/* ---- the answer card (a Streamlit container, so the answer can be real markdown) ---- */
.st-key-answer-card { position: relative; background: var(--panel); border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.35rem 1rem 1.5rem;
  backdrop-filter: blur(14px); animation: rise .5s ease both; }
.st-key-answer-card::before { content: ""; position: absolute; left: 0; top: 14px; bottom: 14px; width: 3px; border-radius: 3px;
  background: linear-gradient(180deg, var(--cyan), var(--violet)); box-shadow: 0 0 14px rgba(34,211,238,.6); }
.st-key-answer-card [data-testid="stMarkdownContainer"] { font-size: 1.04rem; }

/* ---- sources ---- */
.src { scroll-margin-top: 90px; display: grid; grid-template-columns: 44px 1fr; gap: .9rem; margin-bottom: .7rem; }
.src:target { animation: flash 1.8s ease; border-color: var(--cyan); }
.rank { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-weight: 750; font-family: var(--mono);
  background: var(--panel-2); border: 1px solid var(--line-2); }
.src.cited .rank { background: rgba(34,211,238,.12); border-color: rgba(34,211,238,.5); color: var(--cyan); box-shadow: 0 0 16px rgba(34,211,238,.25); }
.src .meta { display: flex; align-items: center; flex-wrap: wrap; gap: .5rem; margin-bottom: .45rem; }
.src .file { font-weight: 650; }
.bar { height: 6px; border-radius: 6px; background: rgba(255,255,255,.07); overflow: hidden; min-width: 90px; flex: 1; max-width: 220px; }
.bar > span { display: block; height: 100%; border-radius: 6px; background: linear-gradient(90deg, var(--cyan), var(--violet));
  width: var(--w); transform-origin: left; animation: grow .9s cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--i, 0) * 70ms + 150ms); }
.bar.low > span { background: linear-gradient(90deg, var(--amber), var(--red)); }
details.text summary { cursor: pointer; color: var(--muted); font-size: .8rem; list-style: none; user-select: none; }
details.text summary::-webkit-details-marker { display: none; }
details.text summary::before { content: "+"; display: inline-block; width: 1.1rem; color: var(--cyan); font-family: var(--mono); }
details.text[open] summary::before { content: "-"; }
details.text .body { margin-top: .55rem; padding: .8rem .95rem; border-radius: 10px; background: rgba(0,0,0,.28); border: 1px solid var(--line);
  white-space: pre-wrap; font-size: .86rem; line-height: 1.55; color: #C9D1E2; max-height: 340px; overflow: auto; }
.excerpt { color: #B7C0D3; font-size: .86rem; line-height: 1.5; }

/* ---- rings ---- */
.rings { display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem; margin-top: .9rem; }
.ring { text-align: center; }
.ring svg { width: 100%; max-width: 104px; height: auto; overflow: visible; }
.ring .track { stroke: rgba(255,255,255,.08); }
.ring .arc { stroke-linecap: round; stroke-dasharray: var(--len); stroke-dashoffset: var(--len); animation: draw 1.2s cubic-bezier(.2,.8,.2,1) forwards;
  animation-delay: calc(var(--i, 0) * 120ms + 100ms); filter: drop-shadow(0 0 5px currentColor); }
.ring .num { font-weight: 750; font-family: var(--mono); fill: var(--text); }
.ring .label { font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); margin-top: .1rem; }
.ring .weak { font-size: .62rem; letter-spacing: .12em; text-transform: uppercase; color: var(--amber); min-height: .9rem; }
.ring.unknown .track { stroke-dasharray: 3 5; }
.big-ring { display: grid; place-items: center; margin: .2rem 0; }
.big-ring svg { width: 170px; }
.notes { margin: .8rem 0 0; padding: 0; list-style: none; font-size: .8rem; color: var(--muted); }
.notes li { padding: .25rem 0; border-top: 1px solid var(--line); }

/* ---- claims ---- */
.claim { display: grid; grid-template-columns: 112px 1fr; gap: .9rem; padding: .75rem 0; border-top: 1px solid var(--line); }
.claim:first-of-type { border-top: 0; }
.claim .why { color: var(--muted); font-size: .8rem; margin-top: .25rem; }
.stat { text-align: center; padding: .6rem .4rem; border-radius: 12px; background: var(--panel); border: 1px solid var(--line); }
.stat b { display: block; font-size: 1.35rem; font-family: var(--mono); }
.stat span { font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }

/* ---- run trace ---- */
.trace { display: grid; grid-template-columns: repeat(auto-fit, minmax(104px, 1fr)); gap: .5rem; position: relative; margin-top: .9rem; }
.stage { position: relative; padding: .7rem .8rem; border-radius: 12px; background: var(--panel); border: 1px solid var(--line); font-size: .78rem; animation: rise .5s ease both; animation-delay: calc(var(--i, 0) * 90ms); }
.stage b { display: flex; align-items: center; gap: .4rem; font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; margin-bottom: .3rem; }
.stage.done b { color: var(--cyan); } .stage.skip { opacity: .55; } .stage.skip b { color: var(--muted); }
.stage .d { color: var(--muted); line-height: 1.4; word-break: break-word; }

/* ---- compare ---- */
.col-head { display: flex; justify-content: space-between; align-items: center; gap: .5rem; margin-bottom: .6rem; }
.col-head h5 { margin: 0; font-size: 1rem; text-transform: capitalize; }
.row { padding: .65rem .7rem; border-radius: 12px; border: 1px solid var(--line); background: var(--panel); margin-bottom: .5rem; animation: rise .45s ease both; animation-delay: calc(var(--i, 0) * 45ms); }
.row.only { border-color: rgba(251,191,36,.45); background: linear-gradient(180deg, rgba(251,191,36,.07), var(--panel)); }
.row .top { display: flex; align-items: center; gap: .5rem; margin-bottom: .3rem; flex-wrap: wrap; font-size: .82rem; }
.row .n { font-family: var(--mono); font-weight: 700; color: var(--cyan); }
.move.up { color: var(--green); } .move.down { color: var(--red); } .move.same { color: var(--muted); }

code { font-family: var(--mono); font-size: .85em; padding: .08rem .35rem; border-radius: 6px; background: rgba(34,211,238,.09); color: #A5F3FC; }

/* ---- the waiting scanner ---- */
.scan { position: relative; height: 4px; border-radius: 4px; overflow: hidden; background: rgba(255,255,255,.07); margin: .9rem 0 .6rem; }
.scan::after { content: ""; position: absolute; inset: 0; width: 38%; background: linear-gradient(90deg, transparent, var(--cyan), var(--violet), transparent); animation: sweep 1.3s ease-in-out infinite; }
.wait { text-align: center; padding: 1.6rem 1rem; }
.wait .t { font-family: var(--mono); font-size: 2rem; color: var(--cyan); text-shadow: 0 0 22px rgba(34,211,238,.5); }

/* ---- empty state ---- */
.hero { text-align: center; padding: 2.8rem 1rem 1.6rem; }
.hero h2 { font-size: 1.9rem; margin: 0 0 .5rem; font-weight: 750; }
.hero p { color: var(--muted); max-width: 640px; margin: 0 auto; line-height: 1.6; }
.how { display: grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; margin-top: 1.8rem; }
.how .card { text-align: left; } .how b { color: var(--cyan); font-family: var(--mono); }

/* ---- Streamlit widgets ---- */
div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="select"] > div {
  background: rgba(255,255,255,.05) !important; border: 1px solid var(--line-2) !important; border-radius: 14px !important; transition: all .18s ease;
}
div[data-baseweb="input"]:focus-within, div[data-baseweb="textarea"]:focus-within {
  border-color: var(--cyan) !important; box-shadow: 0 0 0 3px rgba(34,211,238,.16), 0 0 28px rgba(34,211,238,.18) !important;
}
div[data-testid="stTextInput"] input { font-size: 1.05rem; padding: .85rem 1rem; color: var(--text); }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 12px; border: 1px solid var(--line-2); background: var(--panel-2); color: var(--text); font-weight: 600; transition: all .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--cyan); box-shadow: 0 0 18px rgba(34,211,238,.25); transform: translateY(-1px); color: #fff; }
.stFormSubmitButton > button, .stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0EA5C6, #7C3AED); border: 0; color: #fff; box-shadow: 0 6px 24px rgba(124,58,237,.35); height: 3rem;
}
.stFormSubmitButton > button:hover, .stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 10px 34px rgba(34,211,238,.4); }
[data-testid="stForm"] { border: 0; padding: 0; background: transparent; }
button[data-baseweb="tab"] { font-weight: 600; letter-spacing: .02em; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--cyan), var(--violet)) !important; height: 3px !important; border-radius: 3px; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: var(--panel); }
[data-testid="stMarkdownContainer"] p { line-height: 1.7; }
.answer-text [data-testid="stMarkdownContainer"] { font-size: 1.04rem; }

/* ---- motion ---- */
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes draw { to { stroke-dashoffset: var(--off); } }
@keyframes sweep { from { transform: translateX(-120%); } to { transform: translateX(300%); } }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: .35; } }
@keyframes flash { 0% { box-shadow: 0 0 0 0 rgba(34,211,238,.7); } 40% { box-shadow: 0 0 0 8px rgba(34,211,238,.0), 0 0 30px rgba(34,211,238,.5); } 100% { box-shadow: none; } }
@keyframes spin-glow { to { filter: hue-rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } .ring .arc { stroke-dashoffset: var(--off); } }
@media (max-width: 900px) { .trace, .how { grid-template-columns: 1fr 1fr; } .claim { grid-template-columns: 1fr; } }
"""
