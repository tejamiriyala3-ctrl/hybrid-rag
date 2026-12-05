"""The HTML pieces of the dashboard. Each function returns a string and escapes everything dynamic.

Text from documents and from language models is untrusted: it reaches the page only through
`esc`, so a chunk that contains markup is shown as text and never runs.
"""

import math

from .text import esc, inline_code, shorten, where

RADIUS = 50
CIRCUMFERENCE = 2 * math.pi * RADIUS
GREEN, CYAN, AMBER, RED = "#34D399", "#22D3EE", "#FBBF24", "#F87171"

STATUS = {  # claim status -> (label, pill kind)
    "verified": ("verified", "ok"),
    "warning": ("partly supported", "warn"),
    "unsupported": ("unsupported", "bad"),
    "uncited": ("no citation", "violet"),
    "unjudged": ("not judged", ""),
}
PART_STATUS = {"addressed": ("addressed", "ok"), "partial": ("partly", "warn"), "missing": ("missing", "bad")}


def short_model(name: str | None) -> str:
    return (name or "").split("/")[-1].removesuffix(":free") or "none"


def pill(text: str, kind: str = "", dot: bool = False) -> str:
    return f'<span class="pill {kind}">{"<i class=dot></i>" if dot else ""}{esc(text)}</span>'


def tone(value: float) -> str:
    return GREEN if value >= 0.75 else CYAN if value >= 0.5 else AMBER if value >= 0.3 else RED


def header(online: bool | None, detail: str) -> str:
    kind, text = ("ok", "service online") if online else ("bad", "service offline") if online is False else ("", "checking")
    return (
        '<div class="topline"><div class="brand"><div class="logo"><i></i></div>'
        "<div><h1>Hybrid <b>RAG</b></h1><p>Grounded answers, cited and checked against the documents</p></div></div>"
        f'<div class="chips">{pill(text, kind, dot=True)}{pill(detail) if detail else ""}</div></div>'
    )


def hero(steps: list[tuple[str, str, str]]) -> str:
    """The empty page: a short promise, and how an answer is made, as (number, title, text)."""
    cards = "".join(
        f'<div class="card" style="--i:{i}"><b>{esc(number)}</b><h4 style="margin-top:.4rem">{esc(title)}</h4>'
        f'<div class="muted" style="font-size:.84rem;line-height:1.5">{esc(body)}</div></div>'
        for i, (number, title, body) in enumerate(steps)
    )
    return (
        '<div class="hero"><h2>Ask the documents anything</h2>'
        "<p>Every answer is written only from the passages found, cites them by number, and is checked claim by claim. "
        "When the documents do not hold the answer, you are told what was found instead of a guess.</p></div>"
        f'<div class="how">{cards}</div>'
    )


def ring(value: float | None, label: str, index: int = 0, weakest: bool = False, big: bool = False) -> str:
    """A circular gauge for a 0 to 1 score. An unknown score is a dashed empty ring, never a zero."""
    if value is None:
        arc, number, color, cls = "", "n/a", "var(--faint)", "unknown"
    else:
        value = min(max(value, 0.0), 1.0)
        color, cls = tone(value), ""
        arc = (
            f'<circle class="arc" cx="60" cy="60" r="{RADIUS}" fill="none" stroke="{color}" stroke-width="10" '
            f'style="--len:{CIRCUMFERENCE:.2f};--off:{CIRCUMFERENCE * (1 - value):.2f};--i:{index};color:{color}" '
            'transform="rotate(-90 60 60)"/>'
        )
        number = f"{round(value * 100)}"
    size = "30" if big else "24"
    return (
        f'<div class="ring {cls} {"weakest" if weakest else ""}"><svg viewBox="0 0 120 120" role="img" aria-label="{esc(label)} {esc(number)}">'
        f'<circle class="track" cx="60" cy="60" r="{RADIUS}" fill="none" stroke-width="10"/>{arc}'
        f'<text class="num" x="60" y="{68 if big else 67}" text-anchor="middle" font-size="{size}">{esc(number)}</text></svg>'
        f'<div class="label">{esc(label)}</div><div class="weak">{"weakest" if weakest else "&nbsp;"}</div></div>'
    )


def confidence_card(confidence: dict) -> str:
    total = confidence.get("total")
    weakest = confidence.get("weakest")
    parts = [("retrieval", "Retrieval"), ("coverage", "Coverage"), ("completeness", "Complete")]
    small = "".join(ring(confidence.get(key), label, i + 1, weakest == key) for i, (key, label) in enumerate(parts))
    verdict = ""
    if total is None:
        verdict = '<div class="muted" style="text-align:center;font-size:.85rem">No total: no answer was written.</div>'
    elif confidence.get("incomplete"):
        verdict = pill("a part was unknown and left out", "warn")
        verdict = f'<div style="text-align:center">{verdict}</div>'
    details = "".join(
        f"<li><b>{esc(label)}:</b> {esc(confidence.get('details', {}).get(key, ''))}</li>"
        for key, label in parts if confidence.get("details", {}).get(key)
    )
    notes = "".join(f"<li>{esc(note)}</li>" for note in confidence.get("notes", []))
    return (
        '<div class="card" style="--i:1"><h4>Confidence</h4>'
        f'<div class="big-ring">{ring(total, "Overall", 0, big=True)}</div>{verdict}'
        f'<div class="rings">{small}</div><ul class="notes">{details}{notes}</ul></div>'
    )


def source_card(source: dict, index: int = 0) -> str:
    relevance = source["relevance"]
    meta = [f'<span class="file">{esc(source["source_file"])}</span>']
    if source.get("page_number") is not None:
        meta.append(pill(f"page {source['page_number']}"))
    if source.get("heading_path"):
        meta.append(pill(shorten(source["heading_path"], 48)))
    if source.get("cited"):
        meta.append(pill("cited", "info"))
    low = " low" if relevance < 0.38 else ""
    meta.append(
        f'<span class="bar{low}" style="--i:{index}"><span style="--w:{max(relevance, 0.02) * 100:.0f}%;width:{max(relevance, 0.02) * 100:.0f}%"></span></span>'
        f'<span class="mono">{relevance:.2f}</span>'
    )
    return (
        f'<div class="card src {"cited" if source.get("cited") else ""}" id="source-{int(source["number"])}" style="--i:{index}">'
        f'<div class="rank">{int(source["number"])}</div><div><div class="meta">{"".join(meta)}</div>'
        f'<div class="excerpt" style="margin-bottom:.45rem">{esc(shorten(source["text"], 170))}</div>'
        f'<details class="text"><summary>Show the whole passage</summary><div class="body">{esc(source["text"])}</div></details></div></div>'
    )


def claim_row(claim: dict) -> str:
    label, kind = STATUS.get(claim["status"], (claim["status"], ""))
    reasons = "".join(
        f'<div class="why">[{int(v["source"])}] {esc(v.get("verdict") or "no verdict")}'
        f'{": " + esc(v["reason"]) if v.get("reason") else ""}</div>'
        for v in claim.get("sources", [])
    )
    return f'<div class="claim"><div>{pill(label, kind, dot=True)}</div><div>{inline_code(esc(claim["claim"]))}{reasons}</div></div>'


def verification_card(verification: dict) -> str:
    counts = verification.get("counts", {})
    stats = "".join(
        f'<div class="stat"><b>{counts.get(key, 0)}</b><span>{esc(label)}</span></div>'
        for key, label in (("verified", "verified"), ("warning", "partly"), ("unsupported", "unsupported"),
                           ("uncited", "no citation"))
    )
    claims = "".join(claim_row(c) for c in verification.get("claims", [])) or '<div class="muted">No claims to check.</div>'
    parts = ""
    if verification.get("parts"):
        rows = "".join(
            f'<div class="claim"><div>{pill(*PART_STATUS.get(p["status"], (p["status"], "")), dot=True)}</div>'
            f'<div>{esc(p["text"])}</div></div>' for p in verification["parts"]
        )
        parts = f'<h4 style="margin-top:1.1rem">What the question asks</h4>{rows}'
    problems = ""
    for key in ("error", "note"):
        if verification.get(key):
            problems += f'<div class="muted" style="margin-top:.6rem;font-size:.82rem">{esc(verification[key])}</div>'
    judge = f' by {esc(short_model(verification.get("judge_model")))}' if verification.get("judge_model") else ""
    return (
        f'<div class="card"><h4>Claim check{judge}</h4>'
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:.5rem;margin-bottom:.8rem">{stats}</div>'
        f"{claims}{parts}{problems}</div>"
    )


def refusal_card(refusal: dict) -> str:
    titles = {
        "low_retrieval": "The documents do not seem to cover this",
        "model_declined": "The model read the closest passages and found no answer",
        "unavailable": "The answer service could not be used",
    }
    passages = "".join(
        f'<div class="row" style="--i:{i}"><div class="top"><span class="n">{i + 1}</span>'
        f'<b>{esc(where(p["source_file"], p.get("heading_path"), p.get("page_number")))}</b>'
        f'<span class="mono muted">{p["relevance"]:.2f}</span></div><div class="excerpt">{esc(p["excerpt"])}</div></div>'
        for i, p in enumerate(refusal.get("passages", []))
    ) or '<div class="muted">Nothing was retrieved.</div>'
    missing = ""
    if refusal.get("missing_terms"):
        words = "".join(pill(w, "warn") for w in refusal["missing_terms"])
        missing = f'<h4 style="margin-top:1rem">Words of your question found in none of those passages</h4><div class="chips">{words}</div>'
    docs = ""
    if refusal.get("documents"):
        rows = "".join(
            f'<li>{esc(d["source_file"])} <span class="muted">(best relevance {d["relevance"]:.2f}'
            f'{"; " + esc("; ".join(d["headings"])) if d.get("headings") else ""})</span></li>'
            for d in refusal["documents"]
        )
        docs = f'<h4 style="margin-top:1rem">Worth checking by hand</h4><ul class="notes">{rows}</ul>'
    return (
        f'<div class="card refusal"><h4>No answer was written</h4>'
        f'<div style="font-size:1.1rem;font-weight:650;margin-bottom:.35rem">{esc(titles.get(refusal["reason"], "No answer"))}</div>'
        f'<div class="muted" style="margin-bottom:1rem">{esc(refusal["detail"])}</div>'
        f"<h4>The closest passages (what was found, not answers)</h4>{passages}{missing}{docs}</div>"
    )


def trace_strip(response: dict) -> str:
    sources, models, usage = response["sources"], response["models"], response["usage"]
    answered, verification = response["answered"], response.get("verification")
    total = response["confidence"].get("total")
    best = sources[0]["relevance"] if sources else None
    stages = [
        ("Retrieve", "done", f'{response["search"]} search over {response["strategy"]} chunks'),
        ("Rerank", "done" if sources else "skip", f"best relevance {best:.2f}, ${usage['rerank_cost_usd']:.4f}" if best is not None else "nothing found"),
        ("Answer", "done" if answered else "skip", short_model(models.get("answer")) if answered else "not written"),
        ("Verify", "done" if verification else "skip",
         f"by {short_model(verification.get('judge_model'))}" if verification and verification.get("judge_model") else "off or not needed"),
        ("Score", "done" if total is not None else "skip", f"confidence {total:.2f}" if total is not None else "no total"),
    ]
    cells = "".join(
        f'<div class="stage {state}" style="--i:{i}"><b>{"&#10003;" if state == "done" else "&ndash;"} {esc(name)}</b>'
        f'<div class="d">{esc(detail)}</div></div>'
        for i, (name, state, detail) in enumerate(stages)
    )
    return f'<div class="trace">{cells}</div>'


def footer_chips(response: dict) -> str:
    usage = response["usage"]
    chips = [
        pill(f'{response["elapsed_seconds"]:.1f} s', "info"),
        pill(f'{usage["free_requests"]} free-model requests'),
        pill(f'{usage["rerank_calls"]} rerank, ${usage["rerank_cost_usd"]:.4f}'),
    ]
    if response["models"].get("answer"):
        chips.append(pill(f'answered by {short_model(response["models"]["answer"])}', "violet"))
    for skipped in response["models"].get("skipped", [])[:3]:
        chips.append(pill(f"skipped {shorten(skipped.split(':')[0], 30)}", "warn"))
    return f'<div class="chips" style="margin-top:.9rem">{"".join(chips)}</div>'


def warnings_card(warnings: list[str]) -> str:
    return "".join(f'<div class="card refusal" style="padding:.7rem 1rem;margin-bottom:.6rem">{pill("notice", "warn")} {esc(w)}</div>' for w in warnings)


def waiting(seconds: float, note: str) -> str:
    return (
        f'<div class="card wait"><div class="t">{seconds:04.1f}s</div><div class="scan"></div>'
        f'<div class="muted">{esc(note)}</div></div>'
    )


def topics_card(titles: list[str], heading: str, note: str = "") -> str:
    """The subjects the loaded documents cover, as chips."""
    chips = "".join(pill(title, "info") for title in titles)
    return (
        f'<div class="card" style="--i:2;margin-top:1.2rem"><h4>{esc(heading)}</h4>'
        f'<div class="chips">{chips}</div>'
        f'{f"<div class=muted style=margin-top:.7rem;font-size:.82rem>{esc(note)}</div>" if note else ""}</div>'
    )


def waking(seconds: float) -> str:
    return (
        f'<div class="card wait"><h4>Waking up the service</h4><div class="t">{seconds:04.1f}s</div><div class="scan"></div>'
        '<div class="muted">Free hosting puts a service to sleep after 15 idle minutes. It wakes on this visit, '
        "which takes about a minute. This page continues by itself.</div></div>"
    )


def login_header() -> str:
    return (
        '<div class="topline"><div class="brand"><div class="logo"><i></i></div>'
        "<div><h1>Hybrid <b>RAG</b></h1><p>Enter the access password to continue</p></div></div></div>"
    )


def error_card(title: str, message: str, hint: str = "") -> str:
    return (
        f'<div class="card error"><h4>{esc(title)}</h4><div style="font-size:1.02rem;margin-bottom:.4rem">{esc(message)}</div>'
        f'{f"<div class=muted>{esc(hint)}</div>" if hint else ""}</div>'
    )


def stat_row(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="stat"><b>{esc(value)}</b><span>{esc(label)}</span></div>' for label, value in items)
    return f'<div style="display:grid;grid-template-columns:repeat({len(items)},1fr);gap:.5rem">{cells}</div>'


# --- comparing the searches ---


def _move(before: int, after: int) -> str:
    if after < before:
        return f'<span class="move up">&#9650; to #{after} after reranking</span>'
    if after > before:
        return f'<span class="move down">&#9660; to #{after} after reranking</span>'
    return f'<span class="move same">stays #{after}</span>'


def compare_column(result: dict, view: str, elsewhere: set[str]) -> str:
    """One search's list. `elsewhere` holds the chunk IDs the other selected searches show in the same view."""
    best = result.get("best_relevance")
    head = (
        f'<div class="col-head"><h5>{esc(result["mode"])}</h5>'
        f'{pill("would refuse", "warn") if result.get("would_refuse") else pill("would answer", "ok")}</div>'
        f'<div class="muted" style="font-size:.76rem;margin-bottom:.7rem">{esc(result["score_kind"])}'
        f'{f"; best relevance {best:.2f}" if best is not None else ""}</div>'
    )
    rows = []
    if view == "before":
        for i, item in enumerate(result["candidates"]):
            only = item["chunk_id"] not in elsewhere
            found = ""
            if item.get("dense_rank") is not None or item.get("keyword_rank") is not None:
                found = pill(f'dense {item["dense_rank"] or "-"} | keyword {item["keyword_rank"] or "-"}')
            rows.append(
                f'<div class="row {"only" if only else ""}" style="--i:{i}"><div class="top"><span class="n">#{item["rank"]}</span>'
                f'<b>{esc(where(item["source_file"], None, item.get("page_number")))}</b>'
                f'<span class="mono muted">{item["score"]:.3f}</span>{pill("only here", "warn") if only else ""}</div>'
                f'<div class="top">{_move(item["rank"], item["reranked_rank"])} {found}</div>'
                f'<div class="excerpt">{esc(shorten(item["excerpt"], 150))}</div></div>'
            )
    else:
        for i, item in enumerate(result["final"]):
            only = item["chunk_id"] not in elsewhere
            rows.append(
                f'<div class="row {"only" if only else ""}" style="--i:{i}"><div class="top"><span class="n">#{item["number"]}</span>'
                f'<b>{esc(where(item["source_file"], None, item.get("page_number")))}</b>'
                f'<span class="mono muted">{item["relevance"]:.2f}</span>{pill("only here", "warn") if only else ""}</div>'
                f'<div class="top"><span class="muted">was #{item["before_rank"]} before reranking</span></div>'
                f'<div class="excerpt">{esc(shorten(item["text"], 150))}</div></div>'
            )
    return head + "".join(rows)
