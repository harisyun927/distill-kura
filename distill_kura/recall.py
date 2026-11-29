"""Recall = recognition, not search.

The whole index (one line per memory, ~50 tokens each) is handed to the thinker,
which names the memories that *bear on* the question by meaning. Then we walk
[[links]] from the picked memories and return the neighbourhood as context.

Why not grep / embeddings: a question about "SSD inference chips" shares no word
with a memory titled "run the 2.6T model from an SSD tier", yet they are the same
problem. A resident index + a small model recognises that in ~0.4 s. If the
thinker is unreachable we fall back to word overlap and *say so* in `how`.

Before any of that runs tier zero: `fastpath`, a deterministic recognizer that
answers a DIRECT question (one that names a memory) in well under a millisecond
and stays silent on everything else. A gated hit skips the thinker entirely;
silence changes nothing about the path above.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time

from . import fastpath, fts
from .store import LINK, LINK_TARGET, Store
from .thinker import Endpoint
from .tokens import estimate

PICK_SYS = (
    "You are the long-term memory of {label}. Below is the INDEX of everything remembered — "
    "one line per memory, written as a recognition trigger, not a title.\n\n"
    "Given the question, name the memories that genuinely bear on it. Judge by MEANING, not by "
    "shared words: a question about an outside topic is relevant when this store is working on "
    "the same problem, even if no word matches. Prefer few and right over many.\n"
    "Output ONLY a JSON array of file slugs (no .md, no path). Empty array if nothing truly "
    "relates.\n\n=== INDEX ===\n"
)


# The words a question is scored by. Runs of one script only: a merged character
# class glues `SSD推論` into one term that can then match nothing but that same
# adjacency, and the memory it was reaching for is never scored at all.
_TERMS = re.compile(r"[A-Za-z0-9]{2,}|[ァ-ヴー]{2,}|[一-龠]{2,}")


def pick_prompt(store: Store) -> str:
    """The exact system prompt the thinker is asked to pick with.

    Factored out for `warm.py`: warming the mouth's prefix cache only works when the
    bytes it prefills are the bytes recall will send. Two copies of this concatenation
    would drift the first time either side was touched, and the drift is invisible —
    the warm pass still "succeeds", recall still pays the cold prefill.
    """
    return PICK_SYS.format(label=store.label) + store.index_text()


def pick_by_meaning(store: Store, thinker: Endpoint, question: str, top: int,
                    index: str | None = None, hint: str = "") -> list[str] | None:
    """`index` replaces the store's index in the prompt (the prefilter's narrowed
    lines); None is the whole index, byte for byte what `pick_prompt` builds.

    `hint` goes AFTER the question, in the user turn, never into the system prompt:
    the system prompt stays byte for byte what `warm.py` prefilled, so the warmed
    cache still serves it. "" (every caller but the hint prefilter) sends the
    question alone, exactly as before."""
    prompt = pick_prompt(store) if index is None else PICK_SYS.format(label=store.label) + index
    raw = thinker.ask(prompt, question + hint, max_tokens=500)
    if raw is None:
        return None
    m = re.search(r"\[.*?\]", raw, re.S)
    if m:
        try:
            got = json.loads(m.group(0))
            # Models answer with `slug`, `slug.md`, `[slug]`, `path/slug.md` — all
            # the same intent. `Store._clean` is where that shape-tidying lives; a
            # second copy here drifted from it the moment either side was touched.
            picked = [store._clean(x) for x in got if isinstance(x, str)][:top]
            if picked:
                return picked
        except ValueError:
            pass
    # Deterministic net: whatever the format, a real slug in the answer is a pick.
    hits: list[str] = []
    for slug in store.known_slugs():
        if slug in raw and slug not in hits:
            hits.append(slug)
    return hits[:top]


def pick_by_words(store: Store, question: str, top: int) -> list[str]:
    """Last resort when the thinker is unreachable: rank index lines by word overlap.

    Read through `_uncommented`, never the raw index. The header comment carries the
    format hint, and its EXAMPLE link (`- [Title](its-slug.md)`) matched a question
    about titles or triggers — so the degraded path handed back `its-slug`, a memory
    that does not exist, and crowded a real one out of `top`.

    Link TARGETS only (`LINK_TARGET`, with its `](` anchor), never a bare
    `(x.md)`: a prose parenthetical like `read the rules(AGENTS.md) first` is
    not a link, and matching it made the line score for a memory that does not
    exist while the real memory the same line names was never scored at all.
    `known_slugs()` and `doctor` were fixed for exactly this; the degraded tier
    had been left behind."""
    terms = _TERMS.findall(question)
    scored = []
    for line in store._uncommented(store.index_text()).splitlines():
        m = LINK_TARGET.search(line)          # the FIRST real link on the line
        if not m:
            continue
        s = sum(line.lower().count(t.lower()) for t in terms)
        if s:
            scored.append((s, m.group(1)))
    scored.sort(reverse=True)
    return [s for _, s in scored[:top]]


# ── prefilter: narrow the index before the thinker reads it ─────────────────
# `[stores.<name>.recall]`. Off unless a store asks; a value not in PREFILTER_MODES
# is off here and refused at load (`prefilter_problems`).
#   "fts"  — the thinker reads only the candidates' index lines. Measured on the shadow
#            store (48 questions, 2026-11-29): no loss, but SLOWER (median 2.0 s → 5.3 s)
#            because a narrowed system prompt differs per question, so `warm.py`'s
#            prefilled whole index cannot serve it — and it evicts that warm prefix.
#   "hint" — the whole index is sent unchanged (the warm prefix holds) and the
#            candidates ride after the question as a short advisory list. Same run:
#            11/15 → 12/15 correct, thinker median 2.04 s → 1.32 s, never asked twice.
PREFILTER_MODES = ("off", "fts", "hint")
PREFILTER_DEFAULTS = {"prefilter_top": 20, "prefilter_votes": 10, "prefilter_min": 5}
# The smallest value each count may take. This one table is the range both readers
# use: `prefilter_cfg` falls back to the default outside it, and the registry refuses
# a value outside it at load, by name (`prefilter_problems`) — so the two cannot drift.
# `prefilter_top = 0` means "no words" and `prefilter_votes = 0` "no vote": the other
# source alone. `prefilter_min = 0` would hand the thinker an EMPTY index when both
# sources found nothing, so its floor is 1.
PREFILTER_FLOORS = {"prefilter_top": 0, "prefilter_votes": 0, "prefilter_min": 1}
# Modes that gather candidates (both read `prefilter_top` and `prefilter_votes`). Only
# "fts" narrows, so only it reads `prefilter_min` and `prefilter_fallback`; under "hint"
# those two are read by nothing, and like every key under "off" only their ranges are
# checked — they are not refused.
PREFILTER_GATHER = ("fts", "hint")
# What rides after the question under "hint". Only store strings follow it: each line is
# a candidate's slug and its index title (`hint_text`), never the question, never a body.
HINT_HEAD = ("\n\n候補（参考）: 言葉の検索と票で当たりが強かった記憶。参考にすぎない。"
             "上の索引全体から選んでよい。関係するものが無ければ空の配列を返す。\n")


def _count_ok(key: str, v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= PREFILTER_FLOORS[key]


def prefilter_problems(c: dict) -> list[str]:
    """Each setting `prefilter_cfg` would not take as written, named with its value —
    what the registry refuses at load. Also refuses `prefilter = "fts"` or `"hint"`
    with both sources at 0: nothing could ever be a candidate, so every recall would
    quietly read the whole index with no candidates while the operator believes the
    prefilter is on. With `prefilter = "off"` the other keys are read by nothing and
    only their ranges are checked."""
    out = []
    if "prefilter" in c and c["prefilter"] not in PREFILTER_MODES:
        out.append(f"prefilter must be one of {list(PREFILTER_MODES)}, got {c['prefilter']!r}")
    if "prefilter_fallback" in c and not isinstance(c["prefilter_fallback"], bool):
        out.append(f"prefilter_fallback must be true or false, got {c['prefilter_fallback']!r}")
    for k, floor in PREFILTER_FLOORS.items():
        if k in c and not _count_ok(k, c[k]):
            out.append(f"{k} must be an integer >= {floor}, got {c[k]!r}")
    if (c.get("prefilter") in PREFILTER_GATHER
            and c.get("prefilter_top", PREFILTER_DEFAULTS["prefilter_top"]) == 0
            and c.get("prefilter_votes", PREFILTER_DEFAULTS["prefilter_votes"]) == 0):
        out.append(f"prefilter_top and prefilter_votes are both 0: with prefilter = "
                   f"{c['prefilter']!r} nothing can be a candidate and every recall reads "
                   f"the whole index with none. Set one above 0, or prefilter = 'off'")
    return out


def prefilter_cfg(store: Store, given: dict | None = None) -> dict:
    """The store's prefilter settings, defaults applied. Read defensively: the
    registry checks types at load, but a hand-built Store or a caller's dict is not
    checked, and a bad knob must cost the speed-up, never the recall."""
    c = given if given is not None else store.extra.get("recall")
    c = c if isinstance(c, dict) else {}
    out = {"mode": c.get("prefilter") if c.get("prefilter") in PREFILTER_MODES else "off",
           "fallback": c.get("prefilter_fallback") is not False}
    for k, d in PREFILTER_DEFAULTS.items():
        v = c.get(k, d)
        out[k] = v if _count_ok(k, v) else d
    return out


def narrow_index(store: Store, slugs: list[str]) -> tuple[str, int]:
    """The index lines that link any of `slugs`, whole and in index order, and how
    many of `slugs` they cover. A family line (`[A](a.md)/[B](b.md)`) goes in whole
    when one of its memories is a candidate — the line is the recognition trigger."""
    want, keep, found = set(slugs), [], set()
    for line in store._uncommented(store.index_text()).splitlines():
        hit = {s.strip() for s in LINK_TARGET.findall(line)} & want
        if hit:
            keep.append(line)
            found |= hit
    return "".join(ln + "\n" for ln in keep), len(found)


def hint_text(store: Store, slugs: list[str]) -> tuple[str, int]:
    """What `prefilter = "hint"` adds after the question, and how many candidates it
    names: `HINT_HEAD`, then `- slug — title` per candidate, in candidate order. Only a
    candidate that is a memory (`slug_set()`) AND has an index line is named, with that
    line's own title — so every byte after the head is the store's index, never the
    question, never a memory body. No candidate named → "" (the question goes alone)."""
    titles: dict[str, str] = {}
    for line in store._uncommented(store.index_text()).splitlines():   # a title never spans lines
        for title, slug in LINK.findall(line):
            titles.setdefault(slug.strip(), title.strip())
    members = store.slug_set()
    rows = [f"- {s} — {titles[s]}" for s in dict.fromkeys(slugs)
            if s in titles and s in members]
    return (HINT_HEAD + "\n".join(rows) if rows else ""), len(rows)


def prefilter_candidates(store: Store, question: str, runners: list[str], pf: dict) -> list[str]:
    """Words (`fts.search`, top N) and tier zero's refused vote (top K), merged.
    Words alone drop the paraphrase — the measured weakness of the word index —
    and the vote reads titles and hooks the way the question names them."""
    try:
        words = [s for s, _ in fts.search(store, question, limit=pf["prefilter_top"])]
    except (sqlite3.Error, OSError):
        words = []              # no index to ask: the vote alone, or the whole index
    return list(dict.fromkeys(words + list(runners)))


def fit(text: str, question: str, budget: int) -> str:
    """Trim a memory to `budget` chars WITHOUT cutting from the top: keep the
    frontmatter block whole (capped at 600 chars), then prefer paragraphs that mention
    the question's words. (Long memories keep their conclusions at the bottom;
    head-truncation loses them.)

    The opening paragraph is NOT pinned: the store's template always leaves a blank
    line after the closing `---`, so the head ends there and the opening competes for
    budget like every other paragraph. Pinning it would change which paragraphs
    survive, so it would be a behaviour change with its own test, not a docstring."""
    if len(text) <= budget:
        return text
    head_end = text.find("\n\n", text.find("---", 4) + 3)
    head = text[:max(0, head_end)][:600] if head_end > 0 else text[:600]
    terms = _TERMS.findall(question)
    rest = text[len(head):]
    paras = [x for x in rest.split("\n\n") if x.strip()]
    if any(len(x) > budget // 3 for x in paras):      # giant paragraph → split by line
        split: list[str] = []
        for x in paras:
            split += [ln for ln in x.split("\n") if ln.strip()] if len(x) > budget // 3 else [x]
        paras = split
    scored = sorted(((sum(p.lower().count(t.lower()) for t in terms), i, p)
                     for i, p in enumerate(paras)), key=lambda x: (-x[0], x[1]))
    keep, used = [], len(head)
    for _, i, para in scored:
        if used + len(para) + 2 > budget:
            continue
        keep.append((i, para)); used += len(para) + 2
    keep.sort()
    return head + "\n\n" + "\n".join(p for _, p in keep) + ("\n\n…(trimmed)" if used < len(text) else "")


def recall(store: Store, thinker: Endpoint | None, question: str, hops: int = 1,
           top: int = 3, chars: int = 6000, total_chars: int | None = None,
           fastpath_cfg: dict | None = None, recall_cfg: dict | None = None) -> dict:
    """Recall by recognition.

    `chars` is the budget for ONE memory, not for the answer: link-walking can return
    ten of them, so a caller reading it as a ceiling on the response was out by an order
    of magnitude. `total_chars` is the ceiling on the whole context; memories are filled
    in walk order until it runs out, and the reply says how much of each budget was used.

    `fastpath_cfg` is the `[fastpath]` table (`enabled`, `gate`); None means the
    defaults. The reply always says what tier zero did (`fastpath_verdict`, `fastpath_ms`).

    `recall_cfg` is the `[stores.<name>.recall]` table; None reads it from the store.
    With `prefilter = "fts"` the thinker reads only the candidates' index lines, and
    `how` carries ` [prefilter fts n=<candidates>…]`. With `"hint"` it reads the whole
    index as always and the candidates follow the question (`hint_text`); `how` carries
    ` [prefilter hint n=<candidates named>]` and it is never asked twice. Off, the reply
    and every byte the thinker is sent are unchanged.
    """
    t0 = time.time()
    cfg = fastpath_cfg or {}
    fp_ms, fp_verdict, picked, how = None, "disabled", None, ""
    fp: dict = {}
    pf = prefilter_cfg(store, recall_cfg)
    on = pf["mode"] != "off"
    if cfg.get("enabled", True):
        # Tier zero: a gated hit IS the pick and the thinker is never asked — which
        # also means a direct question still finds its memory when the thinker is
        # down, instead of degrading straight to word overlap. The callsign pre-head
        # answers first when the question contains a verified shared word.
        fp = fastpath.lookup(store, question, top=top,
                             gate=cfg.get("gate", fastpath.DEFAULT_GATE),
                             cues=cfg.get("cues", True),
                             **({"runners_up": pf["prefilter_votes"]} if on else {}))
        fp_ms, fp_verdict = fp["ms"], fp["verdict"]
        if fp["hits"]:
            picked, how = [h["slug"] for h in fp["hits"]], "fastpath"
            if fp.get("cue"):
                how = "fastpath-cue"
    mark, pf_out, calls = "", None, 0
    if picked is None:
        index, hint = None, ""
        if on and thinker:
            cands = prefilter_candidates(store, question, fp.get("runners_up") or [], pf)
            if pf["mode"] == "hint":
                # The whole index, untouched: `index` stays None, so the retry below
                # (narrowed nothing) cannot fire — a "nothing" here read everything.
                hint, n = hint_text(store, cands)
                mark = f" [prefilter hint n={n}"
                pf_out = {"mode": "hint", "candidates": n, "narrowed": False,
                          "retried": False, "index_chars": len(store.index_text()),
                          "hint_chars": len(hint)}
            else:
                narrowed, n = narrow_index(store, cands)
                # Too few candidates is the question the words and the vote both missed:
                # the whole index is the only safe reading of it.
                index = narrowed if n >= pf["prefilter_min"] else None
                mark = f" [prefilter fts n={n}" + ("" if index is not None else " too-few→full")
                pf_out = {"mode": "fts", "candidates": n, "narrowed": index is not None,
                          "retried": False, "index_chars": len(index if index is not None
                                                               else store.index_text())}
        picked = pick_by_meaning(store, thinker, question, top, index, hint) if thinker else None
        calls += picked is not None
        if picked == [] and index is not None and pf["fallback"]:
            # "Nothing" from a narrowed index may only mean the right line was cut.
            # Ask once more with the whole index; a second "nothing" is the answer —
            # a question this store knows nothing about must still be refused.
            picked = pick_by_meaning(store, thinker, question, top)
            calls += picked is not None
            mark += " retried-full"
            pf_out["retried"] = True
        mark += "]" if mark else ""
        if picked is None:
            picked, how = pick_by_words(store, question, top), "words(thinker unreachable)"
        elif not picked:
            # The thinker read the whole index and named nothing. That is an answer —
            # overriding it with word overlap would hand back look-alikes for a
            # question this store knows nothing about. Refusal is a feature.
            how = "meaning→none"
        else:
            how = "meaning"
        how += mark
    order = store.walk(picked, hops)
    parts, used, included = [], 0, []
    for s in order:
        room = chars if total_chars is None else min(chars, total_chars - used)
        if room <= 0:
            break                       # the budget is spent; say so rather than trim to nothing
        piece = f"=== {store.label}: {s} ===\n{fit(store.read(s), question, room)}"
        # A ceiling that is exceeded by a little is not a ceiling. `fit` keeps a memory's
        # opening whole (cutting from the top loses the frontmatter), so a piece can come
        # back larger than the room it was given — in which case it does not go in at all.
        if total_chars is not None and used + len(piece) + 2 > total_chars:
            break
        parts.append(piece)
        included.append(s)
        used += len(piece) + 2
    if order and not included and total_chars:
        # A budget too small for even one memory must not answer with silence. Give back
        # the best-ranked one, cut to fit and labelled as cut: a partial memory is an
        # answer, an empty context reads as "nothing is remembered".
        head = fit(store.read(order[0]), question, max(120, total_chars - 80))
        # The ceiling is on the WHOLE context, header included — the main loop above
        # accounts for it piece by piece, and this branch used to guess a fixed -60
        # margin that a long label + slug walked straight past.
        header = f"=== {store.label}: {order[0]} (truncated) ===\n"
        parts = [header + head[:max(0, total_chars - len(header))]]
        included = [order[0]]
    ctx = "\n\n".join(parts)
    store.note_read(included, "recall")
    # `thinker_calls` = asks that reached the thinker and got an answer (an unreachable
    # one is not a call; fastpath is 0). Only with the prefilter on: off, the reply is
    # byte-for-byte the old one and `how` alone says it.
    extra = ({"prefilter": pf_out, "thinker_calls": calls} if pf_out is not None else {})
    return {"store": store.name, "question": question, "how": how, "picked": picked,
            "fastpath_verdict": fp_verdict, "fastpath_ms": fp_ms,
            "fastpath_cue": fp.get("cue"),
            "walked": order, "included": included,
            "dropped_for_budget": [s for s in order if s not in included],
            "context": ctx, "chars": len(ctx), "chars_per_memory": chars,
            "total_chars": total_chars, "tokens_est": estimate(ctx),
            "elapsed_s": round(time.time() - t0, 2), **extra}
