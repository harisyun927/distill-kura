"""A full-text index of one store: SQLite FTS5, ranked by BM25.

`recall` used to hand the WHOLE index to the thinker whenever tier zero was
silent. This module is the part that lets a caller hand it a short list instead:
`search(store, question)` returns the memories whose words the question shares,
best first, in a few milliseconds and with no model in the loop.

It is NOT canonical. The Markdown files are; this is a reading of them, kept in
`_still/fts.sqlite`, rebuilt from nothing whenever the store moves (the same
stamp tier zero keys its cache on: index mtime, memory count, revision) or the
file cannot be read. It is built in a sibling file and renamed into place, so a
crash mid-build leaves the old index or none — never half of one.

Two tables, because Japanese has no spaces and trigrams cannot see two letters:
  tri   — trigram tokenizer over slug / title / description / tags / hook / body.
          Any term of three or more characters is a substring match.
  short — the same text as ASCII words plus every 2-gram of the non-ASCII runs,
          read by unicode61. A two-character term (`索引`, `ai`) is one token here,
          so it gets a real BM25 score and an index lookup, not a LIKE scan.
Retired memories stay in, as tier zero keeps them: their index line wears the
retirement face, and that face is indexed with the rest of the hook.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import unicodedata
from typing import TYPE_CHECKING

from . import fastpath
from .store import FROZEN

if TYPE_CHECKING:
    from .store import Store

FILE = "fts.sqlite"
VERSION = 2                     # bumped when the schema or what is indexed changes
TRI_WEIGHTS = (0.0, 3.0, 3.0, 2.0, 2.0, 2.0, 1.0)   # ident (unindexed), slug, title, description, tags, hook, body
SHORT_WEIGHT = 0.5              # a 2-gram says less than a 3-gram
MAX_OR_TERMS = 64               # bounds the fallback query of a long question

_NON_ASCII_RUN = re.compile(r"[^\W_a-z0-9]+")
_ASCII_WORD = re.compile(r"[a-z0-9]+")
# A question's own words: ASCII words, katakana runs, kanji runs. Hiragana alone is
# mostly particles and is left to the trigram chunks of the fallback.
_TERM = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*|[ァ-ヿ]+|[一-龠々〆ヵヶ]+")
_CJK_WORD = re.compile(r"[ァ-ヿ]+|[一-龠々〆ヵヶ]+")

_LOCK = threading.Lock()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def _short_doc(text: str) -> str:
    out = _ASCII_WORD.findall(text)
    for run in _NON_ASCII_RUN.findall(text):
        out += [run[i:i + 2] for i in range(len(run) - 1)]
    return " ".join(out)


def path_of(store: Store) -> str:
    return os.path.join(store.still, FILE)


# ── building ─────────────────────────────────────────────────────────────

def _rows(store: Store):
    titles, hooks = fastpath._index_lines(store)    # one reading of the index lines
    for slug in store.slugs():
        text = store.read_exact(slug)
        fm = store._frontmatter_of(text)
        names = dict.fromkeys(t for t in (fm.get("name", ""), titles.get(slug, "")) if t)
        # the first field is the slug exactly as the store names it (what `read_exact`
        # takes back); only the fields after it are normalised, for matching
        yield (slug,) + tuple(_norm(v) for v in (
            slug, " ".join(names), fm.get("description", ""),
            " ".join(store._tags_of(fm)), hooks.get(slug, ""), store._split(text)[1]))


def _fill(con: sqlite3.Connection, store: Store, stamp: list) -> None:
    con.executescript(
        "CREATE VIRTUAL TABLE tri USING fts5(ident UNINDEXED, slug, title, description, tags, hook, body,"
        " tokenize='trigram');"
        "CREATE VIRTUAL TABLE short USING fts5(slug UNINDEXED, grams,"
        " tokenize='unicode61 remove_diacritics 0');"
        "CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);")
    n = 0
    for row in _rows(store):
        con.execute("INSERT INTO tri VALUES (?,?,?,?,?,?,?)", row)
        con.execute("INSERT INTO short VALUES (?,?)", (row[0], _short_doc(" ".join(row[1:]))))
        n += 1
    con.executemany("INSERT INTO meta VALUES (?,?)", [
        ("stamp", json.dumps(stamp)), ("version", str(VERSION)), ("count", str(n))])
    con.commit()


def _fresh(con: sqlite3.Connection, stamp: list) -> bool:
    got = dict(con.execute("SELECT k, v FROM meta"))
    return got.get("stamp") == json.dumps(stamp) and got.get("version") == str(VERSION)


def _open_ro(path: str, stamp: list, frozen: bool = False) -> sqlite3.Connection | None:
    """The index on disk if it is there, readable and current; otherwise None.
    Read-only either way; on a frozen store also `immutable`, so SQLite takes no lock
    and makes no `-journal` / `-wal` / `-shm` beside the file, whatever the file is."""
    if not os.path.exists(path):
        return None
    con = None
    try:
        uri = f"file:{path}?mode=ro" + ("&immutable=1" if frozen else "")
        con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        if _fresh(con, stamp):
            return con
    except sqlite3.Error:
        pass                    # not a database, a missing table, a torn file: rebuild
    if con is not None:
        con.close()
    return None


# ── the one door into the store folder ───────────────────────────────────
# Everything this module does to the store directory that is not a read goes
# through `_writable` first: making `_still`, the temp file, the rename, removing a
# damaged index. Only `build` and `_discard` do any of that, and both start here,
# so "would this run on a frozen store?" has one answer in one place.

def _writable(store: Store) -> None:
    if store.write_policy == FROZEN:
        raise PermissionError(f"store {store.name!r} is frozen")


def _discard(store: Store) -> None:
    """Remove a damaged index so the next ask rebuilds it. Never on a frozen store."""
    _writable(store)
    try:
        os.remove(path_of(store))
    except FileNotFoundError:
        pass


def build(store: Store) -> str:
    """Write a fresh index for the store and return its path. Built aside, renamed in.
    A frozen store is never written to: the answer then lives in memory (`_connect`)."""
    _writable(store)
    stamp = list(fastpath._stamp(store))       # BEFORE reading: a pour mid-build re-stales it
    target = path_of(store)
    os.makedirs(store.still, exist_ok=True)
    tmp = f"{target}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        con = sqlite3.connect(tmp)
        try:
            _fill(con, store, stamp)
        finally:
            con.close()
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target


def _connect(store: Store, disk: bool = True) -> sqlite3.Connection:
    """An index to ask: the file if it is current, else a fresh build, else one held in
    memory. `disk=False` skips the file altogether (it was found damaged and could
    not be removed). A frozen store is only ever read: `build` refuses it at its door."""
    stamp = list(fastpath._stamp(store))
    if not disk:
        return _in_memory(store, stamp)
    frozen = store.write_policy == FROZEN
    path = path_of(store)
    con = _open_ro(path, stamp, frozen)
    if con is not None:
        return con
    with _LOCK:                                 # two threads must not both pay the build
        con = _open_ro(path, stamp, frozen)
        if con is not None:
            return con
        try:
            build(store)                        # frozen: PermissionError, nothing touched
            con = _open_ro(path, stamp, frozen)
        except (OSError, sqlite3.Error):
            con = None
        if con is None:         # frozen, `_still` not writable, or the store moved mid-build:
            con = _in_memory(store, stamp)      # answer anyway
        return con


def _in_memory(store: Store, stamp: list) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:", check_same_thread=False)
    _fill(con, store, stamp)
    return con


# ── asking ───────────────────────────────────────────────────────────────

def _quote(term: str) -> str:
    """A term as an FTS5 string: `AND`, `*`, `"`, `NEAR(` inside it are just text."""
    return '"' + term.replace('"', '""') + '"'


def _plan(query: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """(long terms, short terms, long OR chunks, short OR chunks) of a question."""
    q = _norm(query)
    terms = list(dict.fromkeys(t for t in _TERM.findall(q) if len(t) >= 2))
    long_t = [t for t in terms if len(t) >= 3]
    short_t = [t for t in terms if len(t) == 2]
    # 3-char pieces only of the runs without spaces: an English word is already a term,
    # and its pieces ("lin" of "zeppelin") would match "cooling".
    chunks = [r[i:i + 3] for r in _NON_ASCII_RUN.findall(q) if len(r) >= 3
              for i in range(len(r) - 2)]
    pairs = [w[i:i + 2] for w in _CJK_WORD.findall(q) if len(w) >= 3
             for i in range(len(w) - 1)]
    long_or = list(dict.fromkeys(long_t + chunks))[:MAX_OR_TERMS]
    short_or = list(dict.fromkeys(short_t + pairs))[:MAX_OR_TERMS]
    return long_t, short_t, long_or, short_or


def _match(con, table: str, terms: list[str], op: str) -> dict[str, float] | None:
    if not terms:
        return None
    if table == "tri":
        rank, mul = "bm25(tri, " + ", ".join(map(str, TRI_WEIGHTS)) + ")", 1.0
    else:
        rank, mul = "bm25(short)", SHORT_WEIGHT
    expr = f" {op} ".join(_quote(t) for t in terms)
    col = "ident" if table == "tri" else "slug"
    rows = con.execute(f"SELECT {col}, {rank} FROM {table} WHERE {table} MATCH ?", (expr,))
    return {slug: -b * mul for slug, b in rows}


def _ranked(con, long_t: list[str], short_t: list[str], op: str) -> list[tuple[str, float]]:
    parts = [p for p in (_match(con, "tri", long_t, op), _match(con, "short", short_t, op))
             if p is not None]
    if not parts:
        return []
    keys = set(parts[0])
    for p in parts[1:]:
        keys = keys & set(p) if op == "AND" else keys | set(p)
    score = {k: sum(p.get(k, 0.0) for p in parts) for k in keys}   # unrounded: ranks the list
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def search(store: Store, query: str, limit: int = 20) -> list[tuple[str, float]]:
    """→ [(slug, score), …], best first, at most `limit`. Higher score = better.

    First every term of the question must match (AND). If that leaves room under
    `limit`, the rest is filled from an OR of the terms and of the question's 3-char
    and 2-char pieces — a natural question rarely shares ALL its words with one
    memory, but the memories it is about share many of its pieces. Scores are BM25
    (sign flipped) and comparable only within one of the two passes; the order of
    the list is the answer. An empty list means nothing shared a piece."""
    long_t, short_t, long_or, short_or = _plan(query)
    if limit <= 0 or not (long_or or short_or) or not os.path.isdir(store.path):
        return []
    disk = True
    for attempt in (0, 1):
        con = _connect(store, disk)
        try:
            hits = _ranked(con, long_t, short_t, "AND")
            seen = {s for s, _ in hits}
            if len(hits) < limit:
                hits += [h for h in _ranked(con, long_or, short_or, "OR") if h[0] not in seen]
            return [(s, round(x, 6)) for s, x in hits[:limit]]    # rounded only on the way out
        except sqlite3.DatabaseError:
            if attempt:
                raise
            try:                    # readable meta, torn pages: drop it and build again
                _discard(store)
            except OSError:         # frozen, or it would not go: leave it, ask in memory
                disk = False
        finally:
            con.close()
    return []
