"""Recall's prefilter = "hint": the whole index is sent unchanged, the candidates ride
after the question.

Checked with a stub thinker that keeps both turns it was handed: the system prompt is
byte for byte the warmed one; the user turn is the question, then `HINT_HEAD` and one
`- slug — title` line per candidate, built from the index alone; no candidate means
the bare question; a "nothing" is never asked again. No model anywhere.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distill_kura.recall import (HINT_HEAD, hint_text, pick_prompt,  # noqa: E402
                                 prefilter_cfg, recall)
from distill_kura.registry import Registry                         # noqa: E402
from distill_kura.store import Store                               # noqa: E402
from test_recall_prefilter import NOFP, a_store, write_config      # noqa: E402

HINT = {"prefilter": "hint"}
Q = "索引の作り直し"


class TurnThinker:
    """Answers from a list, one per call (the last repeats); keeps (system, user)."""
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[tuple[str, str]] = []

    def ask(self, system, user, **kw):
        self.calls.append((system, user))
        return self.answers[min(len(self.calls), len(self.answers)) - 1]


def test_hint_keeps_the_system_prompt_and_appends_after_the_question(tmp_path):
    s = a_store(tmp_path)
    t = TurnThinker('["kura-index"]')
    d = recall(s, t, Q, fastpath_cfg=NOFP, recall_cfg=HINT)
    assert len(t.calls) == 1
    system, user = t.calls[0]
    assert system == pick_prompt(s)                     # byte for byte the warmed prompt
    assert user.startswith(Q + HINT_HEAD)
    assert "- kura-index — 蔵の索引は全文検索で引く" in user
    assert d["picked"] == ["kura-index"]
    n = d["prefilter"]["candidates"]
    assert n >= 1 and d["how"] == f"meaning [prefilter hint n={n}]"
    assert d["prefilter"] == {"mode": "hint", "candidates": n, "narrowed": False,
                              "retried": False, "index_chars": len(s.index_text()),
                              "hint_chars": len(user) - len(Q)}
    assert d["thinker_calls"] == 1


def test_hint_text_is_only_index_strings_never_the_question_or_a_body(tmp_path):
    s = a_store(tmp_path)
    text, n = hint_text(s, ["kura-index", "glm-pick"])
    assert n == 2 and text.startswith(HINT_HEAD)
    rows = text[len(HINT_HEAD):].split("\n")
    assert rows == ["- kura-index — 蔵の索引は全文検索で引く",
                    "- glm-pick — GLM に索引を渡して選ばせる"]   # candidate order
    index = s.index_text()
    for row in rows:
        slug, title = row[2:].split(" — ", 1)
        assert f"[{title}]({slug}.md)" in index
    for body in ("索引を作り直す条件は改訂番号と記憶の数。", "遅いので候補を絞ってから渡す。"):
        assert body not in text
    # through recall: nothing after the question repeats the question
    t = TurnThinker("[]")
    recall(s, t, Q, fastpath_cfg=NOFP, recall_cfg=HINT)
    assert Q not in t.calls[0][1][len(Q):]


def test_names_not_in_the_index_are_skipped_not_fatal(tmp_path):
    s = a_store(tmp_path)
    text, n = hint_text(s, ["no-such-memory", "../other/secret", "kura-index", "kura-index", ""])
    assert n == 1 and text == HINT_HEAD + "- kura-index — 蔵の索引は全文検索で引く"
    assert hint_text(s, ["no-such-memory"]) == ("", 0)
    assert hint_text(s, []) == ("", 0)


def test_an_index_line_without_a_memory_is_not_named(tmp_path):
    s = a_store(tmp_path)
    with open(s.index_path, "a", encoding="utf-8") as f:
        f.write("- [消えた記憶](gone-memory.md)\n<!-- e.g. - [Title](its-slug.md) -->\n")
    assert hint_text(s, ["gone-memory", "its-slug"]) == ("", 0)


def test_hint_with_no_candidates_sends_the_bare_question(tmp_path):
    s = a_store(tmp_path)
    t = TurnThinker("[]")
    d = recall(s, t, "zzzz qqqq", fastpath_cfg=NOFP, recall_cfg=HINT)
    assert t.calls == [(pick_prompt(s), "zzzz qqqq")]
    assert d["how"] == "meaning→none [prefilter hint n=0]"
    assert d["prefilter"]["hint_chars"] == 0 and d["thinker_calls"] == 1


def test_hint_nothing_is_not_asked_again(tmp_path):
    s = a_store(tmp_path)
    for cfg in (HINT, {**HINT, "prefilter_fallback": True}):
        t = TurnThinker("[]")
        d = recall(s, t, Q, fastpath_cfg=NOFP, recall_cfg=cfg)
        assert len(t.calls) == 1 and d["how"].startswith("meaning→none [prefilter hint")
        assert d["picked"] == [] and not d["prefilter"]["retried"]


def test_hint_ignores_prefilter_min(tmp_path):
    s = a_store(tmp_path)
    t = TurnThinker('["kura-index"]')
    d = recall(s, t, Q, fastpath_cfg=NOFP, recall_cfg={**HINT, "prefilter_min": 50})
    assert t.calls[0][0] == pick_prompt(s) and HINT_HEAD in t.calls[0][1]
    assert "too-few" not in d["how"]


def test_hint_unreachable_thinker_still_degrades_to_words(tmp_path):
    s = a_store(tmp_path)
    d = recall(s, TurnThinker(None), Q, fastpath_cfg=NOFP, recall_cfg=HINT)
    assert d["how"].startswith("words(thinker unreachable) [prefilter hint")
    assert d["thinker_calls"] == 0


@pytest.mark.parametrize("cfg", [None, {}, {"prefilter": "off"}, {"prefilter": "bm25"}])
def test_off_sends_the_bare_question_as_before(tmp_path, cfg):
    s = a_store(tmp_path)
    t = TurnThinker('["kura-index"]')
    recall(s, t, Q, fastpath_cfg=NOFP, recall_cfg=cfg)
    assert t.calls == [(pick_prompt(s), Q)]


# ── the registry: "hint" loads; the keys it reads and the ones it does not ────

def _load(tmp_path, body):
    Store(name="m", path=str(tmp_path / "m")).init_files()
    return Registry.load(write_config(tmp_path, f"""
[stores.m]
path = "{tmp_path / 'm'}"
[stores.m.recall]
{body}
"""))


@pytest.mark.parametrize("ok", [
    'prefilter = "hint"',
    'prefilter = "hint"\nprefilter_top = 20\nprefilter_votes = 10',
    'prefilter = "hint"\nprefilter_top = 0',                      # the vote alone
    'prefilter = "hint"\nprefilter_votes = 0',                    # the words alone
    # read by nothing under hint: written, they still load
    'prefilter = "hint"\nprefilter_min = 5\nprefilter_fallback = false',
])
def test_registry_loads_hint(tmp_path, ok):
    assert prefilter_cfg(_load(tmp_path, ok).store("m"))["mode"] == "hint"


@pytest.mark.parametrize("bad,named", [
    ('prefilter_top = 0\nprefilter_votes = 0', r"both 0.*'hint'"),
    ('prefilter_top = -1', r"prefilter_top.*-1"),
    ('prefilter_min = 0', r"prefilter_min.*>= 1.*got 0"),         # a range is a range
    ('prefilter_fallback = "no"', r"prefilter_fallback.*'no'"),
])
def test_registry_refuses_bad_hint_values_by_name(tmp_path, bad, named):
    with pytest.raises(ValueError, match=r"stores\.m\.recall.*" + named):
        _load(tmp_path, 'prefilter = "hint"\n' + bad)
