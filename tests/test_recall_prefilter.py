"""Recall's prefilter: narrowing the index the thinker reads when tier zero is silent.

Checked with a stub thinker that keeps the system prompt it was handed: off changes
nothing; on hands over only the candidates' index lines (family lines whole, index
order kept); too few candidates means the whole index; a narrowed "nothing" is asked
again once with the whole index (or not, when told not to); a bad setting is off,
never a crash. No model anywhere.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distill_kura import fastpath                                 # noqa: E402
from distill_kura.recall import (PICK_SYS, narrow_index, pick_prompt,  # noqa: E402
                                 prefilter_cfg, recall)
from distill_kura.registry import Registry                        # noqa: E402
from distill_kura.store import Store                              # noqa: E402

ON = {"prefilter": "fts", "prefilter_min": 2}
NOFP = {"enabled": False}


class PromptThinker:
    """Answers from a list, one per call (the last repeats); keeps every system prompt."""
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def ask(self, system, user, **kw):
        self.prompts.append(system)
        return self.answers[min(len(self.prompts), len(self.answers)) - 1]


def a_store(tmp_path, name="s", extra=None) -> Store:
    s = Store(name=name, path=str(tmp_path / name), label=name, extra=extra or {})
    s.init_files()
    s.remember("ssd-tier-mission", "running a huge model off an SSD tier", "body [[cooling]]")
    s.remember("cooling", "the fans had to go in before the CPU run", "body")
    s.remember("kura-index", "蔵の索引は全文検索で引く", "索引を作り直す条件は改訂番号と記憶の数。")
    s.remember("glm-pick", "GLM に索引を渡して選ばせる", "遅いので候補を絞ってから渡す。")
    s.remember("poker-ladder", "decision making under uncertainty", "ai and go are short words")
    return s


def index_part(prompt: str, s: Store) -> str:
    head = PICK_SYS.format(label=s.label)
    assert prompt.startswith(head)          # the instructions themselves are untouched
    return prompt[len(head):]


# The reply keys that differ between two identical recalls (clocks, and where a run
# happened). Whole-reply comparisons drop these and nothing else — one place, so a key
# added later (`timings`, `path`) is excluded here and not by editing every test.
VOLATILE = frozenset({"elapsed_s", "fastpath_ms", "timings", "path"})


def stable(reply: dict) -> dict:
    return {k: v for k, v in reply.items() if k not in VOLATILE}


def test_off_is_the_old_reply_exactly(tmp_path):
    s = a_store(tmp_path)
    q = "索引の作り直し"
    base = recall(s, PromptThinker('["kura-index"]'), q, fastpath_cfg=NOFP)
    for cfg in (None, {}, {"prefilter": "off"}, {"prefilter": "bm25"}, {"prefilter": 1}):
        t = PromptThinker('["kura-index"]')
        d = recall(s, t, q, fastpath_cfg=NOFP, recall_cfg=cfg)
        assert t.prompts == [pick_prompt(s)]
        assert "prefilter" not in d
        assert stable(d) == stable(base)


def test_on_sends_only_candidate_lines_in_index_order(tmp_path):
    s = a_store(tmp_path)
    t = PromptThinker('["kura-index"]')
    d = recall(s, t, "索引の作り直し", fastpath_cfg=NOFP, recall_cfg=ON)
    sent = index_part(t.prompts[0], s).splitlines()
    full = [ln for ln in s._uncommented(s.index_text()).splitlines()]
    assert sent and all(ln in full for ln in sent)
    assert sent == [ln for ln in full if ln in sent]           # index order, not rank order
    assert any("kura-index.md" in ln for ln in sent)
    assert not any("poker-ladder.md" in ln or "cooling.md" in ln for ln in sent)
    assert d["how"] == f"meaning [prefilter fts n={d['prefilter']['candidates']}]"
    assert d["prefilter"]["narrowed"] and not d["prefilter"]["retried"]
    assert d["picked"] == ["kura-index"]


def test_too_few_candidates_send_the_whole_index(tmp_path):
    s = a_store(tmp_path)
    t = PromptThinker('["kura-index"]')
    d = recall(s, t, "索引の作り直し", fastpath_cfg=NOFP,
               recall_cfg={"prefilter": "fts", "prefilter_min": 50})
    assert t.prompts == [pick_prompt(s)]
    assert d["how"].startswith("meaning [prefilter fts n=") and d["how"].endswith(" too-few→full]")
    assert d["prefilter"]["narrowed"] is False


def test_narrowed_nothing_is_asked_again_once_with_the_whole_index(tmp_path):
    s = a_store(tmp_path)
    t = PromptThinker("[]", '["kura-index"]')
    d = recall(s, t, "索引の作り直し", fastpath_cfg=NOFP, recall_cfg=ON)
    assert len(t.prompts) == 2 and t.prompts[1] == pick_prompt(s)
    assert d["how"].startswith("meaning [prefilter fts n=") and d["how"].endswith(" retried-full]")
    assert d["picked"] == ["kura-index"] and d["prefilter"]["retried"]


def test_nothing_twice_is_still_nothing(tmp_path):
    s = a_store(tmp_path)
    t = PromptThinker("[]")
    d = recall(s, t, "索引の作り直し", fastpath_cfg=NOFP, recall_cfg=ON)
    assert len(t.prompts) == 2
    assert d["how"].startswith("meaning→none [prefilter") and d["picked"] == []


def test_fallback_off_answers_the_narrowed_nothing(tmp_path):
    s = a_store(tmp_path)
    t = PromptThinker("[]")
    d = recall(s, t, "索引の作り直し", fastpath_cfg=NOFP,
               recall_cfg={**ON, "prefilter_fallback": False})
    assert len(t.prompts) == 1
    assert d["how"].startswith("meaning→none [prefilter") and "retried" not in d["how"]


def test_unreachable_thinker_still_degrades_to_words(tmp_path):
    s = a_store(tmp_path)
    d = recall(s, PromptThinker(None), "索引の作り直し", fastpath_cfg=NOFP, recall_cfg=ON)
    assert d["how"].startswith("words(thinker unreachable) [prefilter")


def test_family_line_goes_whole(tmp_path):
    s = a_store(tmp_path)
    with open(s.index_path, "a", encoding="utf-8") as f:
        f.write("- 束ね — [蔵の索引](kura-index.md)/[ファン](cooling.md)\n")
    text, n = narrow_index(s, ["kura-index"])
    assert "- 束ね — [蔵の索引](kura-index.md)/[ファン](cooling.md)\n" in text
    assert n == 1


def test_comment_example_links_are_not_candidates(tmp_path):
    s = a_store(tmp_path)
    with open(s.index_path, "a", encoding="utf-8") as f:
        f.write("<!-- e.g. - [Title](kura-index.md) -->\n")
    text, _ = narrow_index(s, ["kura-index"])
    assert "<!--" not in text


def test_bad_settings_are_off_or_defaults(tmp_path):
    s = a_store(tmp_path)
    assert prefilter_cfg(s)["mode"] == "off"                       # no table at all
    c = prefilter_cfg(s, {"prefilter": "fts", "prefilter_top": "20", "prefilter_min": -1,
                          "prefilter_votes": True, "prefilter_fallback": "no"})
    assert c == {"mode": "fts", "fallback": True, "prefilter_top": 20,
                 "prefilter_votes": 10, "prefilter_min": 5}
    s2 = a_store(tmp_path, "t", extra={"recall": {"prefilter": "fts"}})
    assert prefilter_cfg(s2)["mode"] == "fts"                      # read from the store


def test_fastpath_runners_up_feed_the_candidates(tmp_path):
    s = a_store(tmp_path)
    q = "SSD and fans"                       # two memories, no clear winner
    r = fastpath.lookup(s, q, runners_up=5)
    assert r["verdict"] == "no-confident-hit" and r["hits"] == []
    assert set(r["runners_up"]) >= {"ssd-tier-mission", "cooling"}
    plain = fastpath.lookup(s, q)
    assert "runners_up" not in plain and plain["verdict"] == r["verdict"]
    t = PromptThinker('["cooling"]')
    d = recall(s, t, q, recall_cfg={**ON, "prefilter_top": 0})   # no words: the vote alone
    assert "cooling.md" in index_part(t.prompts[0], s)
    assert d["how"].startswith("meaning [prefilter fts n=")


def write_config(tmp_path, text):
    p = tmp_path / "kura.toml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_registry_reads_the_store_table(tmp_path):
    Store(name="m", path=str(tmp_path / "m")).init_files()
    reg = Registry.load(write_config(tmp_path, f"""
[stores.m]
path = "{tmp_path / 'm'}"
[stores.m.recall]
prefilter = "fts"
prefilter_top = 30
prefilter_fallback = false
"""))
    st = reg.store("m")
    assert st.extra["recall"]["prefilter_top"] == 30
    assert prefilter_cfg(st)["mode"] == "fts"


@pytest.mark.parametrize("val", ["fst", "someday", "FTS"])
def test_registry_refuses_an_unknown_prefilter_value_by_name(tmp_path, val):
    """The LOAD path: a mistyped mode stops the load and names the value. (recall()
    handed a bad table directly, with no registry in between, still reads it as off;
    that other path is test_bad_settings_are_off_or_defaults.)"""
    Store(name="m", path=str(tmp_path / "m")).init_files()
    with pytest.raises(ValueError, match=r"prefilter.*'" + val + "'"):
        Registry.load(write_config(tmp_path, f"""
[stores.m]
path = "{tmp_path / 'm'}"
[stores.m.recall]
prefilter = "{val}"
"""))


@pytest.mark.parametrize("bad", ['prefilter_tpo = 3', 'prefilter_top = "3"'])
def test_registry_refuses_typos_and_wrong_types(tmp_path, bad):
    Store(name="m", path=str(tmp_path / "m")).init_files()
    with pytest.raises(ValueError):
        Registry.load(write_config(tmp_path, f"""
[stores.m]
path = "{tmp_path / 'm'}"
[stores.m.recall]
{bad}
"""))


def test_a_global_recall_table_is_refused_with_where_it_goes(tmp_path):
    Store(name="m", path=str(tmp_path / "m")).init_files()
    with pytest.raises(ValueError, match=r"stores\.<name>\.recall"):
        Registry.load(write_config(tmp_path, f"""
[recall]
prefilter = "fts"
[stores.m]
path = "{tmp_path / 'm'}"
"""))


# Every input `prefilter_cfg` would quietly replace, and the combination that can
# never narrow. Each must stop `Registry.load()` and name the key and the value.
SILENT = [
    ('prefilter_top = -1', r"prefilter_top.*-1"),
    ('prefilter_votes = -1', r"prefilter_votes.*-1"),
    ('prefilter_min = -1', r"prefilter_min.*-1"),
    ('prefilter_min = 0', r"prefilter_min.*>= 1.*got 0"),
    ('prefilter_top = true', r"prefilter_top.*True"),
    ('prefilter_votes = false', r"prefilter_votes.*False"),
    ('prefilter_min = true', r"prefilter_min.*True"),
    ('prefilter_top = 20.0', r"prefilter_top.*20\.0"),
    ('prefilter_votes = 10.5', r"prefilter_votes.*10\.5"),
    ('prefilter_min = 5.0', r"prefilter_min.*5\.0"),
    ('prefilter_fallback = "no"', r"prefilter_fallback.*'no'"),
    ('prefilter_fallback = 0', r"prefilter_fallback.*0"),
    ('prefilter = 1', r"prefilter.*1"),
    ('prefilter_top = 0\nprefilter_votes = 0', r"prefilter_top and prefilter_votes are both 0"),
]


@pytest.mark.parametrize("bad,named", SILENT, ids=[b for b, _ in SILENT])
def test_registry_refuses_every_value_recall_would_quietly_replace(tmp_path, bad, named):
    Store(name="m", path=str(tmp_path / "m")).init_files()
    with pytest.raises(ValueError, match=r"stores\.m\.recall.*" + named):
        Registry.load(write_config(tmp_path, f"""
[stores.m]
path = "{tmp_path / 'm'}"
[stores.m.recall]
prefilter = "fts"
{bad}
""".replace('prefilter = "fts"\nprefilter = 1', 'prefilter = 1')))


@pytest.mark.parametrize("bad,_named", SILENT, ids=[b for b, _ in SILENT])
def test_the_same_values_handed_directly_do_not_raise(tmp_path, bad, _named):
    """No registry in between: `prefilter_cfg` still reads them defensively."""
    import tomllib
    s = Store(name="m", path=str(tmp_path / "m")); s.init_files()
    c = {"prefilter": "fts", **tomllib.loads(bad)}
    got = prefilter_cfg(s, c)
    assert got["mode"] in ("off", "fts") and isinstance(got["fallback"], bool)
    for k in ("prefilter_top", "prefilter_votes", "prefilter_min"):
        assert isinstance(got[k], int) and not isinstance(got[k], bool)
    assert recall(s, None, "q", recall_cfg=c)["how"].startswith("words")


@pytest.mark.parametrize("ok", [
    # the shadow store's measurement settings: must keep loading
    'prefilter = "fts"\nprefilter_top = 20\nprefilter_votes = 10\nprefilter_min = 5\nprefilter_fallback = true',
    'prefilter = "fts"\nprefilter_top = 0',                     # the vote alone
    'prefilter = "fts"\nprefilter_votes = 0',                   # the words alone
    'prefilter = "fts"\nprefilter_min = 1',
    'prefilter = "fts"\nprefilter_top = 9223372036854775807',   # huge: kept as written
    'prefilter = "off"\nprefilter_top = 0\nprefilter_votes = 0',  # off reads none of them
    'prefilter_top = 3',
])
def test_registry_keeps_loading_values_recall_takes_as_written(tmp_path, ok):
    Store(name="m", path=str(tmp_path / "m")).init_files()
    reg = Registry.load(write_config(tmp_path, f"""
[stores.m]
path = "{tmp_path / 'm'}"
[stores.m.recall]
{ok}
"""))
    import tomllib
    want = tomllib.loads(ok)
    got = prefilter_cfg(reg.store("m"))
    for k, v in want.items():
        key = {"prefilter": "mode", "prefilter_fallback": "fallback"}.get(k, k)
        assert got[key] == v


def test_direct_min_zero_reads_as_the_default_not_an_empty_index(tmp_path):
    s = a_store(tmp_path)
    assert prefilter_cfg(s, {"prefilter": "fts", "prefilter_min": 0})["prefilter_min"] == 5
