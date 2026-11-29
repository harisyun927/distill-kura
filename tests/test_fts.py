"""The full-text index: a derived reading of the store, never its source.

The contract checked here: Japanese, two-character and ASCII questions find their
memory; FTS5 syntax in a question is text, not an error; an empty store answers
empty; a changed store is re-read without anyone asking; a torn or foreign index
file is rebuilt rather than trusted. No model anywhere.
"""
from __future__ import annotations

import os
import sqlite3
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distill_kura import fts                            # noqa: E402
from distill_kura.store import Store                    # noqa: E402


def a_store(tmp_path, name="s") -> Store:
    s = Store(name=name, path=str(tmp_path / name), label=name)
    s.init_files()
    s.remember("ssd-tier-mission", "running a huge model off an SSD tier", "body [[cooling]]")
    s.remember("cooling", "the fans had to go in before the CPU run", "body")
    s.remember("kura-index", "蔵の索引は全文検索で引く", "索引を作り直す条件は改訂番号と記憶の数。")
    s.remember("glm-pick", "GLM に索引を渡して選ばせる", "遅いので候補を絞ってから渡す。")
    s.remember("poker-ladder", "decision making under uncertainty", "ai and go are short words")
    return s


def slugs(hits):
    return [s for s, _ in hits]


def test_a_japanese_word_finds_its_memory(tmp_path):
    s = a_store(tmp_path)
    hits = fts.search(s, "全文検索はどう使う？")
    assert slugs(hits)[0] == "kura-index"
    assert all(isinstance(x, float) for _, x in hits)
    assert os.path.exists(fts.path_of(s))


def test_a_two_character_word_is_found(tmp_path):
    """Trigrams cannot see `索引`; the 2-gram table must."""
    s = a_store(tmp_path)
    got = slugs(fts.search(s, "索引"))
    assert set(got) == {"kura-index", "glm-pick"}
    assert slugs(fts.search(s, "ai")) == ["poker-ladder"]    # a word, not inside "training"


def test_ascii_words_and_the_slug(tmp_path):
    s = a_store(tmp_path)
    assert slugs(fts.search(s, "what did we decide about the ssd-tier-mission?"))[0] \
        == "ssd-tier-mission"
    assert slugs(fts.search(s, "CPU fans"))[0] == "cooling"
    assert slugs(fts.search(s, "ＧＬＭ"))[0] == "glm-pick"      # full-width folds to ASCII


def test_fts5_syntax_in_a_question_is_only_text(tmp_path):
    s = a_store(tmp_path)
    for q in ['"', '""', "*", "AND", "OR NOT", "NEAR(a b)", "col:ssd", "^ssd",
              'ssd" OR "x', "(((", "a - b + c", "?", "SSD AND (fans OR", "{x} [y]"]:
        fts.search(s, q)                                     # must not raise
    assert slugs(fts.search(s, 'ssd-tier "mission"*'))[0] == "ssd-tier-mission"


def test_falls_back_to_pieces_when_no_memory_has_every_word(tmp_path):
    s = a_store(tmp_path)
    # No memory has both 'GLM' and 'fans': AND is empty, the OR pass still answers.
    got = slugs(fts.search(s, "GLM fans"))
    assert set(got) == {"glm-pick", "cooling"}
    # all hiragana but one kanji run: only 3-char pieces can reach it
    assert "glm-pick" in slugs(fts.search(s, "おそいので候補をしぼる"))


def test_empty_store_empty_question_and_limit(tmp_path):
    e = Store(name="e", path=str(tmp_path / "e"), label="e")
    e.init_files()
    assert fts.search(e, "anything at all") == []
    s = a_store(tmp_path)
    assert fts.search(s, "") == [] and fts.search(s, "   ？！") == []
    assert len(fts.search(s, "索引", limit=1)) == 1
    assert fts.search(s, "索引", limit=0) == []
    missing = Store(name="m", path=str(tmp_path / "nope"), label="m")
    assert fts.search(missing, "ssd") == []
    assert not os.path.exists(tmp_path / "nope")


def test_a_pour_and_a_rewrite_are_seen_without_a_restart(tmp_path):
    s = a_store(tmp_path)
    assert fts.search(s, "zeppelin") == []
    s.remember("airship", "something over the field", "a zeppelin, seen at dawn")
    assert slugs(fts.search(s, "zeppelin")) == ["airship"]
    # a body rewrite: same count, and the index title stays what it was
    s.remember("airship", "something over the field", "a blimp, seen at dawn")
    assert fts.search(s, "zeppelin") == []
    assert slugs(fts.search(s, "blimp")) == ["airship"]


def test_a_revision_alone_rebuilds(tmp_path):
    """The stamp tier zero uses: a moved revision with no other change re-reads."""
    s = a_store(tmp_path)
    fts.search(s, "ssd")
    con = sqlite3.connect(fts.path_of(s))
    stamp = dict(con.execute("SELECT k, v FROM meta"))["stamp"]
    con.close()
    s._bump_revision()
    fts.search(s, "ssd")
    con = sqlite3.connect(fts.path_of(s))
    assert dict(con.execute("SELECT k, v FROM meta"))["stamp"] != stamp
    con.close()


def test_a_torn_index_file_is_rebuilt_not_trusted(tmp_path):
    s = a_store(tmp_path)
    fts.search(s, "ssd")
    with open(fts.path_of(s), "wb") as f:
        f.write(b"this is not a database" * 100)
    assert slugs(fts.search(s, "ssd tier"))[0] == "ssd-tier-mission"
    con = sqlite3.connect(fts.path_of(s))
    assert dict(con.execute("SELECT k, v FROM meta"))["count"] == "5"
    con.close()


def test_a_foreign_sqlite_file_is_rebuilt(tmp_path):
    s = a_store(tmp_path)
    os.makedirs(s.still, exist_ok=True)
    con = sqlite3.connect(fts.path_of(s))
    con.execute("CREATE TABLE other(x)")
    con.commit()
    con.close()
    assert slugs(fts.search(s, "cooling"))[0] == "cooling"


def test_no_temp_file_is_left_behind(tmp_path):
    s = a_store(tmp_path)
    fts.search(s, "ssd")
    assert [f for f in os.listdir(s.still) if f.startswith(fts.FILE + ".tmp")] == []


def test_an_unwritable_still_still_answers(tmp_path, monkeypatch):
    s = a_store(tmp_path)

    def refuse(store):
        raise OSError("read-only")
    monkeypatch.setattr(fts, "build", refuse)
    assert slugs(fts.search(s, "ssd tier"))[0] == "ssd-tier-mission"
    assert not os.path.exists(fts.path_of(s))


def test_a_frozen_store_gets_no_index_file(tmp_path):
    s = a_store(tmp_path)
    shutil.rmtree(s.still)
    s.write_policy = "frozen"
    assert slugs(fts.search(s, "ssd tier"))[0] == "ssd-tier-mission"
    assert not os.path.exists(fts.path_of(s))
    assert not os.path.exists(s.still)


def test_the_slug_returned_is_the_file_name_as_it_is(tmp_path):
    s = Store(name="c", path=str(tmp_path / "c"), label="c")
    s.init_files()
    with open(os.path.join(s.path, "Example.md"), "w", encoding="utf-8") as f:
        f.write("---\nname: Example\ndescription: a mixed case file\n---\nzeppelinword body\n")
    got = slugs(fts.search(s, "zeppelinword"))
    assert got == ["Example"]
    assert s.read_exact(got[0])


def test_ties_in_the_rounded_score_are_ordered_by_the_real_score(tmp_path):
    """Two memories 1e-9 apart in BM25 must not be reordered by slug."""
    s = a_store(tmp_path)
    con = fts._connect(s)
    real = {"b": 1.0000004, "a": 1.0000001}        # rounds to the same 6 places
    monkey = {"tri": real, "short": {}}
    orig = fts._match
    try:
        fts._match = lambda c, table, terms, op: monkey[table] if terms else None
        hits = fts._ranked(con, ["x"], [], "AND")
    finally:
        fts._match = orig
        con.close()
    assert [k for k, _ in hits] == ["b", "a"]
