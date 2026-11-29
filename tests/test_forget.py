"""Forgetting: a person's explicit "erase this", done so it can be undone.

The memory leaves the index and the store's names; its file moves to
`_still/forgotten/`, and one line in `_still/tombstones.jsonl` records what was taken
and why. Nothing here needs a model.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distill_kura.store import (DISTILLER_ONLY, FROZEN, Store,  # noqa: E402
                                fingerprint)


class PowerLoss(RuntimeError):
    pass


def make(tmp_path, name="t", **kw) -> Store:
    s = Store(name=name, path=str(tmp_path / name), label=name, **kw)
    s.init_files()
    return s


def tomb_lines(s: Store) -> list[dict]:
    p = os.path.join(s.still, "tombstones.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8").read().splitlines()]


def test_a_forgotten_memory_cannot_be_reached_but_its_file_is_kept(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("old-phone", "the old phone number", "call 000",
                             title="Old phone")["ok"]
    assert s.remember_direct("other", "something else, see [[old-phone]]", "b")["ok"]
    r = s.forget("old-phone", "the person asked to erase it", by="test")
    assert r["ok"] and r["changed"] and r["index"] == "removed"
    assert r["kept_as"] == "_still/forgotten/old-phone.md"
    # gone from every reader
    assert not os.path.exists(s.file_of("old-phone"))
    assert "(old-phone.md)" not in s.index_text()
    assert s.resolve_exact("old-phone") is None and s.read_exact("old-phone") == ""
    assert "old-phone" not in s.walk(["other"], hops=2)
    assert s.doctor()["not_in_index"] == []
    # kept, byte for byte, where no glob of the store looks
    kept = open(os.path.join(s.path, r["kept_as"]), encoding="utf-8").read()
    assert "call 000" in kept and "old-phone" not in s.slugs()
    # exactly one mark, carrying what PR-K needs to recognise it again
    (t,) = tomb_lines(s)
    assert t["op"] == "forget" and t["slug"] == "old-phone" and t["by"] == "test"
    assert t["title"] == "Old phone" and t["description"] == "the old phone number"
    assert t["reason"] == "the person asked to erase it"
    assert t["body_sha256"] == fingerprint("call   000\n")      # whitespace-normalised
    assert [m["slug"] for m in s.live_tombstones()] == ["old-phone"]
    assert os.listdir(os.path.join(s.still, "wal")) == []


def test_one_link_leaves_a_grouped_line_and_the_siblings_stay(tmp_path):
    s = make(tmp_path)
    for sl in ("a", "b", "c"):
        assert s.remember_direct(sl, f"trigger {sl}", "body")["ok"]
    idx = s.index_text().splitlines()
    grouped = "- family — [A](a.md)/[B](b.md) / [C](c.md)"
    s._write_index("\n".join(l for l in idx if "(a.md)" not in l and "(b.md)" not in l
                             and "(c.md)" not in l) + "\n" + grouped + "\n")
    r = s.forget("b", "asked")
    assert r["ok"] and r["index"] == "grouped"
    assert "- family — [A](a.md) / [C](c.md)" in s.index_text().splitlines()
    assert s.forget("a", "asked")["ok"]
    assert "- family — [C](c.md)" in s.index_text().splitlines()
    # the last link on the line takes the line with it
    assert s.forget("c", "asked")["ok"]
    assert "family" not in s.index_text()


def test_a_grouped_line_with_no_separator_is_refused_untouched(tmp_path):
    s = make(tmp_path)
    for sl in ("a", "b"):
        assert s.remember_direct(sl, f"trigger {sl}", "body")["ok"]
    s._write_index("- family [A](a.md) and also [B](b.md)\n")
    before = s.index_text()
    r = s.forget("b", "asked")
    assert not r["ok"] and "grouped" in r["error"]
    assert s.index_text() == before and os.path.exists(s.file_of("b"))
    assert tomb_lines(s) == []


def test_an_unknown_name_is_refused_and_a_second_forget_is_a_noop(tmp_path):
    s = make(tmp_path)
    assert not s.forget("nobody", "asked")["ok"]
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    assert not s.forget("x", "  ")["ok"]                     # a reason is required
    assert s.forget("x", "asked")["changed"]
    rev = s.revision()
    r = s.forget("x", "asked again")
    assert r["ok"] and r["already"] and not r["changed"]
    assert len(tomb_lines(s)) == 1 and s.revision() == rev


def test_unforget_brings_it_back_and_the_ledger_only_grows(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x", title="X")["ok"]
    line = next(l for l in s.index_text().splitlines() if "(x.md)" in l)
    original = open(s.file_of("x"), "rb").read()
    assert s.forget("x", "asked")["ok"]
    r = s.unforget("x", by="test")
    assert r["ok"] and r["restored_from"] == "_still/forgotten/x.md"
    assert open(s.file_of("x"), "rb").read() == original
    assert line in s.index_text().splitlines()
    assert not os.path.exists(os.path.join(s.still, "forgotten", "x.md"))
    assert [t["op"] for t in tomb_lines(s)] == ["forget", "unforget"]
    assert s.live_tombstones() == []
    assert not s.unforget("x")["ok"]                          # nothing left to restore
    # forgotten again: the copy name does not collide with the history
    assert s.forget("x", "asked twice")["kept_as"] == "_still/forgotten/x.md"


def test_a_second_copy_of_the_same_name_never_overwrites_the_first(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "first", "one")["ok"]
    first = s.forget("x", "asked")["kept_as"]
    assert s.remember_direct("x", "second", "two")["ok"]
    second = s.forget("x", "asked")["kept_as"]
    assert first != second
    assert "one" in open(os.path.join(s.path, first), encoding="utf-8").read()
    assert "two" in open(os.path.join(s.path, second), encoding="utf-8").read()


def test_unforget_refuses_to_overwrite_a_memory_written_since(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "first", "one")["ok"]
    assert s.forget("x", "asked")["ok"]
    assert s.remember_direct("x", "new", "two")["ok"]
    assert not s.unforget("x")["ok"]
    assert "two" in s.read_exact("x")


@pytest.mark.parametrize("policy", [DISTILLER_ONLY, FROZEN])
def test_a_store_that_refuses_direct_writes_refuses_forget(tmp_path, policy):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    locked = Store(name="t", path=s.path, write_policy=policy)
    assert not locked.forget("x", "asked")["ok"]
    assert not locked.unforget("x")["ok"]
    assert os.path.exists(s.file_of("x")) and tomb_lines(s) == []


@pytest.mark.parametrize("survive", [0, 1, 2, 3])
def test_a_crash_inside_forget_is_finished_by_the_next_writer(tmp_path, monkeypatch, survive):
    """Cut `_apply` after `survive` of its four steps (copy aside, unlink, index,
    ledger). Before replay the store may be mid-way, but never in either forbidden
    state; a fresh Store's next mutation finishes the promise."""
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    real = Store._apply

    def dying(self, txdir, intent):
        if intent.get("op") == "forget":
            cut = dict(intent, files=intent["files"][:survive])
            if survive:
                for e in cut["files"]:
                    dest = os.path.join(self.path, e["target"])
                    if e.get("delete"):
                        os.unlink(dest)
                    else:
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(os.path.join(txdir, e["payload"]), "rb") as f:
                            self._replace_file(dest, f.read())
            raise PowerLoss()
        return real(self, txdir, intent)

    monkeypatch.setattr(Store, "_apply", dying)
    with pytest.raises(PowerLoss):
        s.forget("x", "asked")
    monkeypatch.undo()
    on_disk = os.path.exists(s.file_of("x"))
    indexed = "(x.md)" in s.index_text()
    marked = bool(tomb_lines(s))
    assert not (indexed is False and on_disk)                # unindexed but present
    assert not (marked and (on_disk or indexed))             # marked but still there
    s2 = Store(name="t", path=s.path)
    assert s2.remember_direct("y", "trigger y", "b")["ok"]
    assert not os.path.exists(s2.file_of("x")) and "(x.md)" not in s2.index_text()
    assert [t["slug"] for t in tomb_lines(s2)] == ["x"]
    assert os.path.exists(os.path.join(s2.still, "forgotten", "x.md"))
    d = s2.doctor()
    assert d["broken_wal"] == [] and d["not_in_index"] == []


def test_a_forged_intent_cannot_unlink_the_index_or_name_other_still_files(tmp_path):
    import hashlib
    s = make(tmp_path)

    def forge(txid, files):
        txdir = os.path.join(s._wal_dir, txid)
        os.makedirs(txdir)
        with open(os.path.join(txdir, "payload-0"), "wb") as f:
            f.write(b"x")
        with open(os.path.join(txdir, "intent.json"), "w", encoding="utf-8") as f:
            json.dump({"txid": txid, "slug": "x", "op": "forget", "next_revision": 9,
                       "files": files}, f)
        return txdir

    sha = hashlib.sha256(b"x").hexdigest()
    assert s._wal_intact(forge("1-1", [{"target": "MEMORY.md", "delete": True}])) is None
    assert s._wal_intact(forge("2-1", [{"target": "_still/tombstones.jsonl",
                                         "delete": True}])) is None
    for i, t in enumerate(("_still/gate.key", "_still/forgotten/../gate.key.md",
                           "_still/forgotten/sub/x.md"), start=3):
        assert s._wal_intact(forge(f"{i}-1", [{"target": t, "payload": "payload-0",
                                               "sha256": sha}])) is None
    assert s._wal_intact(forge("9-1", [{"target": "_still/forgotten/x.md",
                                         "payload": "payload-0", "sha256": sha}]))


def test_prose_that_merely_names_the_file_is_not_an_entry(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    s._write_index(s.index_text() + "- note: see 作法(x.md) for the habit\n")
    assert s.forget("x", "asked")["index"] == "removed"
    assert "- note: see 作法(x.md) for the habit" in s.index_text().splitlines()
