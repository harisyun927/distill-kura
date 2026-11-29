"""Forgetting: a person's explicit "erase this", done so it can be undone.

The memory leaves the index and the store's names; its file moves to
`_still/forgotten/`, and one line in `_still/tombstones.jsonl` records what was taken
and why — but only in a store whose owner set `forget_policy = "apply"`. Everywhere
else `forget` is the dry run AGENTS.md asks for: it says what would happen and modifies
nothing. Nothing here needs a model.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distill_kura.store import (DISTILLER_ONLY, FORGET_APPLY, FROZEN,  # noqa: E402
                                Store, fingerprint)


class PowerLoss(RuntimeError):
    pass


def make(tmp_path, name="t", **kw) -> Store:
    """A store whose owner turned forgetting on — the behaviour under test below the
    dry-run tests. `forget_policy=None` leaves the default."""
    kw.setdefault("forget_policy", FORGET_APPLY)
    if kw["forget_policy"] is None:
        del kw["forget_policy"]
    s = Store(name=name, path=str(tmp_path / name), label=name, **kw)
    s.init_files()
    return s


def tomb_lines(s: Store) -> list[dict]:
    p = os.path.join(s.still, "tombstones.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8").read().splitlines()]


def snapshot(root) -> dict:
    """Every path under `root` (links not followed) → its bytes, or the link target."""
    out = {}
    for d, dirs, files in os.walk(root):
        for n in dirs + files:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                out[rel] = ("link", os.readlink(p))
            elif os.path.isfile(p):
                out[rel] = open(p, "rb").read()
            else:
                out[rel] = "dir"
    return out


# ── the default: a dry run that modifies nothing ─────────────────────────────
def test_by_default_forget_is_a_dry_run_that_changes_nothing(tmp_path):
    s = make(tmp_path, forget_policy=None)
    assert s.forget_policy == "dry-run"
    assert s.remember_direct("old-phone", "the old phone number", "call 000",
                             title="Old phone")["ok"]
    assert s.remember_direct("other", "something else, see [[old-phone]]",
                             "see [[old-phone]]")["ok"]
    line = next(l for l in s.index_text().splitlines() if "(old-phone.md)" in l)
    before = snapshot(s.path)
    r = s.forget("old-phone", "the person asked to erase it", by="test")
    assert snapshot(s.path) == before
    assert not os.path.exists(os.path.join(s.still, "forgotten"))
    assert not os.path.exists(os.path.join(s.still, "tombstones.jsonl"))
    assert r["ok"] and r["applied"] is False and r["dry_run"] is True
    assert r["changed"] is False and r["forget_policy"] == "dry-run"
    assert r["would_move"] == "old-phone.md"
    assert r["would_keep_as"] == "_still/forgotten/old-phone.md"
    assert r["index_lines"] == [line] and r["index_edits"] == [] and r["grouped"] is False
    assert r["linked_from"] == ["other"] and r["would_refuse"] == []
    assert s.resolve_exact("old-phone") == "old-phone" and s.live_tombstones() == []
    # nothing was forgotten, so unforget has nothing to do and touches nothing either
    assert not s.unforget("old-phone")["ok"]
    assert snapshot(s.path) == before


def test_a_dry_run_reports_a_grouped_edit_and_every_refusal(tmp_path):
    s = make(tmp_path, forget_policy=None)
    for sl in ("a", "b"):
        assert s.remember_direct(sl, f"trigger {sl}", "body")["ok"]
    s._write_index("- family — [A](a.md) / [B](b.md)\n")
    r = s.forget("b", "  ")
    assert r["ok"] and not r["applied"] and r["grouped"] is True
    assert r["index_edits"] == [{"before": "- family — [A](a.md) / [B](b.md)",
                                 "after": "- family — [A](a.md)"}]
    assert r["would_refuse"] == ["forget needs a reason (it is kept in the tombstone)"]
    s._write_index("- family [A](a.md) and also [B](b.md)\n")
    (why,) = s.forget("b", "asked")["would_refuse"]
    assert "grouped" in why and "and also" in why
    assert not s.forget("nobody", "asked")["ok"]


def test_a_dry_run_runs_on_a_frozen_store_and_names_the_refusal(tmp_path):
    s = make(tmp_path, forget_policy=None)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    frozen = Store(name="t", path=s.path, write_policy=FROZEN)
    before = snapshot(s.path)
    r = frozen.forget("x", "asked")
    assert r["ok"] and r["applied"] is False and r["would_move"] == "x.md"
    assert any("frozen" in w for w in r["would_refuse"])
    assert snapshot(s.path) == before


@pytest.mark.parametrize("word", ["Apply", "yes", "true", "", "applied"])
def test_any_word_but_apply_is_the_dry_run(tmp_path, word):
    s = make(tmp_path, forget_policy=word)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    before = snapshot(s.path)
    assert s.forget("x", "asked")["applied"] is False
    assert snapshot(s.path) == before


def test_apply_really_moves_and_says_so(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    r = s.forget("x", "asked")
    assert r["applied"] is True and r["dry_run"] is False
    assert not os.path.exists(s.file_of("x"))
    assert s.forget("x", "asked")["applied"] is False         # already: nothing moved
    assert s.unforget("x")["applied"] is True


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
    locked = Store(name="t", path=s.path, write_policy=policy, forget_policy=FORGET_APPLY)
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


def test_unforget_refuses_a_kept_copy_that_is_a_link_out_of_the_store(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x")["ok"]
    assert s.forget("x", "asked")["ok"]
    outside = tmp_path / "outside.md"
    outside.write_text("---\nname: x\n---\nsomebody else's secret\n", encoding="utf-8")
    kept = os.path.join(s.still, "forgotten", "x.md")
    os.unlink(kept)
    os.symlink(outside, kept)
    r = s.unforget("x")
    assert not r["ok"] and "link" in r["error"]
    assert not os.path.exists(s.file_of("x")) and os.path.islink(kept)
    assert [t["op"] for t in tomb_lines(s)] == ["forget"]


def test_unforget_refuses_when_the_forgotten_folder_is_a_link(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x")["ok"]
    assert s.forget("x", "asked")["ok"]
    fdir = os.path.join(s.still, "forgotten")
    elsewhere = tmp_path / "elsewhere"
    os.rename(fdir, elsewhere)
    os.symlink(elsewhere, fdir)
    assert not s.unforget("x")["ok"]
    assert not os.path.exists(s.file_of("x"))
    # and forget will not keep a new copy through it either
    assert s.remember_direct("y", "trigger y", "body y")["ok"]
    r = s.forget("y", "asked")
    assert not r["ok"] and "link" in r["error"] and os.path.exists(s.file_of("y"))


def test_forget_refuses_to_write_its_copy_over_a_link(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("y", "trigger y", "body y")["ok"]
    os.makedirs(os.path.join(s.still, "forgotten"))
    planted = os.path.join(s.still, "forgotten", "y.md")
    os.symlink(tmp_path / "nowhere.md", planted)                 # dangling
    before = s.index_text()
    r = s.forget("y", "asked")
    assert not r["ok"] and "link" in r["error"]
    assert os.path.islink(planted) and not (tmp_path / "nowhere.md").exists()
    assert os.path.exists(s.file_of("y")) and s.index_text() == before
    assert tomb_lines(s) == []
    dry = Store(name="t", path=s.path).forget("y", "asked")
    assert dry["applied"] is False and any("link" in w for w in dry["would_refuse"])


def test_a_live_entry_with_a_comment_on_its_line_really_leaves_the_index(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x", title="X")["ok"]
    line = "- [X](x.md) — trigger x <!-- maintained by hand -->"
    s._write_index("\n".join(l for l in s.index_text().splitlines() if "(x.md)" not in l)
                   + "\n" + line + "\n")
    r = s.forget("x", "asked")
    assert r["ok"] and r["index"] == "removed"
    assert "x" not in s.known_slugs() and line not in s.index_text()
    assert tomb_lines(s)[0]["index_lines"] == [line]
    assert s.unforget("x")["ok"]
    assert line in s.index_text().splitlines() and "x" in s.known_slugs()


def test_a_link_only_inside_a_comment_is_not_an_entry(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x", title="X")["ok"]
    note = "<!-- e.g. - [X](x.md) — what an entry looks like -->"
    s._write_index(s.index_text() + note + "\n")
    assert s.forget("x", "asked")["index"] == "removed"
    assert note in s.index_text().splitlines() and "x" not in s.known_slugs()


@pytest.mark.parametrize("line", [
    "- family — [A](a.md) / [X](x.md) <!-- kept by hand -->",   # grouped + comment
    "- [X](x.md) — trigger x <!-- a note that runs on",           # comment opens here
])
def test_a_commented_line_that_cannot_be_cut_safely_is_refused(tmp_path, line):
    s = make(tmp_path)
    for sl in ("a", "x"):
        assert s.remember_direct(sl, f"trigger {sl}", "body")["ok"]
    s._write_index("- [A](a.md) — trigger a\n" + line + "\n  and closes here -->\n")
    before = s.index_text()
    r = s.forget("x", "asked")
    assert not r["ok"] and "comment" in r["error"]
    assert s.index_text() == before and os.path.exists(s.file_of("x"))
    assert tomb_lines(s) == []


def test_prose_that_merely_names_the_file_is_not_an_entry(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body")["ok"]
    s._write_index(s.index_text() + "- note: see 作法(x.md) for the habit\n")
    assert s.forget("x", "asked")["index"] == "removed"
    assert "- note: see 作法(x.md) for the habit" in s.index_text().splitlines()


def test_unforget_puts_the_entry_back_even_when_prose_names_the_file(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x", title="X")["ok"]
    line = next(l for l in s.index_text().splitlines() if "(x.md)" in l)
    s._write_index(s.index_text() + "- note: see 作法(x.md) for the habit\n")
    assert s.forget("x", "asked")["ok"]
    assert s.unforget("x")["ok"]
    assert line in s.index_text().splitlines()
    assert "x" in s.known_slugs() and s.doctor()["not_in_index"] == []


# ── the ledger is a file a person can edit: nothing read from it is trusted ──
def _forge_ledger(s: Store, **fields) -> None:
    rec = dict(tomb_lines(s)[-1], **fields)
    with open(os.path.join(s.still, "tombstones.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def test_unforget_never_restores_to_a_name_outside_the_store(tmp_path):
    """Round 2 P1: a genuine tombstone with only its slug changed to `../escaped`."""
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x")["ok"]
    assert s.forget("x", "asked")["ok"]
    _forge_ledger(s, slug="../escaped")
    before = snapshot(tmp_path)
    r = s.unforget("../escaped")
    assert not r["ok"] and r["applied"] is False
    assert not (tmp_path / "t" / ".." / "escaped.md").exists()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("field,value", [
    ("slug", "../escaped"), ("slug", "/tmp/escaped"), ("slug", "_still/gate.key"),
    ("slug", "lnk"),
    ("kept_as", "_still/forgotten/../../outside.md"), ("kept_as", "/etc/passwd"),
    ("kept_as", "../outside.md"), ("kept_as", "_still/forgotten/other.md"),
    ("kept_as", "_still/forgotten/lnk.md"),
    ("from", "../outside.md"),
    ("index_lines", ["- [X](x.md) — a\n- [Y](../y.md) — b"]),
])
def test_every_ledger_field_that_reaches_a_path_is_checked(tmp_path, field, value):
    """Traversal, absolute paths and links in each field of a forged tombstone: the
    restore is refused (or, for fields no path is built from, nothing leaves the store
    and no forged entry enters the index)."""
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x")["ok"]
    assert s.remember_direct("other", "trigger o", "body o")["ok"]
    assert s.forget("other", "asked")["ok"] and s.forget("x", "asked")["ok"]
    (tmp_path / "outside.md").write_text("---\nname: x\n---\nnot ours\n", encoding="utf-8")
    os.symlink(tmp_path / "outside.md", os.path.join(s.path, "lnk.md"))
    os.symlink(tmp_path / "outside.md", os.path.join(s.still, "forgotten", "lnk.md"))
    _forge_ledger(s, **{field: value})
    name = value if field == "slug" else "x"
    outside = {p for p in os.listdir(tmp_path) if p != "t"}
    r = s.unforget(name)
    assert {p for p in os.listdir(tmp_path) if p != "t"} == outside
    assert (tmp_path / "outside.md").read_text(encoding="utf-8").endswith("not ours\n")
    if field in ("slug", "kept_as"):
        assert not r["ok"] and r["applied"] is False
        assert not os.path.exists(s.file_of("x"))
    else:
        assert r["ok"] and "body x" in s.read_exact("x")
        assert "../y.md" not in s.index_text() and "/etc/" not in s.index_text()


def test_the_commit_gate_refuses_every_target_before_writing(tmp_path):
    s = make(tmp_path)
    for t in ("../escaped.md", "/tmp/escaped.md", "_still/gate.key",
              "_still/forgotten/../../x.md", "MEMORY.md"):
        assert s._tx_refusal({t: None if t == "MEMORY.md" else b"x"})
    assert s._tx_refusal({"x.md": b"x", "MEMORY.md": b"", "_still/tombstones.jsonl": b"",
                          "_still/forgotten/x.md": None}) is None


def _cut_after_first(op):
    """An `_apply` that dies right after the first target of `op` is in place."""
    real = Store._apply

    def dying(self, txdir, intent):
        if intent.get("op") == op:
            e = intent["files"][0]
            os.makedirs(os.path.dirname(os.path.join(self.path, e["target"])), exist_ok=True)
            with open(os.path.join(txdir, e["payload"]), "rb") as f:
                self._replace_file(os.path.join(self.path, e["target"]), f.read())
            raise PowerLoss()
        return real(self, txdir, intent)
    return dying


def test_retrying_a_cut_unforget_finishes_it(tmp_path, monkeypatch):
    """Round 2 P2: the ledger already says `unforget`, the memory is not back yet."""
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x")["ok"]
    assert s.forget("x", "asked")["ok"]
    monkeypatch.setattr(Store, "_apply", _cut_after_first("unforget"))
    with pytest.raises(PowerLoss):
        s.unforget("x")
    monkeypatch.undo()
    assert [t["op"] for t in tomb_lines(s)] == ["forget", "unforget"]
    assert not os.path.exists(s.file_of("x"))
    frozen = Store(name="t", path=s.path, write_policy=FROZEN, forget_policy=FORGET_APPLY)
    assert not frozen.unforget("x")["ok"] and not os.path.exists(s.file_of("x"))
    r = Store(name="t", path=s.path, forget_policy=FORGET_APPLY).unforget("x")
    assert r["ok"] and r["applied"] and "body x" in s.read_exact("x")
    assert os.listdir(s._wal_dir) == []
    assert not os.path.exists(os.path.join(s.still, "forgotten", "x.md"))


def test_retrying_a_cut_forget_finishes_it(tmp_path, monkeypatch):
    s = make(tmp_path)
    assert s.remember_direct("x", "trigger x", "body x")["ok"]
    monkeypatch.setattr(Store, "_apply", _cut_after_first("forget"))
    with pytest.raises(PowerLoss):
        s.forget("x", "asked")
    monkeypatch.undo()
    r = Store(name="t", path=s.path, forget_policy=FORGET_APPLY).forget("x", "asked")
    assert r["ok"] and r["already"] and os.listdir(s._wal_dir) == []
    assert not os.path.exists(s.file_of("x")) and [t["op"] for t in tomb_lines(s)] == ["forget"]


# ── the index is checked by its result, read the way known_slugs reads it ────
def test_a_title_with_brackets_really_leaves_the_index(tmp_path):
    s = make(tmp_path)
    assert s.remember_direct("x", "secret phone 000", "call 000", title="Phone [old]")["ok"]
    assert "- [Phone [old]](x.md) — secret phone 000" in s.index_text().splitlines()
    r = s.forget("x", "asked")
    assert r["applied"] and "x" not in s.known_slugs()
    assert "secret phone 000" not in s.index_text()
    assert s.unforget("x")["applied"] and "x" in s.known_slugs()


_SHAPES = [
    "- [Phone [old]](x.md) — secret",
    "- [Phone (old)](x.md) — secret",
    "- [電話【旧】（古い）](x.md) — 秘密",
    "- [X](x.md) — trigger x <!-- kept by hand -->",
    "- family — [A](a.md) / [X](x.md) / [B](b.md)",
    "- family — [A [1]](a.md) / [X [old]](x.md)",
    "- family — [A](a.md) / [X [a [b]]](x.md)",
    "- family — [A](a.md) / [X](x.md) [X2](x.md)",
    "- [X](x.md) — one\n- [X again](x.md) — two",
    "- [X](x.md) — trigger\n- note: see 作法(x.md) for the habit",
    "- [X](x.md) then [A](a.md)",
    "- [X](x.md) — see also [B](b.md)",
    "- [X](x.md) — trigger <!-- a note that runs on\n  and closes here -->",
]


@pytest.mark.parametrize("shape", _SHAPES)
def test_applied_always_means_the_index_says_so_and_nothing_else_moved(tmp_path, shape):
    s = make(tmp_path)
    for sl in ("a", "b", "x"):
        assert s.remember_direct(sl, f"trigger {sl}", "body")["ok"]
    s._write_index(shape + "\n- [A](a.md) — a\n- [B](b.md) — b\n")
    before = s.index_text()
    others = sorted(n for n in s.known_slugs() if n != "x")
    r = s.forget("x", "asked")
    if not r["applied"]:
        assert s.index_text() == before and os.path.exists(s.file_of("x"))
        assert tomb_lines(s) == []
        dry = Store(name="t", path=s.path).forget("x", "asked")
        assert dry["would_refuse"] and s.index_text() == before
        return
    assert "x" not in s.known_slugs()
    assert sorted(s.known_slugs()) == others
    u = s.unforget("x")
    assert u["applied"] and "x" in s.known_slugs()
    assert sorted(n for n in s.known_slugs() if n != "x") == others


def test_the_names_gate_refuses_a_rewrite_that_drops_a_neighbour(tmp_path):
    s = make(tmp_path)
    before = "- family — [A](a.md) / [X](x.md)\n"
    assert s._index_names_refusal(before, "- family\n", "x", False)
    assert s._index_names_refusal(before, "- family — [A](a.md)\n", "x", False) is None
    assert s._index_names_refusal(before, before, "x", False)
    assert s._index_names_refusal("- [A](a.md)\n", "- [A](a.md)\n", "x", True)
    assert s._index_names_refusal("- [A](a.md)\n", "- [A](a.md)\n- [X](x.md)\n",
                                  "x", True) is None
