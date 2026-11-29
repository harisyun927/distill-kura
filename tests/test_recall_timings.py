"""recall() reports per-stage seconds and the road taken; nothing else about the reply moves."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_fastpath import StubThinker, a_store          # noqa: E402
from distill_kura.recall import recall                  # noqa: E402

_STAGES = {"fastpath", "meaning", "words", "walk", "fit", "total"}


def _strip(d):
    return {k: v for k, v in d.items() if k not in ("timings", "path", "elapsed_s", "fastpath_ms")}


def test_fastpath_reply_carries_timings(tmp_path):
    d = recall(a_store(tmp_path), None, "ssd-tier-mission?", hops=0)
    assert d["path"] == "fastpath"
    tm = d["timings"]
    assert {"fastpath", "walk", "fit", "total"} <= set(tm) <= _STAGES
    assert "meaning" not in tm and "words" not in tm
    assert all(isinstance(v, float) and v >= 0 and round(v, 3) == v for v in tm.values())


def test_meaning_and_words_roads(tmp_path):
    s = a_store(tmp_path)
    d = recall(s, StubThinker('["cooling"]'), "rack cooling fans airflow", hops=0,
               fastpath_cfg={"enabled": False})
    assert d["path"] == "meaning" and "meaning" in d["timings"] and "words" not in d["timings"]
    d = recall(s, None, "rack cooling fans airflow", hops=0, fastpath_cfg={"enabled": False})
    assert d["path"] == "words" and "words" in d["timings"] and "meaning" not in d["timings"]


def test_other_fields_unchanged_by_measuring(tmp_path):
    s = a_store(tmp_path)
    a = recall(s, None, "ssd-tier-mission?", hops=0)
    b = recall(s, None, "ssd-tier-mission?", hops=0)
    assert _strip(a) == _strip(b)
    assert {"how", "picked", "walked", "included", "context", "chars", "elapsed_s"} <= set(a)
