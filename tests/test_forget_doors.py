"""The three doors to `Store.forget`: CLI (with `unforget`), HTTP, and the MCP tool —
which a read-only bridge must hide AND refuse, like `kura_remember`."""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distill_kura import cli                    # noqa: E402
from distill_kura.registry import Registry     # noqa: E402
from distill_kura.server import _make_handler  # noqa: E402
from distill_kura.store import Store           # noqa: E402
from distill_kura.thinker import Models        # noqa: E402

from test_mcp_bridge import INIT, FakeKura, call, speak, start  # noqa: E402


def test_cli_forget_then_unforget(tmp_path, capsys):
    s = Store(name="m", path=str(tmp_path / "m"), label="m")
    s.init_files()
    s.remember("cooling", "how the ssd stays cool", "the fans went in first")
    cfg = tmp_path / "kura.toml"
    cfg.write_text(f'default = "m"\n[stores.m]\npath = "{s.path}"\n'
                   f'forget_policy = "apply"\n', encoding="utf-8")
    assert cli.main(["-c", str(cfg), "forget", "cooling", "--reason", "asked"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kept_as"] == "_still/forgotten/cooling.md" and out["applied"] is True
    assert not os.path.exists(s.file_of("cooling"))
    assert cli.main(["-c", str(cfg), "forget", "nobody", "--reason", "asked"]) == 1
    capsys.readouterr()
    assert cli.main(["-c", str(cfg), "unforget", "cooling"]) == 0
    assert os.path.exists(s.file_of("cooling"))
    assert s.live_tombstones() == []


def test_a_store_without_forget_policy_only_dry_runs_from_the_cli(tmp_path, capsys):
    s = Store(name="m", path=str(tmp_path / "m"), label="m")
    s.init_files()
    s.remember("cooling", "how the ssd stays cool", "the fans went in first")
    cfg = tmp_path / "kura.toml"
    cfg.write_text(f'default = "m"\n[stores.m]\npath = "{s.path}"\n', encoding="utf-8")
    assert Registry.load(str(cfg)).store("m").forget_policy == "dry-run"
    assert cli.main(["-c", str(cfg), "forget", "cooling", "--reason", "asked"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["applied"] is False and out["would_move"] == "cooling.md"
    assert os.path.exists(s.file_of("cooling"))
    assert not os.path.exists(os.path.join(s.still, "tombstones.jsonl"))


def test_forget_policy_must_be_a_string_in_kura_toml(tmp_path):
    cfg = tmp_path / "kura.toml"
    cfg.write_text(f'[stores.m]\npath = "{tmp_path / "m"}"\nforget_policy = true\n',
                   encoding="utf-8")
    with pytest.raises(ValueError, match="forget_policy"):
        Registry.load(str(cfg))
    cfg.write_text(f'[stores.m]\npath = "{tmp_path / "m"}"\nforget_policy = "apply"\n',
                   encoding="utf-8")
    assert Registry.load(str(cfg)).store("m").forget_policy == "apply"


def test_http_forget_is_the_direct_door(tmp_path):
    s = Store(name="s", path=str(tmp_path / "s"), label="s", forget_policy="apply")
    s.init_files()
    s.remember("cooling", "how the ssd stays cool", "the fans went in first")
    reg = Registry(stores={"s": s}, modes={}, models=Models.from_config({}), default="s")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(reg))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/forget"

    def post(body):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            r = urllib.request.urlopen(req)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        code, d = post({"slug": "cooling", "reason": "asked", "via": "mcp"})
        assert code == 200 and d["ok"] and d["applied"] is True
        assert s.live_tombstones()[0]["by"] == "http:mcp"
        code, d = post({"slug": "cooling-x", "reason": "asked"})
        assert code == 403 and not d["ok"]
    finally:
        srv.shutdown()


def test_readonly_bridge_hides_and_refuses_kura_forget():
    srv, url = start()
    try:
        out = speak(url, [INIT, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                          call("kura_forget", {"slug": "x", "reason": "asked"}, 3)])
        assert "kura_forget" not in [t["name"] for t in out[1]["result"]["tools"]]
        assert out[2]["result"]["isError"] is True
        assert not [c for c in FakeKura.calls if "forget" in c]
    finally:
        srv.shutdown()


def test_writable_bridge_offers_kura_forget_with_its_warning():
    srv, url = start()
    try:
        out = speak(url, [INIT, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                          call("kura_forget", {"slug": "x", "reason": "asked"}, 3)],
                    env={"KURA_READONLY": "0"})
        (tool,) = [t for t in out[1]["result"]["tools"] if t["name"] == "kura_forget"]
        assert "ONLY when the human has explicitly" in tool["description"]
        assert "Never call it on your own judgement" in tool["description"]
        assert "only a trial run that changes nothing" in tool["description"]
        assert out[2]["result"]["isError"] is False
        assert any(c.startswith("POST /forget") for c in FakeKura.calls)
    finally:
        srv.shutdown()
