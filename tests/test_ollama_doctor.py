"""Tests with mocked Ollama HTTP responses — no real Ollama needed."""
import io
import json
import os
import sys
import urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ollama_doctor.audit import (build_model_info, diagnose, parse_native_ctx,
                                 parse_num_ctx)
from ollama_doctor.cli import derived_name, fix_recipe, main
from ollama_doctor.client import OllamaClient, OllamaUnavailable

TAGS = {"models": [
    {"name": "qwen3:8b", "model": "qwen3:8b", "size": 5200000000,
     "digest": "aaa",
     "details": {"family": "qwen3", "families": ["qwen3"],
                 "parameter_size": "8.2B", "quantization_level": "Q4_K_M"}},
    {"name": "llava:7b", "model": "llava:7b", "size": 4700000000,
     "digest": "bbb",
     "details": {"family": "llama", "families": ["llama", "clip"],
                 "parameter_size": "7B", "quantization_level": "Q4_0"}},
    {"name": "qwen3:8b-copy", "model": "qwen3:8b-copy", "size": 5200000000,
     "digest": "aaa",
     "details": {"family": "qwen3", "families": ["qwen3"],
                 "parameter_size": "8.2B", "quantization_level": "Q4_K_M"}},
]}
SHOW = {
    "qwen3:8b": {
        "parameters": "stop \"<|im_end|>\"",
        "template": "{{ if .Tools }}tools here{{ end }}<|im_start|>user",
        "details": TAGS["models"][0]["details"],
        "model_info": {"general.architecture": "qwen3",
                       "qwen3.context_length": 40960},
        "capabilities": ["completion", "tools", "thinking"],
    },
    "llava:7b": {  # old Ollama: no capabilities field
        "parameters": "num_ctx 8192\nstop \"USER:\"",
        "template": "{{ .System }} USER: {{ .Prompt }}",
        "details": TAGS["models"][1]["details"],
        "model_info": {"llama.context_length": 4096},
    },
    "qwen3:8b-copy": {
        "parameters": "num_ctx 32768",
        "template": "{{ if .Tools }}x{{ end }}",
        "details": TAGS["models"][2]["details"],
        "model_info": {"qwen3.context_length": 40960},
        "capabilities": ["completion", "tools"],
    },
}
PS = {"models": [{"name": "qwen3:8b", "size": 6000000000,
                  "size_vram": 3000000000, "expires_at": "2026-12-14T21:00:00Z"}]}


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self
    def __exit__(self, *a):
        self.close()


def fake_opener(req, timeout=None):
    url = req.full_url
    if url.endswith("/api/version"):
        return FakeResp(b'{"version": "0.13.0"}')
    if url.endswith("/api/tags"):
        return FakeResp(json.dumps(TAGS).encode())
    if url.endswith("/api/ps"):
        return FakeResp(json.dumps(PS).encode())
    if url.endswith("/api/show"):
        model = json.loads(req.data.decode())["model"]
        return FakeResp(json.dumps(SHOW[model]).encode())
    if url.endswith("/api/create"):
        return FakeResp(b'{"status": "success"}')
    raise AssertionError(url)


def client():
    return OllamaClient("http://localhost:11434", opener=fake_opener)


def test_parse_helpers():
    assert parse_num_ctx("num_ctx 8192\nstop \"x\"") == 8192
    assert parse_num_ctx("stop \"x\"") is None
    assert parse_native_ctx({"qwen3.context_length": 40960}) == 40960
    assert parse_native_ctx({}) is None
    assert parse_native_ctx(None) is None


def test_capabilities_api_and_inferred():
    m1 = build_model_info(TAGS["models"][0], SHOW["qwen3:8b"])
    assert m1.capabilities == ["completion", "tools", "thinking"]
    assert not m1.capabilities_inferred and m1.supports_tools
    assert m1.native_ctx == 40960 and m1.num_ctx is None
    assert m1.effective_ctx == 4096
    m2 = build_model_info(TAGS["models"][1], SHOW["llava:7b"])
    assert m2.capabilities_inferred and "vision" in m2.capabilities
    assert not m2.supports_tools and m2.num_ctx == 8192


def test_diagnose_findings():
    models = [build_model_info(t, SHOW[t["name"]]) for t in TAGS["models"]]
    findings = diagnose(models, PS["models"])
    titles = " | ".join(f.title for f in findings)
    assert "capped at 4096" in titles          # qwen3:8b native 40960, unset
    assert "do not support tool" in titles     # llava
    assert "duplicate" in titles               # same digest aaa
    assert "on disk" in titles
    assert "50% on GPU" in titles              # ps size_vram half of size
    capped = [f for f in findings if "capped" in f.title][0]
    assert "qwen3:8b" in capped.detail and "qwen3:8b-copy" not in capped.detail


def test_check_end_to_end(capsys=None):
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["check"], client=client())
    out = buf.getvalue()
    assert rc == 0
    assert "Ollama 0.13.0" in out and "qwen3:8b" in out
    assert "4096/40960" in out and "(inferred)" in out
    assert "[WARN]" in out


def test_fix_recipe_and_apply():
    assert derived_name("qwen3:8b", 32768) == "qwen3-8b-ctx32k"
    name, recipe = fix_recipe("qwen3:8b", 32768, "http://localhost:11434")
    assert "PARAMETER num_ctx 32768" in recipe
    assert "ollama create qwen3-8b-ctx32k" in recipe
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["fix", "qwen3:8b", "--ctx", "32768", "--apply"], client=client())
    assert rc == 0 and "created qwen3-8b-ctx32k" in buf.getvalue()


def test_unavailable_graceful():
    def dead(req, timeout=None):
        raise urllib.error.URLError("connection refused")
    c = OllamaClient("http://localhost:11434", opener=dead)
    try:
        c.version()
        assert False
    except OllamaUnavailable:
        pass
    import contextlib
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = main(["check"], client=c)
    assert rc == 2 and "ollama serve" in err.getvalue()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all tests passed")
