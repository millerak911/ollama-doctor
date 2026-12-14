"""Minimal Ollama HTTP client (stdlib only).

Endpoints used (verified against ollama/docs/api.md, 2026-12-14):
  GET  /api/version  -> {"version": "x.y.z"}
  GET  /api/tags     -> {"models": [{name, size, digest, details{...}}]}
  POST /api/show     -> {modelfile, parameters, template, details,
                         model_info{...}, capabilities[...]}
  GET  /api/ps       -> {"models": [{name, size, size_vram, expires_at}]}
  POST /api/create   -> create derived model {model, from, parameters}
Older Ollama versions may omit `capabilities` in /api/show; callers must
handle missing fields defensively (we do).
"""
import json
import urllib.error
import urllib.request


class OllamaUnavailable(Exception):
    """Raised when the Ollama server cannot be reached at all."""


class OllamaError(Exception):
    """Raised when the server answered with an HTTP error."""


class OllamaClient:
    def __init__(self, host="http://localhost:11434", timeout=10, opener=None):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def _request(self, method, path, payload=None):
        url = self.host + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise OllamaError(f"{method} {path} -> HTTP {e.code} {detail}".strip())
        except (urllib.error.URLError, OSError) as e:
            raise OllamaUnavailable(f"cannot reach Ollama at {self.host}: {e}")
        try:
            return json.loads(body) if body.strip() else {}
        except json.JSONDecodeError:
            raise OllamaError(f"{method} {path} returned non-JSON response")

    def version(self):
        return self._request("GET", "/api/version").get("version")

    def tags(self):
        return self._request("GET", "/api/tags").get("models") or []

    def show(self, model):
        return self._request("POST", "/api/show", {"model": model})

    def ps(self):
        return self._request("GET", "/api/ps").get("models") or []

    def create(self, model, from_model, parameters):
        return self._request("POST", "/api/create", {
            "model": model,
            "from": from_model,
            "parameters": parameters,
            "stream": False,
        })
