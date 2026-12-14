"""Audit logic: turn raw Ollama API payloads into findings.

Everything here is pure functions over dicts so it can be unit-tested
with mocked responses. Fields are read defensively: older Ollama
versions omit `capabilities`, some models omit `model_info` keys, etc.
"""
import re
from dataclasses import dataclass, field

DEFAULT_NUM_CTX = 4096  # Ollama's historical default when unset


@dataclass
class ModelInfo:
    name: str
    size: int = 0
    digest: str = ""
    parameter_size: str = ""
    quantization: str = ""
    family: str = ""
    families: list = field(default_factory=list)
    native_ctx: int = None        # from model_info "<arch>.context_length"
    num_ctx: int = None           # from Modelfile parameters, if set
    capabilities: list = field(default_factory=list)
    capabilities_inferred: bool = False
    template_has_tools: bool = False
    show_error: str = ""

    @property
    def effective_ctx(self):
        return self.num_ctx if self.num_ctx else DEFAULT_NUM_CTX

    @property
    def supports_tools(self):
        return "tools" in self.capabilities


def parse_num_ctx(parameters_text):
    """Extract num_ctx from the /api/show `parameters` string."""
    if not parameters_text:
        return None
    m = re.search(r"(?m)^\s*num_ctx\s+(\d+)\s*$", parameters_text)
    return int(m.group(1)) if m else None


def parse_native_ctx(model_info):
    """model_info keys look like 'llama.context_length', 'qwen2.context_length'."""
    if not isinstance(model_info, dict):
        return None
    for key, val in model_info.items():
        if key.endswith(".context_length") and isinstance(val, (int, float)):
            return int(val)
    return None


def template_supports_tools(template):
    if not template:
        return False
    t = template.lower()
    return ".tools" in t or "tool_call" in t or "<tool_call>" in t


def infer_capabilities(show):
    """Fallback for old Ollama without `capabilities` in /api/show.

    Heuristics only; results are labelled 'inferred' in the report.
    """
    caps = ["completion"]
    template = (show.get("template") or "").lower()
    details = show.get("details") or {}
    families = [str(f).lower() for f in (details.get("families") or [])]
    if template_supports_tools(template):
        caps.append("tools")
    if any(f in families for f in ("clip", "mllama", "vision")) or ".images" in template:
        caps.append("vision")
    if "<think>" in template or ".think" in template:
        caps.append("thinking")
    return caps


def build_model_info(tag, show):
    details = (show or {}).get("details") or tag.get("details") or {}
    info = ModelInfo(
        name=tag.get("name") or tag.get("model") or "?",
        size=int(tag.get("size") or 0),
        digest=tag.get("digest") or "",
        parameter_size=details.get("parameter_size") or "",
        quantization=details.get("quantization_level") or "",
        family=details.get("family") or "",
        families=details.get("families") or [],
    )
    if show is None:
        info.show_error = "show failed"
        return info
    info.native_ctx = parse_native_ctx(show.get("model_info"))
    info.num_ctx = parse_num_ctx(show.get("parameters"))
    info.template_has_tools = template_supports_tools(show.get("template"))
    caps = show.get("capabilities")
    if isinstance(caps, list) and caps:
        info.capabilities = [str(c) for c in caps]
    else:
        info.capabilities = infer_capabilities(show)
        info.capabilities_inferred = True
    return info


def human_size(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0


@dataclass
class Finding:
    level: str      # "warn" | "info"
    title: str
    detail: str
    fix: str = ""


def diagnose(models, running):
    """models: list[ModelInfo]; running: /api/ps models list."""
    findings = []

    # 1. Context silently capped at the 4096 default.
    capped = [m for m in models
              if m.native_ctx and m.native_ctx > DEFAULT_NUM_CTX
              and m.effective_ctx <= DEFAULT_NUM_CTX]
    if capped:
        names = ", ".join(m.name for m in capped)
        findings.append(Finding(
            "warn",
            f"{len(capped)} model(s) capped at {DEFAULT_NUM_CTX} context",
            f"{names} support(s) more (native up to "
            f"{max(m.native_ctx for m in capped)}), but no num_ctx is set, "
            f"so Ollama uses the {DEFAULT_NUM_CTX} default and silently "
            "truncates long prompts.",
            "ollama-doctor fix <model> --ctx 32768   # prints a derived-model recipe",
        ))

    # 1b. num_ctx set above the model's native context.
    over = [m for m in models if m.native_ctx and m.num_ctx and m.num_ctx > m.native_ctx]
    if over:
        findings.append(Finding(
            "warn",
            "num_ctx above native context",
            ", ".join(f"{m.name} ({m.num_ctx} > {m.native_ctx})" for m in over)
            + " — Ollama will cap or error; lower num_ctx to the native limit.",
        ))

    # 2. Tools capability: who will throw "does not support tools".
    no_tools = [m for m in models if not m.supports_tools and not m.show_error]
    if no_tools:
        findings.append(Finding(
            "info",
            f"{len(no_tools)} model(s) do not support tool calling",
            ", ".join(m.name for m in no_tools)
            + " — passing `tools` to these returns "
              "'does not support tools'. Use a tools-capable model for agents.",
        ))

    # 3. Capability says tools but template has no tool handling (or reverse).
    mismatch = [m for m in models
                if m.supports_tools and not m.template_has_tools
                and not m.capabilities_inferred]
    if mismatch:
        findings.append(Finding(
            "warn",
            "tools capability without tool template",
            ", ".join(m.name for m in mismatch)
            + " claim tools support but the chat template never renders "
              ".Tools — tool calls may be ignored. Check for a stale "
              "custom Modelfile template.",
        ))

    # 4. Duplicate digests under different names (wasted names, shared blobs).
    by_digest = {}
    for m in models:
        if m.digest:
            by_digest.setdefault(m.digest, []).append(m.name)
    dups = {d: ns for d, ns in by_digest.items() if len(ns) > 1}
    if dups:
        findings.append(Finding(
            "info",
            "duplicate models (same digest)",
            "; ".join(" = ".join(ns) for ns in dups.values())
            + " — blobs are shared, so disk is not double-counted, but "
              "consider `ollama rm` on names you no longer use.",
        ))

    # 5. Disk footprint.
    if models:
        total = sum(m.size for m in models)
        biggest = max(models, key=lambda m: m.size)
        findings.append(Finding(
            "info",
            f"{len(models)} model(s), {human_size(total)} on disk",
            f"Largest: {biggest.name} ({human_size(biggest.size)}). "
            "Reclaim space with `ollama rm <model>`.",
        ))

    # 6. Loaded models partially on CPU (size_vram < size).
    for r in running or []:
        size, vram = r.get("size") or 0, r.get("size_vram") or 0
        if size and vram and vram < size * 0.98:
            pct = round(100 * vram / size)
            findings.append(Finding(
                "warn",
                f"{r.get('name', '?')} only {pct}% on GPU",
                f"{human_size(vram)} of {human_size(size)} in VRAM; the rest "
                "runs on CPU and will be slow. Lower num_ctx, pick a "
                "smaller quant, or free VRAM from other loaded models.",
            ))
    return findings
