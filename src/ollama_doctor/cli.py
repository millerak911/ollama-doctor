"""ollama-doctor CLI: audit a local Ollama install and print fixes."""
import argparse
import json
import re
import sys

from .audit import build_model_info, diagnose, human_size
from .client import OllamaClient, OllamaError, OllamaUnavailable

INSTALL_HINT = (
    "Is Ollama running? Start it with `ollama serve`, or install from "
    "https://ollama.com/download\n"
    "If it runs elsewhere, pass --host http://<host>:11434"
)


def derived_name(model, ctx):
    base = model.split(":")[0]
    tag = model.split(":", 1)[1] if ":" in model else "latest"
    suffix = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", f"{base}-{tag}-ctx{suffix}")
    return safe


def fix_recipe(model, ctx, host):
    """Return (derived_name, printable recipe text)."""
    name = derived_name(model, ctx)
    text = f"""# Create a derived model with a {ctx}-token context window.
# Option A — Modelfile:
cat > Modelfile.{name} <<'EOF'
FROM {model}
PARAMETER num_ctx {ctx}
EOF
ollama create {name} -f Modelfile.{name}

# Option B — API:
curl {host}/api/create -d '{{"model": "{name}", "from": "{model}", "parameters": {{"num_ctx": {ctx}}}, "stream": false}}'

# Then use it:
ollama run {name}
# Note: bigger context = bigger KV cache = more VRAM. If it spills to
# CPU (check with `ollama ps`), step down to --ctx {max(4096, ctx // 2)}."""
    return name, text


def render_table(models):
    rows = []
    for m in models:
        caps = ",".join(m.capabilities) or "-"
        if m.capabilities_inferred:
            caps += " (inferred)"
        ctx = f"{m.effective_ctx}"
        if m.native_ctx:
            ctx += f"/{m.native_ctx}"
        if m.num_ctx:
            ctx += "*"
        rows.append([m.name, human_size(m.size), m.parameter_size or "-",
                     m.quantization or "-", ctx, caps])
    header = ["MODEL", "SIZE", "PARAMS", "QUANT", "CTX used/native", "CAPABILITIES"]
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    def fmt(r):
        return "  ".join(r[i].ljust(widths[i]) for i in range(len(r))).rstrip()
    lines = [fmt(header), fmt(["-" * w for w in widths])]
    lines += [fmt(r) for r in rows]
    lines.append("(* = num_ctx set in Modelfile; no * means Ollama default 4096)")
    return "\n".join(lines)


def cmd_check(args, client):
    try:
        version = client.version()
        tags = client.tags()
    except OllamaUnavailable as e:
        print(f"error: {e}\n{INSTALL_HINT}", file=sys.stderr)
        return 2
    models = []
    for tag in tags:
        name = tag.get("name") or tag.get("model")
        try:
            show = client.show(name)
        except (OllamaError, OllamaUnavailable):
            show = None
        models.append(build_model_info(tag, show))
    try:
        running = client.ps()
    except (OllamaError, OllamaUnavailable):
        running = []
    findings = diagnose(models, running)

    if args.json:
        print(json.dumps({
            "host": client.host,
            "version": version,
            "models": [vars(m) for m in models],
            "running": running,
            "findings": [vars(f) for f in findings],
        }, indent=2))
        return 0

    print(f"Ollama {version or '(version unknown)'} at {client.host}")
    if not models:
        print("No models installed. Try: ollama pull llama3.2")
        return 0
    print(render_table(models))
    if running:
        print("\nLoaded now:")
        for r in running:
            print(f"  {r.get('name', '?')}  VRAM {human_size(r.get('size_vram') or 0)}"
                  f" / total {human_size(r.get('size') or 0)}"
                  f"  expires {r.get('expires_at', '?')}")
    print("\nFindings:")
    if not findings:
        print("  none — looking healthy.")
    for f in findings:
        mark = "WARN" if f.level == "warn" else "info"
        print(f"  [{mark}] {f.title}\n         {f.detail}")
        if f.fix:
            print(f"         fix: {f.fix}")
    return 0


def cmd_fix(args, client):
    name, recipe = fix_recipe(args.model, args.ctx, client.host)
    print(recipe)
    if not args.apply:
        print("\n(dry run — re-run with --apply to create it via the API)")
        return 0
    try:
        client.create(name, args.model, {"num_ctx": args.ctx})
    except OllamaUnavailable as e:
        print(f"error: {e}\n{INSTALL_HINT}", file=sys.stderr)
        return 2
    except OllamaError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"\ncreated {name} (num_ctx={args.ctx}). Try: ollama run {name}")
    return 0


def main(argv=None, client=None):
    p = argparse.ArgumentParser(
        prog="ollama-doctor",
        description="Audit your local Ollama models: context caps, "
                    "tool-calling support, disk and VRAM — with fixes.")
    p.add_argument("--host", default="http://localhost:11434",
                   help="Ollama host (default http://localhost:11434)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("check", help="audit installed models")
    pc.add_argument("--json", action="store_true", help="machine-readable output")
    pf = sub.add_parser("fix", help="print (or apply) a larger-context derived model")
    pf.add_argument("model")
    pf.add_argument("--ctx", type=int, default=32768)
    pf.add_argument("--apply", action="store_true",
                    help="actually create the derived model via the API")
    args = p.parse_args(argv)
    client = client or OllamaClient(args.host)
    if args.cmd == "check":
        return cmd_check(args, client)
    return cmd_fix(args, client)


if __name__ == "__main__":
    sys.exit(main())
