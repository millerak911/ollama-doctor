# ollama-doctor

**Your Ollama models are probably not configured the way you think.**

- That 40k-context model? Ollama silently caps it at **4096 tokens** unless `num_ctx` is set — long prompts get truncated with no warning.
- That agent framework error `does not support tools`? Some of your models can't do tool calling, and `ollama list` doesn't tell you which.
- That slow model? Half of it might be running on CPU.

`ollama-doctor` audits your local Ollama install in one command and prints concrete fixes. Zero dependencies, Python 3.9+ stdlib only.

## Install

```bash
pipx install git+https://github.com/millerak911/ollama-doctor
# or
pip install git+https://github.com/millerak911/ollama-doctor
```

## Usage

```bash
ollama-doctor check                     # audit localhost:11434
ollama-doctor --host http://192.168.1.10:11434 check
ollama-doctor check --json              # machine-readable
ollama-doctor fix qwen3:8b --ctx 32768  # print a derived-model recipe
ollama-doctor fix qwen3:8b --ctx 32768 --apply   # actually create it
```

Example output:

```
Ollama 0.13.0 at http://localhost:11434
MODEL          SIZE   PARAMS  QUANT   CTX used/native  CAPABILITIES
-------------  -----  ------  ------  ---------------  ----------------------------
qwen3:8b       4.8GB  8.2B    Q4_K_M  4096/40960       completion,tools,thinking
llava:7b       4.4GB  7B      Q4_0    8192/4096*       completion,vision (inferred)
qwen3:8b-copy  4.8GB  8.2B    Q4_K_M  32768/40960*     completion,tools
(* = num_ctx set in Modelfile; no * means Ollama default 4096)

Loaded now:
  qwen3:8b  VRAM 2.8GB / total 5.6GB  expires 2026-12-14T21:00:00Z

Findings:
  [WARN] 1 model(s) capped at 4096 context
         qwen3:8b support(s) more (native up to 40960), but no num_ctx is set, so Ollama uses the 4096 default and silently truncates long prompts.
         fix: ollama-doctor fix <model> --ctx 32768
  [info] 1 model(s) do not support tool calling
         llava:7b — passing `tools` to these returns 'does not support tools'.
  [WARN] qwen3:8b only 50% on GPU
         2.8GB of 5.6GB in VRAM; the rest runs on CPU and will be slow.
```

## What it checks

| Check | Why it matters |
|---|---|
| Context capped at 4096 default | #1 cause of "the model forgot my prompt" |
| `num_ctx` above native context | Ollama caps or errors |
| Models without tool calling | Avoids the `does not support tools` dead end in agents |
| Tools capability but template never renders `.Tools` | Stale custom Modelfile silently breaking tool calls |
| Duplicate models (same digest) | Cleanup candidates |
| Total disk footprint + largest model | `ollama rm` guidance |
| Loaded model partially on CPU (`size_vram` < `size`) | Explains mysterious slowness |

Capabilities come from `/api/show` when your Ollama version exposes them; on older versions they are inferred from template/family and labelled `(inferred)`.

`fix` never changes anything by default — it prints a Modelfile recipe and the equivalent API call. Add `--apply` to create the derived model (e.g. `qwen3-8b-ctx32k`) via the API. Your original model is untouched.

## Roadmap

- [ ] Suggest a safe `num_ctx` from free VRAM
- [ ] Detect stale models (not used in N days) — needs usage tracking
- [ ] `OLLAMA_HOST` / `OLLAMA_MODELS` env sanity checks
- [ ] Windows/macOS service-not-running diagnosis

## License

MIT
