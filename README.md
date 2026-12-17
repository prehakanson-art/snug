# Snug

Near-lossless, **sub-4-bit LLM compression and inference** on **macOS, Linux and Windows**. Snug shrinks a
large model with QTIP-class trellis codes and a Fisher-sensitivity bit allocation, then runs it — with its
own MLX + Metal runtime on Apple Silicon (so a 27B model fits and runs on a 16 GB MacBook), and with a
portable PyTorch runtime everywhere else (NVIDIA / AMD / Intel GPUs or plain CPU).

It also contains an **agent** (`snug agent`) that adds support for new models and builds faster runtimes for
your hardware — it writes plugins, tests them with Snug's own verify harness and fixes what fails — and a
**tok/s estimator** (`snug estimate`) for any model × bit-width × machine × runtime.

It is driven from Claude: open this folder in Claude Code and say *"give me the compressions for
model X."* Claude follows [`CLAUDE.md`](CLAUDE.md): it prints a comparison of quant sizes with
estimated tokens/s **for your laptop** and a recommended size, compresses at the size you pick, then
builds everything needed to run it and measures the real speed and quality.

## Install

Needs Python 3.11–3.13. With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
cd snug
uv sync                    # macOS / Linux / Windows; MLX is installed only on Apple Silicon
uv sync --extra agent      # + the Claude SDK for `snug agent`
uv run snug host           # what Snug sees on this machine (GPU, RAM, best backend)
```

Or plain pip / a venv: `pip install -e .` (add `.[agent]` for the agent), then `python -m snug …`.

**GPUs off the Mac:** the default PyTorch wheel is CUDA-enabled on Linux but CPU-only on Windows. For an
NVIDIA GPU on Windows install the CUDA build first, e.g.
`uv pip install torch --index-url https://download.pytorch.org/whl/cu128`; for AMD on Linux use the ROCm
build (`…/whl/rocm6.4`). Check with `snug host` — it should list your GPU and `torch device: cuda`.

### What runs where

| | Apple Silicon | Linux / Windows + GPU | any CPU |
|---|---|---|---|
| `recommend`, `estimate`, `inspect`, `plan`, `support` | yes | yes | yes |
| `compress` | Metal Viterbi (fast) | torch Viterbi on CUDA | torch Viterbi (slow; fine for small models) |
| runtime `mlx` (fastest, all Snug archs incl. Flash-Next) | yes | – | – |
| runtime `torch` (packed in memory, decode per forward) | yes | yes | yes |
| runtime `torch-dense` (decoded to bf16 at load) | yes | yes | yes |
| fused GPU/CPU kernel runtime | (= mlx) | build with `snug agent build --target fused` | same |
| `serve` (OpenAI-compatible) | yes | use `snug export-hf` + any server | same |
| `eval` (KLD vs original) | yes | `snug verify` checks vs reference | same |

The portable `torch` runtime takes its architecture code from `transformers`, so it runs anything
transformers implements (Qwen2/3/3.5/Next, Llama, Mistral, DeepSeek …). It keeps the pack's memory size but
is slow — it decodes every weight on every token. That is exactly what a fused kernel fixes, and what
`snug agent build --target fused` is for.

## Quick start

```bash
# 1. See the options for a model (fast — reads the config only)
uv run snug recommend --model ~/Documents/Qwen3.8-27B --machine m4 --ram-gb 16

# 2. Compress at a chosen average bit-width (long; resumable with --resume)
uv run snug compress --model ~/Documents/Qwen3.8-27B --variant A --bits 2.25 \
  --embed-bits 4 --head-bits 6 --calib-source mix --run-id q27-16g

# 3. Build the runtime extras + measure the truth
uv run snug add-mtp --run runs/q27-16g        # speculative-decoding drafter (faster)
uv run snug eval    --run runs/q27-16g --eval-set mix    # real KLD / perplexity
uv run snug bench   --run runs/q27-16g                   # real tokens/s + memory

# 4. Run it
uv run snug chat  --run runs/q27-16g
uv run snug serve --run runs/q27-16g --port 8000   # OpenAI-compatible server
```

`snug recommend --help` and `snug <command> --help` list every option.

## What `recommend` tells you

For each average bit-width it estimates **disk size, RAM use, whether it fits the target Mac,
tokens/s on that Mac, and an approximate quality tier** (nearest GGUF k-quant + rough KLD vs the
original), then recommends the largest size that fits RAM with headroom. The speed estimate is scaled
from kernel measurements on an M1 Max to the target machine's GPU and bandwidth; pass `--machine`
(`m4`, `m4-pro`, `m4-max`, `m1-max`, …) or let it auto-detect the Mac it runs on. Decode is
compute-bound on Apple Silicon, so smaller bits barely change speed — the lever is fitting RAM at the
best quality. The estimates are replaced by `eval`/`bench` numbers once a build exists.

## Running the result on another Mac (e.g. a 16 GB M4)

The target Mac needs only `runs/<id>/model/` and this code — not the original checkpoint.

```bash
rsync -a snug/ you@macbook.local:Documents/snug/          # code
rsync -a runs/<id>/model you@macbook.local:Documents/snug/runs/<id>/model   # the build
# then on the MacBook:
cd ~/Documents/snug && uv sync && uv run snug chat --run runs/<id>
```

The runtime switches to 16 GB settings automatically on Macs under 32 GB (smaller KV cache, chunked
prompts). Keep conversations under ~8k tokens on a 16 GB Mac.

**Faster on Macs: Kapitsa.** `uv run snug kapitsa --model <dir> --machine m4 --ram-gb 16` shows what any model needs to run
on this C++ / Metal engine. Qwen3.8-Flash-Next runs there today (64 GB Macs), and the code for Qwen4-35B-A3B is ready; see [`kapitsa/README.md`](kapitsa/README.md).

## Any model, any machine: support, verify, agent

```bash
uv run snug support --model ~/models/SomeModel     # what works for it here, and what is missing
uv run snug runtimes                               # built-in + plugin runtimes, and which work here
uv run snug verify --run runs/<id> --runtime torch # prove a runtime correct on a pack (+ measure speed)
uv run snug export-hf --run runs/<id> --out out/   # plain HF checkpoint (dequantised) for other tools
```

`snug verify` checks, in order: the portable trellis decoder is bit-exact with the reference; the affine
dequantiser matches MLX (where MLX exists); the runtime's logits match an fp32 reference forward (KLD + top-1);
cached generation equals recomputation; text comes out; decode/prompt tok/s vs the estimate.

**The agent** turns "make model X work here" into plugins that pass `verify`:

```bash
ant auth login        # or set ANTHROPIC_API_KEY  (Claude is the default model)
uv run snug agent build --model ~/models/DeepSeek-X               # make it run (+ compress support if missing)
uv run snug agent build --model ~/models/Qwen3.8-27B --run runs/q27 --target fused   # fast kernel for this GPU
uv run snug agent fix --run runs/<id> --runtime my-runtime        # repair a runtime that fails verify
```

**Which model drives the agent** — Claude is the default; any model with tool calling works:

| `--provider` | what | key |
|---|---|---|
| `anthropic` (default) | Claude (`claude-opus-5-5`) | `ant auth login` or `ANTHROPIC_API_KEY` |
| `chatgpt` | OpenAI | `OPENAI_API_KEY` |
| `kimi` | Moonshot Kimi | `MOONSHOT_API_KEY` |
| `deepseek`, `openrouter`, `groq`, `together`, `mistral`, `gemini` | hosted, OpenAI-compatible | `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, … |
| `local` | finds Ollama / LM Studio / llama.cpp / vLLM / `snug serve` on this machine | none |
| `ollama`, `lmstudio`, `llamacpp`, `vllm` | that local server at its default port | none |
| `openai` | any other OpenAI-compatible server: `--base-url http://host:port/v1` (`--api-key-env VAR`) | optional |

```bash
uv run snug agent build --model … --provider chatgpt --agent-model <model>
uv run snug agent build --model … --provider kimi --agent-model <model>
uv run snug agent build --model … --provider local          # uses whatever model the local server has loaded
```

Leave out `--agent-model` and a local server's loaded model is used; a hosted provider prints its model list.
Pick a strong coding model with tool calling — small local models often struggle with multi-step kernel work.

It works on a tiny random copy of the model first (`snug tiny`, compresses in seconds), writes only into
`snug/plugins/`, `tests/agent/`, `runs/` and `~/.snug/` (core edits need `--allow-core`, and are backed up),
and asks before running commands outside a small allow-list (`--approval auto` refuses them instead;
`--approval trust` runs everything — only in a sandbox/VM). It does run the code it writes (that is the job),
so treat it like any code-writing assistant. Each run leaves `runs/agent/<time>/report.md` + a transcript.

Plugins are plain Python files: `snug/plugins/archs/*.py` (`ARCHS = {"model_type": ArchSubclass}`) and
`snug/plugins/runtimes/*.py` (`RUNTIME = {...}` + `load()`); also picked up from `~/.snug/` and
`$SNUG_PLUGIN_PATH`. Contracts: `snug/runtimes.py`, `snug/agent/knowledge.md`.

## Estimating tokens/s

```bash
uv run snug estimate --model ~/Documents/Qwen3.8-27B --bits 2.25 --compare m4:16,rtx4090,rtx3060,cpu-ddr5:64
uv run snug estimate --run runs/<id>          # this machine, the run's real bit-width
```

For each machine × runtime it reports a decode tok/s range, the gain with MTP speculative decoding, prompt
tok/s, memory needed, whether it fits, and **what limits it** (trellis compute, memory bandwidth, decode
traffic, PCIe offload). Machines: Apple M1–M4 (all tiers), NVIDIA RTX 30/40/50, T4/L4/A10/A100/L40S/H100/DGX
Spark, AMD RX 7000/9000, MI300X, Ryzen AI Max, Intel Arc, and CPU profiles (`snug/hardware.py`); unknown GPUs
get a generic profile. Every `snug bench` / `snug verify` on a ≥2B model records measured vs estimated speed
in `~/.snug/calibration.json`, and later estimates on that machine + runtime are corrected from it (`[cal]`).

## Layout

```
snug/            the Python package (CLI, compression pipeline, MLX runtime, Metal kernels)
  cli.py         the `snug` command
  recommend.py   the comparison table + recommendation
  machine.py     Apple-Silicon speed profiles (M1/M2/M3/M4 …)
  pipeline.py    layer-by-layer compression
  plan.py        bit allocation + size/RAM/speed model
  runtime/       MLX model, generate, chat, OpenAI-compatible server
  host.py        OS / CPU / GPU / backend detection (macOS, Linux, Windows)
  hardware.py    speed profiles for Apple, NVIDIA, AMD, Intel and CPUs
  estimate.py    the tok/s estimator; calibration.py learns from measured runs
  unpack.py      read a pack anywhere (no MLX): original-name weights, HF export
  trellis_torch.py  portable, bit-exact, fully parallel trellis decoder
  torchrt.py     the portable torch runtime (packed / dense)
  runtimes.py    runtime registry + plugin contract
  verify.py      the correctness/speed harness (`verify`, `arch-check`)
  support.py     `support` and `tiny`
  kapitsa.py     `snug kapitsa`: what a model needs to run on the Kapitsa engine
  agent/         `snug agent`: knowledge.md (its brief), tools, providers, loop
  plugins/       archs/ and runtimes/ plugins (agent-written or yours)
kapitsa/         the Kapitsa port: guide, patch, build script, list of ported models
data/            calibration / evaluation text (WikiText-2, C4, chat/code/zh/math), downloaded on first use
runs/<id>/       one compression run (config, progress, per-layer output, packed model, eval, bench)
scripts/memwatch.sh   live memory view for watching a job
CLAUDE.md        how Claude drives the whole workflow
```

## How it works (short version)

Randomized Hadamard rotation → per-tensor **trellis code** (L=16, Viterbi + Hessian-aware LDLQ) at a
mix of 2–5 bits/weight chosen by a global **Fisher-sensitivity allocation** (and, for MoE, expert
usage) → attention / router / embeddings / lm_head kept at higher affine bits → optional block-wise
fine-tune. Everything compresses one transformer block at a time with calibration activations cached
to disk, so models far larger than RAM can be compressed. Supported: Qwen3 (dense + MoE), Qwen3.5 /
Qwen3.8 hybrids (Gated DeltaNet + sparse attention, e.g. the 27B and Flash-Next), Llama, Mistral,
Qwen2.
