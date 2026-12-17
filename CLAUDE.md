# Snug — working notes for Claude

**Snug** compresses large language models to sub-4-bit (near-lossless, QTIP-class trellis codes with
a Fisher-sensitivity bit allocation) and runs them — on Apple Silicon with its own MLX runtime, and on
Linux / Windows / any CPU with a portable torch runtime. One Python package (`snug/`), one CLI (`snug`;
also `python -m snug`). Run everything with `uv run snug …` from this folder.

This file tells you how to drive the whole job when the user points you at this folder. Follow it.

## The user's setup (assume this unless told otherwise)

- **Compresses on:** this Mac — an Apple M1 Max, 64 GB, plenty of RAM and GPU. Big jobs run here.
- **Runs the result on:** a **MacBook M4, 16 GB**. That is the laptop the recommendation is *for*.
  The compressed model must fit comfortably in 16 GB — keep it **under ~11 GB of RAM** so macOS and
  other apps have room. The 27B at 2.25 bits (~8.7 GB) is the proven build for this laptop.
- So: always estimate speed and size **for the M4**, with `--machine m4 --ram-gb 16`, even though you
  are running the commands on the M1 Max.
- The user likes to **watch long jobs live**. Start compression / model loads in a **Terminal tab**
  and run `scripts/memwatch.sh` next to it, rather than blocking the chat.

## The workflow

When the user says something like *"give me the compressions for model X"*, *"compress model X"*, or
*"what quant should I use for X"*, do these steps in order. Stop and show results after step 1; don't
start a multi-hour compression without the user picking a size.

### 1. Recommend — the comparison table (fast, no GPU)

```
uv run snug recommend --model <path-to-model> --machine m4 --ram-gb 16
```

`<path-to-model>` is a Hugging Face checkpoint folder (safetensors + config.json + tokenizer); it may
live anywhere (e.g. `~/Documents/Qwen3.8-27B`). This reads only the config, so it is instant.

It prints a table of average bit-widths with, for each: **disk GB, RAM GB, whether it fits the M4,
estimated tokens/s on the M4, and an approximate quality tier** (mapped to the nearest GGUF k-quant
and a rough KLD-vs-original). It ends with a **recommended size** and why.

Show the user that table. The recommendation is the largest size that fits ~11 GB of RAM with
headroom and clears the speed floor — on this GPU **decode is compute-bound, so smaller bits are not
meaningfully faster**; the real lever is fitting RAM and getting the best quality that fits. Add
`--json` if you want to parse the numbers (event type `recommendation`).

If the model is a big MoE that will not fit in RAM at any rate, the table also shows variants **B/C**
that keep hot experts in RAM and stream the coldest from SSD.

Useful flags: `--bits 2.25,3,3.5` (custom sweep), `--target-ram-gb N` (explicit budget),
`--min-tok-s N` (speed floor for the recommendation).

### 2. Confirm the size

State the recommended bits and the trade-off in one line, and let the user confirm or pick another
row from the table. If they just say "go" / "do it", use the recommended size.

### 3. Compress (long — run in a Terminal tab, watch with memwatch)

Compression is layer-by-layer and resumable. For the M4-friendly 27B-class build:

```
uv run snug compress --model <path> --variant A --bits <B> \
  --embed-bits 4 --head-bits 6 --calib-source mix --run-id <short-id> --json
```

- `--bits <B>` is the average coded bit-width the user chose (e.g. `2.25`). `--variant A` = everything
  in RAM. For a large MoE that needs the SSD tier, use `--variant B` (or C) instead of `--bits`.
- `--embed-bits 4 --head-bits 6` keep the embedding table / lm_head small — the right call for 16 GB.
- `--calib-source mix` uses chat/code/Chinese/math text as well as WikiText-2+C4 (better coverage;
  important for MoE, fine for dense). Default is `wikitext2+c4`.
- It writes to `runs/<run-id>/`. If it stops or is paused, resume with the **same command plus
  `--resume`**. Pause a running job cleanly with `uv run snug pause --run runs/<run-id>`.

Start it so the user can watch, e.g. two Terminal tabs:

```
LOG=runs/<run-id>/memwatch.log scripts/memwatch.sh
```

```
uv run snug compress --model <path> --variant A --bits <B> --embed-bits 4 --head-bits 6 \
  --calib-source mix --run-id <short-id> 2>runs/<run-id>.log
```

(The 27B takes a while on the M1 Max — expect hours, not minutes. Don't block the chat waiting; check
`runs/<run-id>/state.json` / the log for progress, or `uv run snug runs`.)

### 4. Build everything needed to run it

After the pack finishes (`run_done`):

1. **Speculative drafter (faster decode)** — pack the model's MTP head so the runtime can draft
   tokens: `uv run snug add-mtp --run runs/<run-id>`. Chat/serve use it with `--spec 1` or `2`.
2. **(Flash-Next only)** 6-bit n-gram table: `uv run snug ngram-q6 --run runs/<run-id>`.
3. **Measure real quality** (this replaces the estimate from step 1):
   `uv run snug eval --run runs/<run-id> --eval-set mix --json`
   → mean/p99 KLD, top-1 agreement, perplexity vs the original. Verdict rule of thumb: KLD < 0.035 ≈
   indistinguishable, < 0.06 near-lossless, < 0.12 small loss.
4. **Measure real speed on this machine**: `uv run snug bench --run runs/<run-id> --json`
   → decode tok/s, prompt tok/s, peak memory. (For the true M4 numbers, this must run on the M4; on
   the M1 Max it reports the M1 Max speed. `--low-memory` forces the 16 GB-Mac settings.)

Report the real eval + bench numbers back against the step-1 estimate.

### 5. Run it

```
uv run snug chat --run runs/<run-id>          # interactive; Ctrl-D to quit; --spec 1 uses the drafter
uv run snug serve --run runs/<run-id> --port 8000   # OpenAI-compatible server for agent apps
```

On a Mac under 32 GB, the runtime switches to 16 GB settings automatically (smaller KV cache, 512-token
prompt chunks). To run on the actual M4, copy `runs/<run-id>/model/` + this code to the M4 and
`uv sync` there (see README).

## Other machines, new models, the agent

- **Not on a Mac / not the M4?** `uv run snug host` shows what this machine has. `recommend` and `estimate`
  take any profile: `--machine rtx4090`, `rtx3060`, `rx7900xtx`, `cpu-ddr5 --ram-gb 64`, … Off Apple the
  speed column assumes a fused kernel (`--runtime fused`, not built yet); `snug estimate` also shows the
  runtimes that exist today (`torch`, `torch-dense`). Compare machines with
  `uv run snug estimate --model M --bits B --compare m4:16,rtx4090,cpu-ddr5:64`.
- **Is a model supported?** `uv run snug support --model M`. If it says compression or a runtime is missing,
  or the user wants a fast runtime for their GPU, that is the agent's job (below).
- **Verify any runtime on a pack:** `uv run snug verify --run runs/<id> --runtime torch|torch-dense|mlx|<plugin>`.
  Report the check table. `snug runtimes` lists what can run here.
- **The agent:** `uv run snug agent build --model M [--run runs/<id>] [--target runtime|arch|fused|kapitsa]`, or
  `snug agent fix --run runs/<id> --runtime R`. It uses Claude by default (needs `ant auth login` or
  `ANTHROPIC_API_KEY`; it is billed to that account), or `--provider chatgpt|kimi|deepseek|openrouter|gemini|…`
  (each reads its own key variable), or a local model: `--provider local` (auto-finds Ollama / LM Studio /
  llama.cpp / vLLM), or `--provider openai --base-url …` for any other OpenAI-compatible server. **Ask the user before starting an agent run** (it costs API money and runs
  code it writes); start it in a Terminal tab so they can watch and answer its command prompts. When it
  finishes, read `runs/agent/<time>/report.md`, re-run `snug verify` yourself, and report.
- Agent-written code lands in `snug/plugins/archs/` and `snug/plugins/runtimes/`; review it like any PR.

## Kapitsa: the fast engine for MacBooks

When the user wants a model faster on a Mac, or asks about Kapitsa, run the checker on **their** model first:
`uv run snug kapitsa --model M --machine m4 --ram-gb 16` (or `--run runs/<id>`). It works for any model and says whether it
fits, the speed limit, and what has to be built. Then read `kapitsa/README.md`, which holds the method and the results.

- Today only **Qwen3.8-Flash-Next** runs (64 GB Mac, ~35 tok/s against Snug's 22). It can't fit the 16 GB M4.
- **Qwen4-35B-A3B** is the one for the M4: the code is done and checked on stand-ins, but no pack exists yet (needs 75 GB
  of the original and about 2.0 bits, see the README). The 27B would fit but stays under ~9 tok/s (estimate).
- Any other shape needs kernels written first. Say so before offering to build anything.
- To build: follow "Porting another model" in that README yourself, or `snug agent build --model M --run runs/<id>
  --target kapitsa` (ask first, it costs API money). Save with `kapitsa/build.sh --save`.

## Guardrails

- **Don't start a compression without the user choosing a size** (step 2). It is long and uses the GPU.
- **Keep the M4 build under ~11 GB RAM.** If the user asks for a size that doesn't fit, say so and show
  what fits.
- t/s and quality in `recommend` are **estimates** (t/s scaled from M1 Max kernel measurements to the
  M4; quality extrapolated from QTIP/k-quant results). The real numbers come from `eval`/`bench`. Say so.
- Jobs are resumable and emit JSON Lines with `--json`. Human logs go to stderr; events also append to
  `runs/<id>/events.jsonl`.

## CLI quick reference

| command | what it does |
|---|---|
| `snug recommend --model M --machine m4 --ram-gb 16` | comparison table + recommended size (start here) |
| `snug inspect --model M` | architecture / params / size |
| `snug plan --model M --variant A --bits B --machine m4` | one size's size/RAM/speed estimate |
| `snug compress --model M --variant A --bits B --run-id ID` | compress (resumable; `--resume`, `--json`) |
| `snug pause --run runs/ID` | stop a running compress cleanly |
| `snug add-mtp --run runs/ID` | pack the speculative-decoding drafter |
| `snug eval --run runs/ID --eval-set mix` | measured KLD / top-1 / perplexity vs original |
| `snug bench --run runs/ID` | measured decode/prompt tok/s + peak memory |
| `snug chat --run runs/ID` | interactive chat |
| `snug serve --run runs/ID --port 8000` | OpenAI-compatible HTTP server |
| `snug runs` | list runs + status |
| `snug host` | this machine: OS, GPU, RAM, best backend, speed profile |
| `snug estimate --model M --bits B --compare m4:16,rtx4090` | tok/s guesser per machine × runtime |
| `snug support --model M` | what works for a model here, what to build |
| `snug runtimes` | runtimes (built-in + plugins) usable here |
| `snug verify --run runs/ID --runtime R` | correctness + speed harness for a runtime |
| `snug export-hf --run runs/ID --out DIR` | dequantised plain HF checkpoint |
| `snug tiny --model M --out DIR` | small random copy for fast tests |
| `snug arch-check --model DIR` | arch plugin forward vs transformers |
| `snug kapitsa --model M --machine m4 --ram-gb 16` | what any model (or `--run`) needs to run on Kapitsa |
| `snug agent build --model M [--target runtime/arch/fused/kapitsa]` | LLM agent: build + verify support |

Compression supports model types `qwen3`, `qwen3_moe`, `qwen3_5` / `qwen3_5_text` (e.g. Qwen3.8-27B),
`qwen4_exp` (Flash-Next), `llama`, `mistral`, `qwen2`, plus any arch plugin. The torch runtime runs whatever
`transformers` implements (except Flash-Next's n-gram table, which only the MLX runtime handles). Models on hand: `~/Documents/Qwen3.8-27B` (primary target),
`~/Documents/Qwen3.8-Flash-Next`, and under the old project `~/Documents/littlebits/littlebit-mac/models/`
(`Qwen3-30B-A3B`, `Qwen3-0.6B` for quick tests).
