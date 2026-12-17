# Running Snug packs on Kapitsa (MacBooks)

[Kapitsa](https://github.com/nace-ai/kapitsa) is an inference engine for Apple silicon: C++ and Metal, Apache-2.0,
macOS 14 or later, with an OpenAI / Anthropic server. The official version refuses Snug's LittleBit-NL weights.
`kapitsa-littlebit.patch` teaches it to read them, today for **Qwen3.8-Flash-Next**, with the code for **Qwen4-35B-A3B** ready and waiting for a pack. This file says how to use
that, and how to do the same for any other model.

Every number here was measured on the M1 Max (32-core GPU, 64 GB) in December 2026 unless it says "estimate".
**Nothing here has been run on an M2, M3, M4 or M5.**

## What it can do on which Mac

| Mac | Flash-Next pack (3.1-bit, 52 GB) | Qwen3.8-27B pack (2.25-bit, 8.7 GB) |
|---|---|---|
| M1 Max, 64 GB | **works**: writes ~35 tok/s, reads 210-290 tok/s | not supported by the port; use Snug's `mlx` runtime |
| other Macs, 64 GB or more | should load; untested, tune first (below) | same |
| M4 MacBook, 16 GB | does not fit, at any rate Snug can pack | **not supported yet**: see "Porting another model" |

Snug's own runtime on the same M1 Max and the same Flash-Next pack: 22 tok/s, 27 with its drafter, reading at ~127.
Accuracy is the same within noise (KL to the original on 8 x 1024 tokens: Snug 0.0491, the port with 8-bit for the
rest 0.0472; the smaller recipe used now scored 0.064 against 0.062 for 8-bit on half of those tokens).

## Use it (Flash-Next)

```bash
kapitsa/build.sh --install                      # fetches Kapitsa's source from GitHub, patches and builds it
uv run snug ngram-q6 --run runs/<id>            # once per pack: the 6-bit n-gram table the port reads
uv run python runs/kapitsa-src/tools/littlebit_pack.py --snug runs/<id>/model --out <pack folder>
NI_HC_WIDE=1 ~/.local/bin/kapitsa-littlebit serve --private --local --slots 1 --context 32768 \
    --mem-budget 54.8 --model <pack folder>     # http://127.0.0.1:8000, OpenAI API at /v1
```

- **Always pass `--private --local`.** Without them Kapitsa listens on the whole network with no password.
- `littlebit_pack.py` needs the original checkpoint. It hard-links Snug's layer files (no second 47 GB copy) and
  writes the rest (5 GB) in MLX's affine format. It refuses packs with an SSD tier.
- `--mem-budget 54.8` is for a 64 GB Mac; the default leaves too little room for a long chat. The limit is what
  macOS recommends for the GPU (55.7 GB there); stay 0.9 GB under it and run no other big model.
- Text only: the vision tower is left out.
- The existing pack on this Mac is `~/.cache/kapitsa/models/qwen3.8-flash-next-snug`, made from
  `~/Documents/littlebits/littlebit-mac/runs/fnext-A`. Argus starts it by itself.
- Only the binary and the pack folder are needed on another Mac, no Python and no compiler. Copy with `rsync`.

### Restricted / Unrestricted

A Snug run with an `ablation.npz` (refusal directions) gets a switch, off by default. The weights stay as they are: while
it is on, the directions are taken out of what the listed layers write.

```bash
uv run python runs/kapitsa-src/tools/littlebit_pack.py --ablation-only --snug runs/<id>/model --out <pack folder>
curl localhost:8000/littlebit/unrestricted                                   # {"available":true,"on":false}
curl localhost:8000/littlebit/unrestricted -d '{"on":true}'                  # waits for a running reply, then switches
```

- A new pack gets the file (`ablation.json`) by itself. The chat page shows an "Unrestricted" box, and Argus its toggle.
- Checked on Flash-Next: off is word for word the Kapitsa without the switch; 102 of 104 held-out test prompts refused
  with it off, 4 of 104 with it on (Snug's own runtime: 99% and 5%); the same text with and without drafts in both modes;
  ~34 tok/s in both, within the noise of three short prompts. Tool use and maths with it on were measured in Snug's runtime only (94% -> 94%, 82% -> 80%).
- Saved prompts are kept apart per mode, in memory and on the SSD. The mode survives an idle unload, not a restart.
- Code: `hc_ablate` (`zqwen4v.metal`), `Qwen4Exp::set_unrestricted` and `enc_ablate*`, `Engine::set_unrestricted`.

## What the port reads, and what it doesn't

| part of a Snug pack | Kapitsa |
|---|---|
| MoE experts, trellis, k = 2-5, each expert its own rate, all in RAM | yes, hidden 2560 x width 640 and 2048 x 512 only (`shapes_ok` in `src/model/moe_lbnl.cpp`) |
| dense MLP (`<p>mlp.gate/up/down`) | **no** |
| trellis-coded mixers (`<name>.codes`: attention, DeltaNet) | **no**: rewritten as affine from the original checkpoint |
| low-rank base (`rank > 0`: `sU sV u1 mid v2`) | no |
| experts on the SSD (`ssd_tier.safetensors`, slot -1) | no |
| Hadamard sizes | 2560 and 640 (H20 x 2^p), 2048 and 512 (2^p) |

## Porting another model

**First, ask the checker.** It takes any checkpoint or Snug run, for this Mac or another one:

```bash
uv run snug kapitsa --model ~/Documents/<Model> --machine m4 --ram-gb 16    # before compressing
uv run snug kapitsa --run runs/<id>                                         # a finished pack: its real shapes
```

It says whether Kapitsa knows the architecture, which rates fit the Mac's memory, the speed limit of the GPU, and what has
to be built, in order. Stop there if nothing fits, or if the speed limit is no better than what Snug already does.
**No model is automatic.** Each new shape needs kernels written and measured; the checker tells you how much.

`uv run snug agent build --model M --run runs/<id> --target kapitsa` gives the whole job below to Snug's agent.

Work in `runs/kapitsa-src`. Each step has a check; don't start the next one until it passes.

1. **A known-good start.** `kapitsa/build.sh`. Run the model on Kapitsa in affine weights first (a 4-bit MLX conversion of
   it, if there is one). If Kapitsa has no class for the architecture, that class is the first job: copy the closest of
   `src/model/qwen35.cpp`, `qwen4_exp.cpp`, `nemotron_h.cpp`. Never debug a new architecture and trellis weights together.
2. **The CPU reference.** Extend `decode_ref` and `hadamard` in `src/model/moe_lbnl.cpp` to the new sizes, and the shape in
   `tools/lbnl_check.cpp`. Check them against Snug: `snug.unpack.PackedModel(run).coded_linears(l)[name].dense()`.
3. **Decode, one token.** In `src/kernels/lbnlmoe.metal`: `lbnl_in` (Hadamard of the input), `lbnl_gu` / `lbnl_dn` (the
   trellis matvec, already a template over the row length), `lbnl_mid` (scales, activation, the way back) and `lbnl_fin`.
   The sizes sit in the templates, in the constants `kLbSD` and `kLbSI` (1 / sqrt of each size) and in the dispatches of
   `moe_lbnl.cpp`. An odd Hadamard factor (H20, H68, ...) needs its own Paley stage; powers of two need none.
   Check: `lbnl_check`, errors about 4e-8.
4. **Verify (2 or more tokens at once) and prefill** (`lbnl_mm32` / `lbnl_mm64`: decode to half floats, then multiply).
   Check: the same tool; prefill about 4e-6.
5. **The loader.** Read Snug's tensors in the model class; `lbnl_lin` and `is_littlebit_expert` in `qwen4_exp.cpp` show how,
   and `lbnl_repack` the reordering of the codes at load. Count the new buffers in the memory plan, or a long chat runs
   the Mac out of memory.
6. **The converter**, next to `tools/littlebit_pack.py`: link Snug's layer files, write the rest as MLX affine.
7. **The whole model.** Logits against the original checkpoint: `fn_eval` for Flash-Next's family, `ni_eval` for the Qwen3.5
   family (build it with `cmake --build runs/kapitsa-src/build --target ni_eval`). Compare the KL with `snug eval` of the
   same pack: they must agree within noise. Then the server at `--spec 0`, `1`, `2`: identical text at temperature 0.
8. **Speed, last.** See the two sections below. Compare with `snug bench` on the same pack and the same Mac.
9. **Save it**: `kapitsa/build.sh --save`, an entry in `ported.json` (the checker reads it), and what you learned in this file.

### Example: Qwen3.8-27B on the 16 GB M4

It fits (9.7 GB at 2.25 bits with an 8K chat, by `snug kapitsa`) and Kapitsa has its class, `Qwen35`. Missing:
- It is dense: every token reads all 17.1 billion MLP weights, and the M4's limit is about **9 tok/s** without a
  drafter (estimate). Snug measured 4-5 on a real M4. At best Kapitsa halves the wait; it can't make this model fast.
- 17408 = 68 x 256 needs an H68 stage. 17408 inputs a row is 27 times the expert's 640: split the down projection over
  simdgroups by columns and sum.
- `enc_mlp`, `enc_mlp_prefill` and the verify path of `Qwen35` take affine linears only.
- Its attention and DeltaNet are trellis-coded too. Decode those as well, or store them affine and check the fit again.

### Example: Qwen4-35B-A3B, a small-active MoE (code done, no pack yet)

Flash-Next's layout, smaller: hidden 2048, 256 experts of width 512, 40 layers. Both sizes are powers of two, so the port
only needed the 20-block Paley stage swapped for a 16-block Sylvester one (`*_16` kernels), the 256-expert top-k, and the
model type added to Snug and the converter. Done in December 2026 and checked on the M1 Max without the original weights:

- `lbnl_check` on a synthetic layer (`tools/lbnl_synth.py`, random codes in Snug's format): 4e-8 decode, 2e-5 prefill.
- A 4-layer model with all 256 experts: the same logits as the CPU reference within 8-bit rounding (1.2%); decode and
  2-row verify bit-identical on 400 of 400 rows. Snug's own `verify` passes on a tiny compressed copy.
- The real 4-bit pack with its experts swapped for random 2-bit ones (true size and speed, no sense): 60 tok/s without
  drafting, against 57 for the 4-bit pack. It loads under `--mem-budget 12.2` with room for a 6,500-token chat.

For a real pack: 75 GB of the original is enough (files 11-33). Files 1-10 hold only the n-gram table; link the 4-bit one of
an MLX pack into the checkpoint folder as `ngram_table.safetensors` instead, and drop those files from the index.
On a 16 GB Mac the experts get about 2.0 bits (recipe `6,embed=4,mtp_experts=3` for the rest: ~11.2 GB in all, estimate).
Two bits costs quality: score it with `snug eval` before calling it good, and compare with the ready-made small packs.

## Tuning on a chip that isn't an M1

Kapitsa picks code by GPU family: 7 = M1, 8 = M2, 9 = M3 and M4, 10 = M5. Choices made for the M1 only (`legacy_gpu()`):
- `qmvpm_n2_r4`, the kernel that checks two tokens at once, in the M1 compiler's own order of sums;
- one drafted token per step for LittleBit-NL packs (`default_spec_depth`). Elsewhere the default is 2.

So on an M2-M5, measure before trusting any of it:
1. `build/lbnl_check <pack> --layer 20 --time`: exactness against a CPU reference, and the time per layer. Errors should
   be about 4e-8 for decode and 4e-6 for prefill. Anything larger is a bug, not noise.
2. `serve` with `--spec 0`, `1`, `2`, `3`, the same prompts, temperature 0. The text must be **identical** at every
   depth. If it isn't, the verify kernels round differently from the decode kernels on that chip.
3. `NI_HC_WIDE=0` against `1` (Flash-Next only). `NI_PROFILE=1` prints the time of every kernel.

## Lessons that cost time

Measured on Flash-Next and the M1 Max; another model or chip can differ.

- **Registers decide.** A kernel that holds more live values spills and gets 2-4 times slower with no warning. Ask
  `ni_kstats --limits` (a tool in the source, build it like `ni_eval`): "max threads" dropping is the early sign. Try the plain version first.
- Decoding an expert once for the two tokens that share it saves a third of the decoding on paper. Six versions were
  all slower on the M1 Max.
- Drafting deeper than one token, or only when the drafter is confident, gained nothing on the M1 Max: each extra checked
  token costs about half a step. A newer GPU may differ.
- A separate drafter for Flash-Next exists (incoai/Qwen3.8-Flash-Next-DFlash2, 1.2 GB). Not tried; under ~10% expected, and
  Kapitsa refuses it for this model without more code.
- Rewriting the codes into the kernels' bit order at load (`lbnl_repack`, under 2 s in all) is what made decoding fast.
- For the parts outside the experts: 6-bit is free for the hyper-connections, the shared expert and the embedding; it
  costs accuracy for attention and DeltaNet. The drafter's experts are fine at 3-bit.
- Score on the CPU from saved logits. With a 52 GB model loaded, GPU scoring ran out of memory and returned zeros, which
  looked like a perfect score.

## Files here

- `kapitsa-littlebit.patch`: all changes to Kapitsa, made for commit 528f2a0d (v0.2.45 + 9). A newer Kapitsa needs it
  reapplied by hand where it conflicts.
- `build.sh`: fetch, patch, build; `--install` puts the binary where Argus finds it; `--save` writes edits made in
  `runs/kapitsa-src` back into the patch. **Edits that aren't saved live only in `runs/`.**
- `LICENSE`: Kapitsa's (Apache-2.0, Copyright 2026 Nace AI). It covers the parts of Kapitsa the patch contains; the patch
  changes the files it lists and adds `lbnlmoe.metal`, `moe_lbnl.*`, `lbnl_check.cpp`, `lbnl_synth.py`, `littlebit_pack.py`.
- `ported.json`: the models the patch runs, read by `snug kapitsa`.
