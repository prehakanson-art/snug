"""snug CLI entry point (see PROTOCOL.md)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path


def _quiet():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore")


def cmd_inspect(a, em):
    from .arch import get_arch
    from .ckpt import Checkpoint
    from .plan import inspect_model

    ck = Checkpoint(a.model)
    arch = get_arch(ck.config)
    info = inspect_model(arch, ck)
    em.emit("inspect", **info)


def cmd_plan(a, em):
    from .arch import get_arch
    from .ckpt import Checkpoint
    from .machine import profile
    from .plan import get_variant, plan_model

    ck = Checkpoint(a.model)
    arch = get_arch(ck.config)
    hw = profile(getattr(a, "machine", None))
    v = get_variant(a.variant, a.other_bits, a.base_bits, bits=a.bits, embed_bits=a.embed_bits, head_bits=a.head_bits)
    em.emit("plan", machine=hw.as_dict(), **plan_model(arch, ck, v, a.target_ram_gb, hw=hw))


def cmd_compress(a, em):
    from .pipeline import CompressConfig, compress

    cfg = CompressConfig(
        model=a.model, variant=a.variant.upper(), calib_tokens=a.calib_tokens, seq_len=a.seq_len,
        calib_source=a.calib_source, other_bits=a.other_bits, base_bits=a.base_bits, L=a.trellis_L,
        ft_steps=a.ft_steps, ft_batch=a.ft_batch, target_ram_gb=a.target_ram_gb, max_layers=a.max_layers,
        train_latent=not a.freeze_latent, seed=a.seed, lr_scale=a.ft_lr, lr_latent=a.ft_lr_latent,
        alloc=a.alloc, fisher_tokens=a.fisher_tokens, ft_weight=a.ft_weight, hess_shrink=a.hess_shrink,
        layer_mult=a.layer_mult, code_mixer=not a.no_code_mixer, bits=a.bits, embed_bits=a.embed_bits,
        head_bits=a.head_bits,
    )
    # on --resume the saved config is used; an explicit --max-layers still applies (e.g. one layer per process)
    return compress(cfg, em, run_id=a.run_id, resume=a.resume,
                    max_layers=a.max_layers if (a.resume and a.max_layers >= 0) else None)


def cmd_pause(a, em):
    from . import runs

    rd = runs.run_dir(a.run)
    if not (rd / "run.json").exists():
        raise SystemExit(f"no run at {rd}")
    runs.request_pause(rd)
    em.emit("log", level="info", message=f"pause requested for {rd.name}")


def cmd_runs(a, em):
    from . import runs

    em.emit("runs", runs=runs.list_runs())


def _runtime_opts(a):
    """--all-ram / --ram-only: Flash-Next (variant B) expert placement options for the MLX runtime."""
    from .runtime.model import LBNLModel

    if getattr(a, "all_ram", False):
        LBNLModel.ALL_RAM = True
    if getattr(a, "ram_only", False):
        LBNLModel.RAM_ONLY = True
    if getattr(a, "hc_bits", None):
        LBNLModel.HC_BITS = a.hc_bits


def cmd_eval(a, em):
    from .evaluate import evaluate

    _runtime_opts(a)
    evaluate(a.run, em, reference=a.reference, n_tokens=a.tokens, seq_len=a.seq_len, eval_set=a.eval_set)


def cmd_baseline(a, em):
    from .evaluate import evaluate_affine

    evaluate_affine(a.model, em, mlp_bits=a.mlp_bits, other_bits=a.other_bits, group_size=a.group_size,
                    mlp_group_size=a.mlp_group_size, n_tokens=a.tokens, seq_len=a.seq_len, eval_set=a.eval_set,
                    mixer_bits=a.mixer_bits, embed_bits=a.embed_bits, head_bits=a.head_bits)


def _use_mlx(a) -> bool:
    """--runtime auto: the MLX runtime when this Mac has it and it handles the arch; otherwise the registry."""
    from . import runtimes
    from .host import has_mlx
    from .unpack import model_dir

    rt = getattr(a, "runtime", "auto") or "auto"
    if rt == "mlx":
        return True
    if rt != "auto" or not has_mlx():
        return False
    return runtimes.model_type_of(model_dir(a.run)) in runtimes.MLX_ARCHS


def cmd_bench(a, em):
    if not _use_mlx(a):
        from .rtcli import bench as gbench

        gbench(a.run, em, runtime=a.runtime, device=a.device, prompt_tokens=min(a.prompt_tokens, 256),
               gen_tokens=min(a.gen_tokens, 64))
        return
    from .runtime.generate import bench

    _runtime_opts(a)
    res = bench(a.run, em, prompt_tokens=a.prompt_tokens, gen_tokens=a.gen_tokens, low_memory=a.low_memory,
                spec=a.spec)
    _record_mlx_bench(a, res)


def _record_mlx_bench(a, res):
    """Feed the MLX bench into the estimator's per-machine calibration."""
    try:
        from . import calibration, hardware
        from .ckpt import Checkpoint
        from .estimate import estimate
        from .unpack import PackedModel

        if not res or not res.get("decode_tok_s") or a.spec:
            return
        pm = PackedModel(a.run)
        hw = hardware.detect()
        est = estimate(pm.arch, Checkpoint(pm.dir), float(pm.meta.get("avg_bits_experts") or 3.0), hw, "mlx",
                       ctx=res.get("context", 4096))
        calibration.record(hw.key, "mlx", pm.dir.parent.name, pm.arch.n_experts > 0, est.tok_s[1],
                           res["decode_tok_s"], params=pm.arch.param_counts()["total"], source="bench")
    except Exception:
        pass


def cmd_serve(a, em):
    from .host import has_mlx

    if not has_mlx():
        raise SystemExit("`snug serve` uses the MLX runtime (Apple Silicon). Elsewhere: `snug export-hf --run R` and "
                         "serve the export with any transformers-compatible server, or use `snug chat`.")
    from .runtime.server import serve

    _runtime_opts(a)
    serve(a.run, host=a.host, port=a.port, n_ctx=a.ctx, unrestricted=a.unrestricted)


def cmd_chat(a, em):
    if not _use_mlx(a):
        from .rtcli import chat as gchat

        gchat(a.run, em, runtime=a.runtime, device=a.device, prompt=a.prompt, max_tokens=a.max_tokens,
              temperature=a.temperature)
        return
    from .runtime.generate import chat

    _runtime_opts(a)
    chat(a.run, em, prompt=a.prompt, max_tokens=a.max_tokens, temperature=a.temperature, low_memory=a.low_memory,
         spec=a.spec)


def cmd_add_mixer(a, em):
    import json

    from . import runs
    from .runtime import mixer_affine

    md = runs.run_dir(a.run) / "model"
    src = a.source or json.loads((md / "littlebit_nl.json").read_text())["source_model"]
    path = mixer_affine.pack(src, md, bits=a.bits, group_size=a.group_size, em=em)
    em.emit("done", run_id=a.run, path=str(path), gb=round(path.stat().st_size / 1e9, 3))
    if not em.json_mode:
        print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB); the runtime now uses it in place of the coded mixers")


def cmd_add_mtp(a, em):
    import json

    from . import runs
    from .runtime import mtp

    md = runs.run_dir(a.run) / "model"
    src = a.source or json.loads((md / "littlebit_nl.json").read_text())["source_model"]
    path = mtp.pack(src, md, bits=a.bits)
    em.emit("done", run_id=a.run, path=str(path), gb=round(path.stat().st_size / 1e9, 3))
    if not em.json_mode:
        print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB)")


def cmd_ngram_q6(a, em):
    import json

    from . import runs
    from . import ngram_q6
    from .arch import NgramTable, get_arch
    from .ckpt import Checkpoint

    md = runs.run_dir(a.run) / "model"
    src = a.source or json.loads((md / "littlebit_nl.json").read_text())["external_source"]
    ck = Checkpoint(src)
    arch = get_arch(ck.config)
    li = next(iter(arch.ple_layers))
    table = NgramTable(ck, arch.layer_prefix(li) + "ple.ple_embedding.")
    log = (lambda m: em.emit("progress", msg=m)) if em.json_mode else print
    path = ngram_q6.convert(table, md, log=log)
    meta = json.loads((md / ngram_q6.META).read_text())
    em.emit("done", run_id=a.run, path=str(path), gb=round(path.stat().st_size / 1e9, 2),
            rel_rmse=meta.get("rel_rmse_sampled"))
    if not em.json_mode:
        print(f"wrote {path} ({path.stat().st_size / 1e9:.1f} GB), sampled rel. RMSE "
              f"{100 * (meta.get('rel_rmse_sampled') or 0):.2f}%")


def cmd_recommend(a, em):
    """Comparative quant table + t/s for this Mac + a recommended size (see recommend.py)."""
    from .recommend import recommend

    recommend(a, em)


def cmd_host(a, em):
    from . import hardware, host

    h = host.info().as_dict()
    hw = hardware.detect()
    em.emit("host", **h, profile=hw.as_dict())
    if not em.json_mode:
        print(f"\n  OS: {h['os']} {h['arch']}  Python {h['python']}\n  CPU: {h['cpu']}\n  RAM: {h['ram_gb']} GB")
        for g in h["gpus"]:
            print(f"  GPU: {g['name']} ({g['vendor']}" + (f", {g['vram_gb']:.0f} GB" if g["vram_gb"] else "") + ")")
        print(f"  MLX: {'yes' if h['mlx'] else 'no'}   torch device: {h['torch_device']}   best: {h['best_backend']}")
        print(f"  speed profile: {hw.key} - {hw.name}: {hw.bw_gbps:.0f} GB/s, {hw.fp32_tflops:.1f} TFLOPS fp32\n")


def cmd_estimate(a, em):
    from .estimate import run_cli

    if not (a.model or a.run):
        raise SystemExit("give --model <checkpoint dir> or --run <run>")
    run_cli(a, em)


def cmd_verify(a, em):
    from .verify import verify

    res = verify(a.run, runtime=a.runtime, device=a.device, em=em, reference=not a.no_reference,
                 gen_tokens=a.gen_tokens)
    return 0 if res["passed"] else 1


def cmd_arch_check(a, em):
    from .verify import arch_check

    res = arch_check(a.model, em, tokens=a.tokens)
    if not em.json_mode:
        print(f"\n  arch-check {res['arch']}: {'PASSED' if res['passed'] else 'FAILED'}  "
              f"KLD mean {res['kld_mean']:.2e} max {res['kld_max']:.2e}, top-1 {res['top1']:.3f}\n")
    return 0 if res["passed"] else 1


def cmd_export_hf(a, em):
    from .unpack import export_hf

    out = export_hf(a.run, a.out, dtype=a.dtype, em=em)
    em.emit("done", path=str(out))
    if not em.json_mode:
        print(f"wrote {out} (plain Hugging Face checkpoint, dequantised to {a.dtype})")


def cmd_runtimes(a, em):
    from . import plugins, runtimes

    rows = [r.as_dict() for r in runtimes.all_runtimes(refresh=True)]
    em.emit("runtimes", runtimes=rows, plugin_errors=plugins.errors)
    if not em.json_mode:
        print()
        for r in rows:
            ok = "ok " if r["available"] else " - "
            print(f"  {ok} {r['name']:<14} p{r['priority']:<4} {r['description']}"
                  + ("" if r["available"] else f"  [{r['reason']}]"))
        for f, e in plugins.errors.items():
            print(f"  BROKEN plugin {f}: {e}")
        print()


def cmd_support(a, em):
    from .support import print_support, support

    s = support(a.model or a.run)
    em.emit("support", **s)
    if not em.json_mode:
        print_support(s)


def cmd_kapitsa(a, em):
    from .kapitsa import check, print_check

    c = check(a.run or a.model, a.machine, a.ram_gb)
    em.emit("kapitsa", **c)
    if not em.json_mode:
        print_check(c)


def cmd_tiny(a, em):
    from .support import tiny

    out = tiny(a.model, a.out, layers=a.layers)
    em.emit("done", path=str(out))
    if not em.json_mode:
        print(f"wrote tiny random copy to {out}")


def cmd_agent(a, em):
    from .agent.loop import run_agent

    if a.action != "build":
        a.target = "fix"
    if not (a.model or a.run):
        raise SystemExit("give --model <checkpoint dir> and/or --run <run>")
    return run_agent(a, em)


def build_parser():
    p = argparse.ArgumentParser(prog="snug", description="Snug: near-lossless LLM compression and inference "
                                "(macOS / Linux / Windows; MLX on Apple Silicon, torch everywhere)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--json", action="store_true", help="emit JSON Lines events on stdout")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("inspect", cmd_inspect, "architecture summary")
    sp.add_argument("--model", required=True)

    sp = add("plan", cmd_plan, "bit allocation + size/RAM/speed estimate")
    sp.add_argument("--model", required=True)
    sp.add_argument("--variant", default="A", type=str.upper, choices=["A", "B", "C"])
    sp.add_argument("--machine", default=None, help="t/s machine profile (default: auto-detect; e.g. m4, m1-max)")
    sp.add_argument("--target-ram-gb", type=float, default=None)
    sp.add_argument("--other-bits", type=int, default=8)
    sp.add_argument("--embed-bits", type=int, default=None, help="embedding table bits (default: --other-bits)")
    sp.add_argument("--head-bits", type=int, default=None, help="lm_head bits (default: --other-bits)")
    sp.add_argument("--bits", type=float, default=None,
                    help="variant A only: average b/w of the coded linears instead of 3.1 (e.g. 2.25 for 16 GB Macs)")
    sp.add_argument("--base-bits", type=float, default=0.0,
                    help="LittleBit binary low-rank base budget (b/w); 0 = off (measured better on Qwen3-0.6B)")

    sp = add("compress", cmd_compress, "layer-by-layer compression (resumable)")
    sp.add_argument("--model", required=True)
    sp.add_argument("--variant", default="A", type=str.upper, choices=["A", "B", "C"])
    sp.add_argument("--run-id", default=None)
    sp.add_argument("--calib-tokens", type=int, default=262144)
    sp.add_argument("--seq-len", type=int, default=2048)
    sp.add_argument("--calib-source", default="wikitext2+c4",
                    help="'+'-joined sources: wikitext2, c4, chat, code, zh, math; 'mix' = all six; 'random'")
    sp.add_argument("--resume", action="store_true")
    sp.add_argument("--target-ram-gb", type=float, default=None)
    sp.add_argument("--other-bits", type=int, default=8)
    sp.add_argument("--embed-bits", type=int, default=None, help="embedding table bits (default: --other-bits)")
    sp.add_argument("--head-bits", type=int, default=None, help="lm_head bits (default: --other-bits)")
    sp.add_argument("--bits", type=float, default=None,
                    help="variant A only: average b/w of the coded linears instead of 3.1 (e.g. 2.25 for 16 GB Macs)")
    sp.add_argument("--base-bits", type=float, default=0.0,
                    help="LittleBit binary low-rank base budget (b/w); 0 = off (measured better on Qwen3-0.6B)")
    sp.add_argument("--trellis-L", type=int, default=16)
    sp.add_argument("--ft-steps", type=int, default=-1, help="fine-tune steps per block (-1 auto, 0 off)")
    sp.add_argument("--ft-batch", type=int, default=4096)
    sp.add_argument("--freeze-latent", action="store_true", help="do not train LittleBit sign latents")
    sp.add_argument("--ft-lr", type=float, default=1e-3, help="relative Adam lr for scale vectors")
    sp.add_argument("--ft-lr-latent", type=float, default=2e-4, help="Adam lr for sign latents (unit RMS)")
    sp.add_argument("--alloc", default="fisher", choices=["fisher", "proxy"],
                    help="bit allocation: global Fisher-sensitivity (default) or the old per-layer proxy")
    sp.add_argument("--fisher-tokens", type=int, default=16384, help="tokens for the sensitivity pass")
    sp.add_argument("--hess-shrink", type=float, default=8192.0,
                    help="MoE: pseudo-tokens of the layer's pooled Hessian mixed into each expert's (0 = off)")
    sp.add_argument("--no-code-mixer", action="store_true",
                    help="keep the token-mixer linears (Qwen3.5 DeltaNet / attention) at --other-bits affine")
    sp.add_argument("--layer-mult", default="",
                    help='JSON file {"layers": {layer: factor}}: per-layer sensitivity correction for the allocation')
    sp.add_argument("--ft-weight", default="fisher", choices=["fisher", "mse"],
                    help="fine-tune loss: diagonal-Fisher weighted block output (default) or plain MSE")
    sp.add_argument("--max-layers", type=int, default=-1, help="debug: stop after N layers")
    sp.add_argument("--seed", type=int, default=0)

    sp = add("pause", cmd_pause, "request a clean stop of a running compress job")
    sp.add_argument("--run", required=True)

    sp = add("eval", cmd_eval, "KL divergence / top-1 / perplexity vs the original")
    sp.add_argument("--run", required=True)
    sp.add_argument("--all-ram", action="store_true",
                    help="variant B: load the SSD-tier experts into RAM too (same output; needs the whole model in memory)")
    sp.add_argument("--ram-only", action="store_true",
                    help="variant B: route among the RAM-tier experts only (faster, changes the model)")
    sp.add_argument("--hc-bits", type=int, choices=[8, 16], default=None,
                    help="Flash-Next hyper-connection weights: 16 (as stored) or 8-bit affine (-0.6 GB, ~2%% faster)")
    sp.add_argument("--reference", default=None)
    sp.add_argument("--tokens", type=int, default=16384)
    sp.add_argument("--seq-len", type=int, default=1024)
    sp.add_argument("--eval-set", default="wikitext2", choices=["wikitext2", "mix", "chat_long"],
                    help="mix: WikiText-2 + held-out chat / code / Chinese / math, with per-domain results; "
                         "chat_long: whole multi-turn conversations (use --seq-len 2048 --tokens 49152)")

    sp = add("baseline", cmd_baseline, "score standard MLX affine quantisation of the original (same eval)")
    sp.add_argument("--model", required=True)
    sp.add_argument("--mlp-bits", type=int, default=4, help="MLP/expert bits (16 = unquantised)")
    sp.add_argument("--mlp-group-size", type=int, default=None)
    sp.add_argument("--other-bits", type=int, default=8)
    sp.add_argument("--embed-bits", type=int, default=None, help="embedding table bits (default: --other-bits)")
    sp.add_argument("--head-bits", type=int, default=None, help="lm_head bits (default: --other-bits)")
    sp.add_argument("--mixer-bits", type=int, default=None,
                    help="Qwen3.5 hybrids: bits for the DeltaNet / attention linears LittleBit codes (default: --other-bits)")
    sp.add_argument("--group-size", type=int, default=64)
    sp.add_argument("--tokens", type=int, default=16384)
    sp.add_argument("--seq-len", type=int, default=1024)
    sp.add_argument("--eval-set", default="wikitext2", choices=["wikitext2", "mix", "chat_long"],
                    help="mix: WikiText-2 + held-out chat / code / Chinese / math, with per-domain results; "
                         "chat_long: whole multi-turn conversations (use --seq-len 2048 --tokens 49152)")

    sp = add("bench", cmd_bench, "decode/prompt tok/s and peak memory")
    sp.add_argument("--run", required=True)
    sp.add_argument("--all-ram", action="store_true",
                    help="variant B: load the SSD-tier experts into RAM too (same output; needs the whole model in memory)")
    sp.add_argument("--ram-only", action="store_true",
                    help="variant B: route among the RAM-tier experts only (faster, changes the model)")
    sp.add_argument("--hc-bits", type=int, choices=[8, 16], default=None,
                    help="Flash-Next hyper-connection weights: 16 (as stored) or 8-bit affine (-0.6 GB, ~2%% faster)")
    sp.add_argument("--runtime", default="auto", help="auto | mlx | torch | torch-dense | <plugin> (snug runtimes)")
    sp.add_argument("--device", default="auto", help="torch device: auto | cuda | cuda:1 | xpu | mps | cpu")
    sp.add_argument("--prompt-tokens", type=int, default=512)
    sp.add_argument("--gen-tokens", type=int, default=128)
    sp.add_argument("--low-memory", action="store_true", default=None,
                    help="16 GB-Mac settings (default below 32 GB of RAM): 0.5 GB buffer cache, 512-token prompt chunks")

    sp.add_argument("--spec", type=int, default=0, metavar="K",
                    help="speculative decoding: the MTP head drafts K tokens per check (1-2; needs lbmac add-mtp). "
                         "The bench prompt repeats itself, so this overstates the gain on real text")

    sp = add("serve", cmd_serve, "OpenAI-compatible HTTP server (llama-server-like: /v1/models, /props, "
                                 "/v1/chat/completions) for agent apps such as Code Hero")
    sp.add_argument("--run", required=True)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000, help="8000: a port Code Hero probes for custom servers")
    sp.add_argument("--ctx", type=int, default=32768, help="context window in tokens (KV is ~24 KB per token)")
    sp.add_argument("--unrestricted", action="store_true",
                    help="Flash-Next: apply the refusal-direction ablation saved with the model (model/ablation.npz)")
    sp.add_argument("--all-ram", action="store_true",
                    help="variant B: load the SSD-tier experts into RAM too (needs the raised GPU cap on 64 GB)")
    sp.add_argument("--ram-only", action="store_true", help="variant B: route among the RAM-tier experts only")
    sp.add_argument("--hc-bits", type=int, choices=[8, 16], default=None)

    sp = add("chat", cmd_chat, "chat; JSON requests on stdin")
    sp.add_argument("--run", required=True)
    sp.add_argument("--all-ram", action="store_true",
                    help="variant B: load the SSD-tier experts into RAM too (same output; needs the whole model in memory)")
    sp.add_argument("--ram-only", action="store_true",
                    help="variant B: route among the RAM-tier experts only (faster, changes the model)")
    sp.add_argument("--hc-bits", type=int, choices=[8, 16], default=None,
                    help="Flash-Next hyper-connection weights: 16 (as stored) or 8-bit affine (-0.6 GB, ~2%% faster)")
    sp.add_argument("--runtime", default="auto", help="auto | mlx | torch | torch-dense | <plugin> (snug runtimes)")
    sp.add_argument("--device", default="auto", help="torch device: auto | cuda | cuda:1 | xpu | mps | cpu")
    sp.add_argument("--prompt", default=None, help="single prompt instead of stdin requests")
    sp.add_argument("--max-tokens", type=int, default=256)
    sp.add_argument("--temperature", type=float, default=0.7)
    sp.add_argument("--spec", type=int, default=0, metavar="K",
                    help="speculative decoding: the MTP head drafts K tokens per check (2 is best on Qwen3.8-27B: "
                         "1.17x on chat prompts, same output; needs lbmac add-mtp; +0.24 GB)")
    sp.add_argument("--low-memory", action="store_true", default=None,
                    help="16 GB-Mac settings (default below 32 GB of RAM): 0.5 GB buffer cache, 512-token prompt chunks")

    sp = add("add-mixer", cmd_add_mixer, "re-quantise a run's token mixers as MLX affine from the original "
             "(faster decode where the coded mixers are slow, e.g. Flash-Next; delete the file to go back)")
    sp.add_argument("--run", required=True)
    sp.add_argument("--source", default=None, help="original checkpoint (default: the run's source_model)")
    sp.add_argument("--bits", type=int, default=6, help="affine bits (6: +0.5 GB on Flash-Next vs the coded mixers)")
    sp.add_argument("--group-size", type=int, default=64)

    sp = add("add-mtp", cmd_add_mtp, "pack the model's MTP head (speculative-decoding drafter) next to a run's model")
    sp.add_argument("--run", required=True)
    sp.add_argument("--source", default=None, help="original checkpoint (default: the run's source_model)")
    sp.add_argument("--bits", type=int, default=4, help="affine bits for the head's linears")

    sp = add("ngram-q6", cmd_ngram_q6, "Flash-Next: write a 6-bit copy of the n-gram table into a run's model dir")
    sp.add_argument("--run", required=True)
    sp.add_argument("--source", default=None, help="original checkpoint (default: the run's external_source)")

    sp = add("recommend", cmd_recommend,
             "comparative quant table + t/s for this Mac + a recommended compression size")
    sp.add_argument("--model", required=True)
    sp.add_argument("--machine", default=None,
                    help="machine profile for the t/s estimate (default: auto-detect). e.g. m4, m4-pro, m1-max, "
                         "rtx4090, rtx3060, rx7900xtx, cpu-ddr5; see snug/hardware.py")
    sp.add_argument("--ram-gb", type=float, default=None,
                    help="memory of the target machine: RAM for Macs/CPUs (16 for a 16 GB M4), VRAM for GPUs")
    sp.add_argument("--target-ram-gb", type=float, default=None,
                    help="RAM budget for the model (default: target RAM minus --headroom-gb)")
    sp.add_argument("--headroom-gb", type=float, default=5.0,
                    help="RAM left free for macOS and other apps (default 5 GB)")
    sp.add_argument("--bits", default=None,
                    help="comma-separated average bit-widths to compare (default: 2.25,2.5,3.0,3.5,4.0,4.25)")
    sp.add_argument("--other-bits", type=int, default=8)
    sp.add_argument("--embed-bits", type=int, default=4, help="embedding table bits (default 4: 16 GB-Mac friendly)")
    sp.add_argument("--head-bits", type=int, default=6, help="lm_head bits (default 6)")
    sp.add_argument("--runtime", default=None,
                    help="speed model: mlx (Macs, default) | fused (other machines, default) | torch | torch-dense")
    sp.add_argument("--min-tok-s", type=float, default=3.0,
                    help="recommendation floor: do not recommend a size slower than this (default 3 tok/s)")

    sp = add("runs", cmd_runs, "list runs")

    sp = add("host", cmd_host, "this machine: OS, CPU, RAM, GPUs, usable backends, speed profile")

    sp = add("estimate", cmd_estimate, "tok/s estimate for a model x bits x machine x runtime (the t/s guesser)")
    sp.add_argument("--model", default=None, help="original checkpoint folder")
    sp.add_argument("--run", default=None, help="or a packed run (uses its real bit-width)")
    sp.add_argument("--bits", type=float, default=None, help="average coded bits (default 3.0, or the run's)")
    sp.add_argument("--machine", default=None, help="profile, e.g. m4, rtx4090, rx7900xtx, cpu-ddr5 (default: detect)")
    sp.add_argument("--compare", default=None, help="machines to compare, NAME[:MEM_GB], e.g. m4:16,rtx4090,cpu-ddr5:64")
    sp.add_argument("--ram-gb", type=float, default=None, help="memory of the target machine (RAM, or VRAM for GPUs)")
    sp.add_argument("--headroom-gb", type=float, default=5.0)
    sp.add_argument("--runtime", default="all", help="all | mlx | fused | torch | torch-dense (comma-separated)")
    sp.add_argument("--ctx", type=int, default=4096, help="context length the KV cache is sized for")
    sp.add_argument("--embed-bits", type=int, default=4)
    sp.add_argument("--head-bits", type=int, default=6)

    sp = add("verify", cmd_verify, "test a runtime on a packed run: decode, logits vs reference, cache, speed")
    sp.add_argument("--run", required=True)
    sp.add_argument("--runtime", default="auto")
    sp.add_argument("--device", default="auto")
    sp.add_argument("--no-reference", action="store_true", help="skip the fp32 reference forward (self-checks only)")
    sp.add_argument("--gen-tokens", type=int, default=48)

    sp = add("arch-check", cmd_arch_check, "snug's arch forward vs transformers on a checkpoint (use a tiny copy)")
    sp.add_argument("--model", required=True)
    sp.add_argument("--tokens", type=int, default=24)

    sp = add("export-hf", cmd_export_hf, "write a run as a plain (dequantised) Hugging Face checkpoint")
    sp.add_argument("--run", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])

    sp = add("runtimes", cmd_runtimes, "list runtimes (built-in + plugins) and whether each works here")

    sp = add("support", cmd_support, "what works for a model on this machine, and what to build")
    sp.add_argument("--model", default=None)
    sp.add_argument("--run", default=None)

    sp = add("tiny", cmd_tiny, "write a small random-weight copy of a model (same arch + tokenizer) for testing")
    sp.add_argument("--model", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--layers", type=int, default=2)

    sp = add("kapitsa", cmd_kapitsa, "what a model needs to run on Kapitsa, the fast engine for Macs (any model or pack)")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="original checkpoint folder")
    g.add_argument("--run", help="packed run (its real shapes and rates)")
    sp.add_argument("--machine", default=None, help="Mac to check for, e.g. m4, m1-max (default: this one)")
    sp.add_argument("--ram-gb", type=float, default=None, help="its memory, e.g. 16")

    sp = add("agent", cmd_agent, "LLM agent that builds, tests and fixes arch / runtime support for a model")
    sp.add_argument("action", choices=["build", "fix"], help="build: add support; fix: repair a failing runtime")
    sp.add_argument("--model", default=None, help="original checkpoint folder")
    sp.add_argument("--run", default=None, help="packed run to work on")
    sp.add_argument("--runtime", default=None, help="runtime to fix / to target")
    sp.add_argument("--target", default="runtime", choices=["runtime", "arch", "fused", "kapitsa"],
                    help="runtime: make it run + verify; arch: compression support; fused: fast kernel for this GPU/CPU; "
                         "kapitsa: run its packs on the fast Mac engine (kapitsa/README.md)")
    sp.add_argument("--goal", default=None, help="extra instructions in your own words")
    sp.add_argument("--provider", default="anthropic",
                    help="anthropic/claude (default), chatgpt, kimi, deepseek, openrouter, groq, together, mistral, "
                         "gemini, local (auto-finds Ollama / LM Studio / llama.cpp / vLLM / snug serve), ollama, "
                         "lmstudio, llamacpp, vllm, or openai (= any OpenAI-compatible server, with --base-url)")
    sp.add_argument("--agent-model", default=None,
                    help="model id (default claude-opus-5-5 for anthropic; for local servers the loaded model; "
                         "hosted providers list their models if omitted)")
    sp.add_argument("--base-url", default=None, help="server URL ending in /v1, e.g. http://192.168.1.5:1234/v1")
    sp.add_argument("--api-key-env", default=None,
                    help="environment variable holding the API key (default per provider, e.g. OPENAI_API_KEY)")
    sp.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    sp.add_argument("--approval", default="ask", choices=["ask", "auto", "trust"],
                    help="ask: confirm commands off the allow-list; auto: run allow-listed only; trust: run all")
    sp.add_argument("--allow-core", action="store_true", help="let the agent edit snug/ core files (backed up first)")
    sp.add_argument("--max-turns", type=int, default=80)
    return p


def main() -> None:
    _quiet()
    parser = build_parser()
    a = parser.parse_args()
    from .events import Emitter

    em = Emitter(json_mode=a.json)
    try:
        rc = a.fn(a, em)
        rc = 0 if rc is None else int(rc)
    except KeyboardInterrupt:
        em.error("interrupted")
        rc = 130
    except SystemExit as e:
        if e.code not in (0, None):
            em.error(str(e.code))
            rc = 1
        else:
            rc = 0
    except BaseException as e:  # noqa: BLE001
        em.error(f"{type(e).__name__}: {e}", e)
        rc = 1
    sys.stdout.flush()
    sys.exit(rc)


if __name__ == "__main__":
    main()
