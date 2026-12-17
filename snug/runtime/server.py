"""OpenAI-compatible HTTP server for a LittleBit-NL run (`lbmac serve`), shaped like llama-server so agent apps that
auto-detect local servers (Code Hero, ...) can use it: GET /v1/models, /props, /health; POST /v1/chat/completions
(streaming SSE or not), with reasoning sent as `reasoning_content`, Qwen3-Coder XML tool calls returned as native
`tool_calls` when the request lists tools, usage and llama-server `timings`.

One sequence at a time (requests wait for a lock). Prompt reuse: the KV / DeltaNet caches of the last request are
kept, and so is a copy taken right after the last prompt was read. A new prompt that extends either is only read
from where it differs (an agent's next turn usually re-renders the last assistant message without its thinking,
so it extends the snapshot, not the full cache). Anything else is read from the start.
"""
from __future__ import annotations

import copy
import json
import queue
import re
import threading
import traceback
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
import numpy as np

from .generate import _stop_ids, load, sample
from .model import LBNLModel


def _copy_caches(caches):
    """Independent copies of the per-layer caches (mx arrays copied: KVCache writes keys/values in place)."""
    def cp(obj):
        d = copy.copy(obj)
        for k, v in vars(obj).items():
            if isinstance(v, mx.array):
                setattr(d, k, mx.array(v))
            elif isinstance(v, np.ndarray):
                setattr(d, k, v.copy())
            elif hasattr(v, "__dict__") and type(v).__module__ == LBNLModel.__module__:
                setattr(d, k, cp(v))
        return d
    out = [cp(c) for c in caches]
    mx.eval([v for c in out for v in vars(c).values() if isinstance(v, mx.array)])
    return out


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", None))
    return str(content)


def _clean_messages(messages: list) -> list:
    out = []
    for m in messages:
        m = dict(m)
        m["content"] = _text(m.get("content"))
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.get("function", tc)
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn["arguments"] = {"input": args}
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _parse_tool_calls(text: str, tools: list | None):
    """Qwen3-Coder XML tool calls -> (OpenAI tool_calls, the text without them)."""
    types = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = (fn.get("parameters") or {}).get("properties") or {}
        types[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    calls = []
    for i, m in enumerate(_TC_RE.finditer(text)):
        name, body = m.group(1), m.group(2)
        args = {}
        for pm in _PARAM_RE.finditer(body):
            k, v = pm.group(1), pm.group(2)
            if types.get(name, {}).get(k) not in (None, "string"):
                try:
                    v = json.loads(v)
                except (json.JSONDecodeError, ValueError):
                    pass
            args[k] = v
        calls.append({"index": i, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls, _TC_RE.sub("", text).strip() if calls else text


class Engine:
    def __init__(self, run: str, n_ctx: int, unrestricted: bool = False):
        self.rd, self.model, self.tok = load(run, low_memory=True)
        # refusal-direction ablation saved with the model (ablation.npz): switchable per server at run time
        # (POST /littlebit/unrestricted), so Code Hero can turn it on and off without a reload
        self.abl_available = (self.rd / "model" / self.model.ABLATION_FILE).exists()
        self.unrestricted = False
        if unrestricted:
            self.set_unrestricted(True)
        self.name = f"littlebit-{run}"
        self.n_ctx = n_ctx
        self.stop = _stop_ids(self.tok)
        p = self.rd / "model" / "chat_template.jinja"
        self.template = p.read_text() if p.exists() else (self.tok.chat_template or "")
        self.lock = threading.Lock()
        self.caches, self.ids = None, []          # what the live caches hold
        self.snap = None                          # (prompt ids up to its final header, caches there, -)
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")

    def set_unrestricted(self, on: bool):
        """Turn the refusal ablation on / off (main thread: it builds MLX arrays). The live caches and the prompt
        snapshot were computed in the other mode, so they are dropped when it changes."""
        on = bool(on)
        if on and not self.abl_available:
            raise ValueError("this model has no refusal ablation (model/ablation.npz)")
        if on != self.unrestricted:
            if on:
                self.model.load_ablation()
            else:
                self.model.set_ablation(None)
            self.unrestricted = on
            self.caches, self.ids, self.snap = None, [], None
            print(f"  unrestricted {'on' if on else 'off'}", flush=True)

    def unrestricted_state(self) -> dict:
        return {"available": self.abl_available, "on": self.unrestricted}

    def warmup(self):
        """Compile the GPU kernels (prompt chunks, the remainder, decode) before the first real request."""
        ids = self.prompt_ids({"messages": [{"role": "user", "content": "warm up " * 300}]})
        for _ in self.generate(ids, 4, 0.0, 1.0):
            pass
        self.caches, self.ids, self.snap = None, [], None

    def prompt_ids(self, body: dict) -> list[int]:
        kw = dict(body.get("chat_template_kwargs") or {})
        kw.pop("reasoning_effort", None)
        tools = body.get("tools") or None
        ids = self.tok.apply_chat_template(_clean_messages(body.get("messages") or []), tools=tools,
                                           add_generation_prompt=True, tokenize=True, **kw)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)

    def _read_prompt(self, ids: list[int]):
        """-> (last logits [1, V], tokens reused). Reuses the live caches or the snapshot when they are a prefix."""
        m = self.model
        n = len(ids)
        base, src = 0, None
        if self.caches is not None and 0 < len(self.ids) < n and ids[: len(self.ids)] == self.ids:
            base, src = len(self.ids), "live"
        elif self.snap is not None and 0 < len(self.snap[0]) < n and ids[: len(self.snap[0])] == self.snap[0]:
            base, src = len(self.snap[0]), "snapshot"
        if src == "snapshot":
            self.caches = _copy_caches(self.snap[1])
        elif src is None:
            self.caches = m.new_cache()
        self.ids = list(ids[:base])
        # read up to the final "<|im_start|>assistant..." header first and keep a copy there: the next turn re-renders
        # this one's reply (its thinking dropped or re-spaced), so what it shares with this prompt ends right there
        g = max((i for i, t in enumerate(ids) if t == self.im_start), default=0)
        if g > base + 1:
            mx.eval(m.hidden(mx.array([ids[base:g]], dtype=mx.int32), self.caches))
            self.ids = list(ids[:g])
            self.snap = (list(ids[:g]), _copy_caches(self.caches), None)
            base_read = g
        else:
            base_read = base
        H = m.hidden(mx.array([ids[base_read:]], dtype=mx.int32), self.caches)
        logits = m.logits(H[:, -1, :])
        self.ids = list(ids)
        mx.eval(logits)
        return logits, base

    def generate(self, ids, max_tokens, temperature, top_p):
        """Yields token ids (stop token excluded); sets self.stats at the end."""
        m = self.model
        t0 = time.perf_counter()
        logits, base = self._read_prompt(ids)
        t1 = time.perf_counter()
        self.stats = dict(prompt_n=len(ids) - base, cache_n=base, prompt_s=t1 - t0, predicted_n=0, predicted_s=0.0)

        def step(tk):
            return sample(m(tk.reshape(1, 1), self.caches)[:, -1, :], temperature, top_p)

        tok = sample(logits, temperature, top_p)
        nxt = step(tok)
        mx.async_eval(nxt)
        n = 0
        try:
            while True:
                ti = int(tok.item())
                self.ids.append(ti)                 # step(tok) has fed it to the caches
                if ti in self.stop:
                    break
                n += 1
                yield ti
                if n >= max_tokens:
                    break
                tok, nxt = nxt, step(nxt)
                mx.async_eval(nxt)
        finally:
            self.stats["predicted_n"] = n
            self.stats["predicted_s"] = time.perf_counter() - t1


class _Stream:
    """Splits the generated text into reasoning (inside <think>), content and tool calls, for streaming."""

    def __init__(self, in_think: bool, hold_tools: bool, stops):
        self.in_think, self.hold_tools, self.stops = in_think, hold_tools, [s for s in (stops or []) if s]
        self.buf = ""            # text not yet routed (could be the start of a tag)
        self.content = ""
        self.reasoning = ""
        self.tool_text = None    # from "<tool_call>" on, when hold_tools
        self.stopped = False
        self.started = False     # content seen (leading whitespace is dropped)

    def feed(self, text: str, final: bool = False):
        """-> list of (field, delta) to send now."""
        out = []
        self.buf += text
        while self.buf and not self.stopped:
            if self.in_think:
                i = self.buf.find("</think>")
                if i >= 0:
                    r, self.buf = self.buf[:i], self.buf[i + 8:].lstrip("\n")
                    self.in_think = False
                    if r:
                        self.reasoning += r
                        out.append(("reasoning_content", r))
                    continue
                if final:
                    r, self.buf = self.buf, ""
                else:                                   # keep a tail that could be the start of "</think>"
                    k = len(self.buf) - 8
                    r, self.buf = (self.buf[:k], self.buf[k:]) if k > 0 else ("", self.buf)
                if r:
                    self.reasoning += r
                    out.append(("reasoning_content", r))
                break
            if self.tool_text is not None:
                self.tool_text += self.buf
                self.buf = ""
                break
            if not self.started:
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
            if self.buf.startswith("<think>"):
                self.buf = self.buf[7:]
                self.in_think = True
                continue
            cut = len(self.buf)
            for s in self.stops:
                j = self.buf.find(s)
                if j >= 0 and j < cut:
                    cut, self.stopped = j, True
            if self.stopped:
                self.buf = self.buf[:cut]
            j = self.buf.find("<tool_call>") if self.hold_tools else -1
            if j >= 0:
                c, self.tool_text, self.buf = self.buf[:j], self.buf[j:], ""
            else:
                hold = max([12] + [len(x) for x in self.stops])   # a tail that could start a tag or a stop string
                keep = 0 if (final or self.stopped) else min(len(self.buf), hold)
                c, self.buf = self.buf[: len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if c:
                self.started = True
                self.content += c
                out.append(("content", c))
            break
        return out


def make_handler(engine: Engine, jobs: queue.Queue):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0].rstrip("/")
            if p in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [{"id": engine.name, "object": "model",
                                                             "owned_by": "littlebits", "created": 0,
                                                             "littlebit": {"unrestricted": engine.unrestricted_state()}}]})
            elif p in ("/littlebit/unrestricted", "/v1/littlebit/unrestricted"):
                self._json(200, engine.unrestricted_state())
            elif p in ("/props", "/v1/props"):
                self._json(200, {"default_generation_settings": {"n_ctx": engine.n_ctx}, "total_slots": 1,
                                 "chat_template": engine.template, "model_path": str(engine.rd / "model"),
                                 "build_info": "lbmac LittleBit-NL"})
            elif p in ("/health", "/v1/health"):
                self._json(200, {"status": "ok"})
            else:
                self._json(404, {"error": {"message": f"no route {p}"}})

        def do_POST(self):
            p = self.path.split("?")[0].rstrip("/")
            unr = p in ("/littlebit/unrestricted", "/v1/littlebit/unrestricted")
            if p not in ("/v1/chat/completions", "/chat/completions") and not unr:
                return self._json(404, {"error": {"message": f"no route {p}"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            if unr:                                   # {"on": true|false} -> the new state
                done, res = threading.Event(), []

                def switch():
                    try:
                        with engine.lock:
                            engine.set_unrestricted(bool(body.get("on")))
                        res.append((200, engine.unrestricted_state()))
                    except ValueError as e:
                        res.append((400, {"error": {"message": str(e)}, **engine.unrestricted_state()}))
                jobs.put((switch, done))
                done.wait()
                return self._json(*res[0])
            # MLX streams belong to the thread that made them: the main thread runs every request (one at a time),
            # this HTTP thread waits until its request is done
            done, err = threading.Event(), []

            def job():
                try:
                    self._chat(body)
                except (BrokenPipeError, ConnectionResetError):
                    print("  client disconnected", flush=True)
                except Exception as e:
                    traceback.print_exc()
                    err.append(e)
            jobs.put((job, done))
            done.wait()
            if err:
                try:
                    self._json(500, {"error": {"message": f"{type(err[0]).__name__}: {err[0]}"}})
                except Exception:
                    pass

        def _chat(self, body: dict):
            stream = bool(body.get("stream"))
            tools = body.get("tools") or None
            temp = float(body.get("temperature", 0.7) if body.get("temperature") is not None else 0.7)
            top_p = float(body.get("top_p") or 0.95)
            stops = body.get("stop")
            stops = [stops] if isinstance(stops, str) else (stops or [])
            with engine.lock:
                try:
                    ids = engine.prompt_ids(body)
                except Exception as e:
                    return self._json(400, {"error": {"message": f"chat template: {e}"}})
                room = engine.n_ctx - len(ids)
                if room < 16:
                    return self._json(400, {"error": {"message": f"the request ({len(ids)} tokens) exceeds the "
                                                                 f"context size ({engine.n_ctx} tokens)"}})
                max_tokens = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or room), room)
                in_think = engine.tok.decode(ids[-3:]).rstrip().endswith("<think>")
                st = _Stream(in_think, bool(tools), stops)
                rid, created = f"chatcmpl-{uuid.uuid4().hex[:16]}", int(time.time())

                def chunk(delta, finish=None):
                    return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": engine.name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

                def send(obj):
                    self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    send(chunk({"role": "assistant", "content": ""}))
                out_ids, text_so_far, finish = [], "", "stop"
                print(f"> {len(ids)} prompt tokens, max {max_tokens} new", flush=True)
                gen = engine.generate(ids, max_tokens, temp, top_p)
                for t in gen:
                    out_ids.append(t)
                    text = engine.tok.decode(out_ids, skip_special_tokens=False)
                    if text.endswith("�"):
                        continue
                    delta, text_so_far = text[len(text_so_far):], text
                    for field, d in st.feed(delta):
                        if stream:
                            send(chunk({field: d}))
                    if st.stopped:
                        break
                else:
                    if len(out_ids) >= max_tokens:
                        finish = "length"
                gen.close()
                for field, d in st.feed("", final=True):
                    if stream:
                        send(chunk({field: d}))
                calls = []
                if st.tool_text is not None:
                    calls, rest = _parse_tool_calls(st.tool_text, tools)
                    if not calls:                 # not a parseable call: hand it back as text
                        st.content += st.tool_text
                        if stream:
                            send(chunk({"content": st.tool_text}))
                    elif rest:
                        st.content += rest
                if calls:
                    finish = "tool_calls"
                s = engine.stats
                usage = {"prompt_tokens": len(ids), "completion_tokens": s["predicted_n"],
                         "total_tokens": len(ids) + s["predicted_n"],
                         "prompt_tokens_details": {"cached_tokens": s["cache_n"]}}
                timings = {"prompt_n": s["prompt_n"], "cache_n": s["cache_n"], "predicted_n": s["predicted_n"],
                           "prompt_ms": s["prompt_s"] * 1e3, "predicted_ms": s["predicted_s"] * 1e3,
                           "prompt_per_second": s["prompt_n"] / s["prompt_s"] if s["prompt_s"] > 0 else 0,
                           "predicted_per_second": s["predicted_n"] / s["predicted_s"] if s["predicted_s"] > 0 else 0}
                print(f"< {s['predicted_n']} tokens at {timings['predicted_per_second']:.1f} tok/s; prompt: "
                      f"{s['cache_n']} reused, {s['prompt_n']} read at {timings['prompt_per_second']:.0f} tok/s"
                      + (f"; {len(calls)} tool call(s)" if calls else ""), flush=True)
                if stream:
                    if calls:
                        send(chunk({"tool_calls": calls}))
                    fin = chunk({}, finish)
                    fin["timings"] = timings
                    send(fin)
                    if (body.get("stream_options") or {}).get("include_usage"):
                        send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": engine.name,
                              "choices": [], "usage": usage})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    msg = {"role": "assistant", "content": st.content}
                    if st.reasoning:
                        msg["reasoning_content"] = st.reasoning
                    if calls:
                        msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
                    self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": engine.name,
                                     "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                     "usage": usage, "timings": timings})

    return H


def serve(run: str, host: str = "127.0.0.1", port: int = 8000, n_ctx: int = 32768, unrestricted: bool = False):
    t0 = time.time()
    print(f"loading {run} ...", flush=True)
    engine = Engine(run, n_ctx, unrestricted)
    t1 = time.time()
    engine.warmup()
    print(f"warm-up {time.time() - t1:.0f} s", flush=True)
    where = "all experts in RAM" if engine.model.ssd is None else "SSD tier on"
    if unrestricted:
        where += f", refusal ablation on ({engine.model.ablation['R'].shape[-2]} directions)"
    print(f"loaded in {time.time() - t0:.0f} s ({where}, {mx.get_active_memory() / 1e9:.1f} GB); serving "
          f"{engine.name} at http://{host}:{port}/v1 (context {n_ctx} tokens)", flush=True)
    jobs: queue.Queue = queue.Queue()
    srv = ThreadingHTTPServer((host, port), make_handler(engine, jobs))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        while True:
            try:
                job, done = jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                job()
            finally:
                done.set()
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
