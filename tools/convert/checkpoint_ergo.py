"""An ergo pack (Amazon Ergo 1.1T-A55B: hybrid NoPE-global / RoPE-local sliding-window GQA attention with QK norms
and gated residuals, a DeepSeek-style routed MXFP4 MoE with a post-expert norm, a relu2 shared expert and a dense
leading block) straight from Amazon's release (model-NNNNN-of-NNNNN.safetensors, config.json, tokenizer.json,
tokenizer_config.json, generation_config.json), for tools/convert/convert.py.

  experts             per MoE layer, n_expert blobs of [up | down] packed bit-exact as ggml MXFP4 (type 39) from
                      the release's E2M1 nibbles and UE8M0 scales; up is [moe_ff rows, n_embd cols] with the input
                      dim paired in each byte, down [n_embd rows, moe_ff cols]
  experts.layout      one `layer 39 39 offset blob_bytes` line per MoE layer
  gguf                every other tensor under Basalt's ergo names, as stored:
                        - attention wqkv and wo, the dense MLP, the token embedding and the output head: BF16 (the
                          embedding F32 as stored); the router (gate_kernel) and the shared expert's projections
                          arrive [in, out] and are stored [out, in]
                        - norms, QK norms, the residual gates' scales, the router bias, the expert output norms: F32
  tokenizer/*, meta   from tokenizer.json/tokenizer_config.json (the U+2581 BPE) and config.json/
                      generation_config.json

The trunk is stored as the release stores it - no rounding - and the embedding and the head stream in row ranges so
the converter holds no multi-gigabyte array.  Needs numpy.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time
from collections.abc import Callable
from typing import NoReturn

import numpy as np

import checkpoint as C
import model_sections as S
from checkpoint_experts import mxfp4_rows

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "ergo"
MXFP4 = 39
TYPE_ID = {"F32": 0, "BF16": 30, "MXFP4": 39}
EXPERTS_PER_JOB = 16
EMB_ROWS_PER_JOB = 512


def _pread(path: str, off: int, n: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(n)
    if len(b) != n:
        raise S.ConvertError(f"{path}: short read at {off}")
    return b


class Geometry:
    """What config.json says about the model: the release's ErgoConfig fields, validated."""

    def __init__(self, prm: dict):
        if prm.get("model_type") != "ergo":
            raise S.ConvertError(f"config.json: model_type {prm.get('model_type')!r}, this adapter converts 'ergo'")
        if prm.get("architectures") != ["ErgoForCausalLM"]:
            raise S.ConvertError(f"config.json: architectures {prm.get('architectures')!r}, expected ['ErgoForCausalLM']")
        moe = prm.get("moe_routing_method"), prm.get("moe_load_balance_strategy")
        if moe != ("sigmoid_topk", "deepseek"):
            raise S.ConvertError(f"config.json: routing {moe!r}, expected sigmoid_topk with deepseek load balancing")
        if not prm.get("moe_expert_output_rms_norm"):
            raise S.ConvertError("config.json: moe_expert_output_rms_norm is expected")
        if prm.get("moe_latent_size"):
            raise S.ConvertError("config.json: a moe_latent_size is not supported (the release's is 0)")
        if prm.get("tie_word_embeddings"):
            raise S.ConvertError("config.json: tied embeddings are not supported")
        self.n_embd = int(prm["hidden_size"])
        self.n_layers = int(prm["num_hidden_layers"])
        self.n_head = int(prm["num_attention_heads"])
        self.head_dim = int(prm["head_dim"])
        self.n_head_kv = int(prm["num_key_value_heads"])
        if self.n_head * self.head_dim != self.n_embd or self.n_head % self.n_head_kv:
            raise S.ConvertError("config.json: the heads and the head dim do not fill the width")
        self.q_rows = self.n_head * self.head_dim
        self.kv_rows = self.n_head_kv * self.head_dim
        self.window = int(prm.get("local_attention_window", prm.get("sliding_window", 0)))
        self.every = int(prm.get("global_attention_every_n_layers", 0))
        if self.window <= 0 or self.every <= 0:
            raise S.ConvertError("config.json: the sliding window and the global-every-n are expected")
        self.dense_blocks = int(prm.get("num_dense_blocks", 0))
        self.first_dense_ff = int(prm["first_dense_intermediate_size"])
        self.moe_ff = int(prm["moe_intermediate_size"])
        self.shared_ff = int(prm["shared_intermediate_size"])
        self.n_expert = int(prm["num_experts"])
        self.n_used = int(prm["num_experts_per_tok"])
        self.routed_scale = float(prm["moe_routed_scaling_factor"])
        self.vocab = int(prm["vocab_size"])
        self.rope_theta = float(prm["rope_theta"])
        self.rms_eps = float(prm["rms_norm_eps"])
        self.context = int(prm["max_position_embeddings"])
        self.global_scale = prm.get("global_attention_scale")
        if self.global_scale is not None and not float(self.global_scale) > 0:
            raise S.ConvertError("config.json: global_attention_scale is null or positive")
        if self.n_used > self.n_expert:
            raise S.ConvertError("config.json: more experts per token than experts")


class Plan:
    """The gguf section: (name, type, shape [rows, cols] or [n], byte producer, how)."""

    def __init__(self, ck: C.Checkpoint, g: Geometry):
        self.ck, self.g = ck, g
        self.items: list[tuple[str, str, list[int], Callable[[], bytes] | tuple, str]] = []
        H = g.n_embd
        for i in range(g.n_layers):
            p, b = f"layers.{i}.", f"blk.{i}."
            a = p + "attention."
            self.bf16(b + "attn_qkv", a + "wqkv.weight", [g.q_rows + 2 * g.kv_rows, H])
            self.bf16(b + "attn_out", a + "wo.weight", [H, g.q_rows])
            self.f32(b + "q_norm", a + "q_norm.weight", [g.head_dim])
            self.f32(b + "k_norm", a + "k_norm.weight", [g.head_dim])
            self.f32(b + "attn_norm", p + "attention_norm.weight", [H])
            self.f32(b + "post_attn_norm", p + "post_attention_norm.weight", [H])
            self.f32(b + "attn_gate", p + "post_attention_residual.scale", [H])
            self.f32(b + "ffn_norm", p + "ffn_norm.weight", [H])
            self.f32(b + "post_ffn_norm", p + "post_ffn_norm.weight", [H])
            self.f32(b + "ffn_gate", p + "post_ffn_residual.scale", [H])
            if i < g.dense_blocks:
                self.bf16(b + "ffn_up", p + "feed_forward.up.weight", [g.first_dense_ff, H])
                self.bf16(b + "ffn_down", p + "feed_forward.down.weight", [H, g.first_dense_ff])
            else:
                self.bf16_t(b + "router", p + "feed_forward.gate_kernel", g.n_expert, H)
                self.f32(b + "router_bias", p + "feed_forward.router_bias", [g.n_expert])
                self.bf16_t(b + "shexp_up", p + "feed_forward.shared_up_proj", g.shared_ff, H)
                self.bf16_t(b + "shexp_down", p + "feed_forward.shared_down_proj", H, g.shared_ff)
                self.f32(b + "shexp_norm", p + "feed_forward.shared_expert_output_norm.scale", [H])
                self.f32(b + "expert_norm", p + "feed_forward.expert_output_norm.scale", [g.n_expert, H])
        # the embedding and the head stream in row ranges: neither is held as one array
        self.emb("token_embd", "tok_embeddings.weight", [g.vocab, H], 4)
        self.emb("output", "output.weight", [g.vocab, H], 2)
        self.f32("output_norm", "norm.weight", [H])

    # ---- producers
    def add(self, name, type_name, shape, fn: Callable[[], bytes] | tuple, how):
        self.items.append((name, type_name, shape, fn, how))

    def f32(self, name, src, shape):
        self.ck.need(src, "F32", shape)
        self.add(name, "F32", shape, lambda s=src: self.ck.values(s).astype(np.float32).tobytes(), "f32")

    def bf16(self, name, src, shape):
        self.ck.need(src, "BF16", shape)
        self.add(name, "BF16", shape, lambda s=src: self.ck.raw(s).tobytes(), "bf16")

    def bf16_t(self, name, src, rows, cols):
        """A [cols, rows] tensor stored [rows, cols]: the router and the shared expert's arrive [in, out]."""
        self.ck.need(src, "BF16", [cols, rows])

        def fn(s=src):
            return np.ascontiguousarray(self.ck.raw(s).view("<u2").reshape([cols, rows]).T).tobytes()
        self.add(name, "BF16", [rows, cols], fn, "bf16_t")

    def emb(self, name, src, shape, esize):
        """A [vocab, width] tensor streamed in row ranges, its bytes as stored."""
        rows, cols = shape
        wp, woff, dt, dshape, _ = self.ck.t[src]
        if dt not in ("BF16", "F32") or list(dshape) != shape or esize != (4 if dt == "F32" else 2):
            raise S.ConvertError(f"{src}: {dt} {dshape}, expected a BF16 or F32 [{rows}, {cols}]")
        self.add(name, "F32" if dt == "F32" else "BF16", shape,
                 (wp, woff, rows, cols, esize, shape), "emb_stream")

    @staticmethod
    def type_bytes(type_name, shape):
        n = int(np.prod(shape))
        return {"F32": 4 * n, "BF16": 2 * n}[type_name]

    def emb_jobs(self, spec):
        wp, woff, rows, cols, esize, _ = spec
        row_bytes = cols * esize
        for r0 in range(0, rows, EMB_ROWS_PER_JOB):
            r1 = min(rows, r0 + EMB_ROWS_PER_JOB)
            yield ("emb", wp, woff + r0 * row_bytes, (r1 - r0) * row_bytes)


def _job(args):
    kind = args[0]
    if kind == "experts":
        out = []
        for label, spec in args[1]:
            for (wp, woff), (sp, soff), rows, cols in spec:
                codes = np.frombuffer(_pread(wp, woff, rows * cols // 2), np.uint8).reshape(rows, cols // 2)
                scales = np.frombuffer(_pread(sp, soff, rows * cols // 32), np.uint8).reshape(rows, cols // 32)
                if (scales == 255).any():
                    return f"{label}: an E8M0 scale is NaN (0xFF)"
                out.append(mxfp4_rows(codes, scales).tobytes())
        return b"".join(out)
    if kind == "emb":
        return _pread(args[1], args[2], args[3])
    return f"unknown job {kind}"


class Experts:
    """The `experts` section: per MoE layer n_expert blobs of [up | down] in ggml MXFP4."""

    def __init__(self, ck: C.Checkpoint, g: Geometry):
        self.ck, self.g = ck, g
        self.up_row = g.n_embd // 32 * 17    # up: [moe_ff rows, n_embd cols]
        self.d_row = g.moe_ff // 32 * 17     # down: [n_embd rows, moe_ff cols]
        self.blob_bytes = g.moe_ff * self.up_row + g.n_embd * self.d_row
        self.prefixes = [f"layers.{i}." for i in range(g.dense_blocks, g.n_layers)]
        self.layers = []
        off = 0
        for li, p in enumerate(self.prefixes):
            ck.need(f"{p}feed_forward.up_proj", "U8", [g.n_expert, g.moe_ff, g.n_embd // 2])
            ck.need(f"{p}feed_forward.up_proj_scale", "U8", [g.n_expert, g.moe_ff, g.n_embd // 32])
            ck.need(f"{p}feed_forward.down_proj", "U8", [g.n_expert, g.n_embd, g.moe_ff // 2])
            ck.need(f"{p}feed_forward.down_proj_scale", "U8", [g.n_expert, g.n_embd, g.moe_ff // 32])
            self.layers.append((li, off, self.blob_bytes))
            off += self.blob_bytes * g.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.g.n_expert}, total {self.total}; "
                f"blob [up | down], no gate)\n")
        return (head + "".join(f"{li} {MXFP4} {MXFP4} {o} {b}\n" for li, o, b in self.layers)).encode()

    def jobs(self):
        g = self.g
        for p in self.prefixes:
            for e0 in range(0, g.n_expert, EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(g.n_expert, e0 + EXPERTS_PER_JOB)):
                    spec = []
                    for role, rows, cols in (("up", g.moe_ff, g.n_embd), ("down", g.n_embd, g.moe_ff)):
                        base = f"{p}feed_forward.{role}_proj"
                        wp, woff0, _, _, _ = self.ck.t[base]
                        sp, soff0, _, _, _ = self.ck.t[base + "_scale"]
                        # one [n_expert, rows, cols/2] tensor per layer: expert e lives at its own offset inside it
                        wstep, sstep = rows * cols // 2, rows * cols // 32
                        spec.append(((wp, woff0 + e * wstep), (sp, soff0 + e * sstep), rows, cols))
                    batch.append((f"{p}expert {e}", spec))
                yield ("experts", batch)


def _byte_spelling():
    """GPT-2's byte alphabet: a printable byte stands for itself, the others for U+0100 upward in byte order."""
    out, nxt = {}, 256
    for b in range(256):
        plain = 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255
        out[b] = chr(b) if plain else chr(nxt)
        if not plain:
            nxt += 1
    return out


def tokenizer_kv(ck: C.Checkpoint) -> dict:
    """The checkpoint's SentencePiece-style BPE (normalizer: space -> U+2581, byte fallback) as the engine's BPE
    tables: a token's bytes are its text with U+2581 as a space, spelled in GPT-2's byte alphabet; a byte-fallback
    token keeps its <0xNN> text and type 6 (the engine reads it as that byte)."""
    import re

    d = ck.dir
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE" or not model.get("byte_fallback"):
        raise S.ConvertError("tokenizer.json: not a BPE model with byte fallback")
    norm = tj.get("normalizer") or {}
    if norm.get("type") != "Replace" or norm.get("pattern", {}).get("String") != " " or norm.get("content") != "▁":
        raise S.ConvertError("tokenizer.json: the normalizer is not the space -> U+2581 replace")
    pre = tj.get("pre_tokenizer") or {}
    if pre and not (pre.get("type") == "Split" and pre.get("pattern", {}).get("String") == " "):
        raise S.ConvertError("tokenizer.json: a pre-tokenizer other than the split on spaces")
    n_vocab = int(ck.text["vocab_size"])
    spell = _byte_spelling()
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    tokens, types, raw_of = [], [], {}
    seen = {}
    for i in range(n_vocab):
        if i in added:
            tokens.append(added[i]["content"])
            types.append(C.CONTROL if added[i].get("special") else C.USER_DEFINED)
            continue
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
            continue
        t = rev[i]
        m = re.fullmatch(r"<0x([0-9A-F]{2})>", t)
        raw = bytes([int(m.group(1), 16)]) if m else t.replace("▁", " ").encode("utf-8")
        s = "".join(spell[b] for b in raw)
        if not m:
            if s in seen:
                raise S.ConvertError(f"tokenizer.json: tokens {seen[s]} and {i} have the same bytes")
            seen[s] = i
        raw_of[t] = s
        tokens.append(t if m else s)   # a byte-fallback token keeps its <0xNN> text
        types.append(6 if m else C.NORMAL)
    merges = []
    for mg in model["merges"]:
        a, b = mg if isinstance(mg, list) else mg.split(" ")
        if a not in raw_of or b not in raw_of or (a + b) not in raw_of:
            raise S.ConvertError(f"tokenizer.json: merge {a!r} {b!r} outside the vocabulary")
        merges.append(raw_of[a] + " " + raw_of[b])

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return tokens.index(v) if v in tokens[:1024] else None

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": ARCH, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    for k, key in (("eos", "eos_token"), ("padding", "pad_token"), ("bos", "bos_token")):
        v = token_id(key)
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = False   # the chat template writes <bos>
    tpl = d / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if template:
        kv["tokenizer.chat_template"] = template
    return kv


def model_kv(ck: C.Checkpoint, g: Geometry, name: str) -> dict:
    gen = json.loads((ck.dir / "generation_config.json").read_text(encoding="utf-8")) \
        if (ck.dir / "generation_config.json").is_file() else {}
    A = ARCH + "."
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name,
          "general.license": "Amazon Ergo Open-Weights License",
          "general.sampling.temp": C.f32(gen.get("temperature", 1.0)),
          "general.sampling.top_p": C.f32(gen.get("top_p", 0.99)),
          "general.sampling.min_p": C.f32(0.005)}
    kv.update({
        A + "block_count": g.n_layers,
        A + "embedding_length": g.n_embd,
        A + "context_length": g.context,
        A + "attention.head_count": g.n_head,
        A + "attention.head_count_kv": g.n_head_kv,
        A + "attention.key_length": g.head_dim,
        A + "attention.sliding_window": g.window,
        A + "attention.global_every_n_layers": g.every,
        A + "attention.layer_types": "".join("G" if (i + 1) % g.every == 0 else "L" for i in range(g.n_layers)),
        A + "attention.layer_norm_rms_epsilon": C.f32(g.rms_eps),
        A + "rope.freq_base": C.f32(g.rope_theta),
        A + "dense_blocks": g.dense_blocks,
        A + "feed_forward_length": g.first_dense_ff,
        A + "expert_count": g.n_expert,
        A + "expert_used_count": g.n_used,
        A + "expert_shared_count": 1,
        A + "expert_feed_forward_length": g.moe_ff,
        A + "expert_shared_feed_forward_length": g.shared_ff,
        A + "expert_weights_scale": C.f32(g.routed_scale),
        A + "expert_layer_count": g.n_layers - g.dense_blocks,
        "general.file_type": MXFP4,
        "general.quantization_version": 2,
    })
    if g.global_scale is not None:
        kv[A + "attention.global_scale"] = C.f32(float(g.global_scale))
    kv.update(tokenizer_kv(ck))
    return kv


def build(a, Job, fingerprint, die: Callable[..., NoReturn]) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = C.Checkpoint(a.checkpoint)
        g = Geometry(ck.text)
        plan = Plan(ck, g)
        experts = Experts(ck, g)
        name = a.name or "Amazon Ergo MXFP4"
        kv = model_kv(ck, g, name)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                for blob in S.bounded_imap(pool, _job, experts.jobs(), 8):
                    if isinstance(blob, str):
                        raise S.ConvertError(blob)
                    yield blob
            job.chunks("experts", expert_chunks())
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, tens = [], {}
            for name_, type_name, shape, fn, how in plan.items:
                nbytes = Plan.type_bytes(type_name, shape)
                if isinstance(fn, tuple):
                    if how != "emb_stream":
                        raise S.ConvertError(f"{name_}: unknown stream kind {how!r}")

                    def emb_chunks(spec=fn, label=name_):
                        for blob in S.bounded_imap(pool, _job, plan.emb_jobs(spec), 8):
                            if isinstance(blob, str):
                                raise S.ConvertError(f"{label}: {blob}")
                            yield blob
                    parts.append(Stream(nbytes, emb_chunks()))
                else:
                    data = fn()
                    if len(data) != nbytes:
                        raise S.ConvertError(f"{name_}: {len(data)} bytes, expected {nbytes}")
                    parts.append(data)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for (name_, type_name, shape, _, how), off in zip(plan.items, offs, strict=True):
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": list(reversed(shape)),
                               "bytes": Plan.type_bytes(type_name, shape), "offset": off, "how": how}
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Amazon Ergo Open-Weights License"},
                "params": ck.text,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "tokenizer_sha256": hashlib.sha256((ck.dir / "tokenizer.json").read_bytes()).hexdigest(),
                    "experts_mxfp4": "up / down E2M1 nibbles + UE8M0 scales repacked bit-exact to ggml MXFP4 (type 39)",
                    "trunk": "BF16 and F32 as stored, no rounding",
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            with contextlib.suppress(OSError):
                w.f.close()
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
