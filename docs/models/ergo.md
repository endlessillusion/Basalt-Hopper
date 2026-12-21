# Amazon Ergo

Amazon's **Ergo** ([Hugging Face](https://huggingface.co/Amazon-FMR/Ergo), under the Amazon Ergo Open-Weights
License: see the checkpoint's `LICENSE.md` for its terms): 1.1T parameters, 55B active a token, text, a 1M-token
context. The release is an MXFP4 quantization of Amazon's `Ergo-bf16` checkpoint - the trunk is the BF16 that repo
stores, the routed experts the packed MXFP4 (Amazon also ships `Ergo-mxfp8` and `Ergo-bf16` repos). The converter
and the pack build are here; the engine - the hybrid attention and the MoE with the shared expert - is being
written against this pack. What it supports next to the others: [models](index.md).

## Pack

No Basalt pack is published yet; build it from the release (65 `model-NNNNN-of-000065.safetensors` shards,
~583 GiB, beside `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and
`chat_template.jinja`):

```sh
hf download Amazon-FMR/Ergo --local-dir ./Ergo
python3 tools/convert/convert.py \
  --checkpoint ./Ergo \
  --out models/Ergo-1.1T-A55B-MXFP4.basalt \
  --workers 16
```

The trunk is stored as the release stores it - the pack rounds nothing:

- Routed experts: MXFP4 as released (E2M1 nibbles and UE8M0 scales, packed bit-exact into the pack's MXFP4), each
  expert one blob of its up rows and its down rows (no gate).
- Attention (`wqkv`, `wo`), the dense MLP and the shared expert: BF16 as stored. The router and the shared
  expert's projections arrive `[in, out]` - the release's own layout, which vLLM transposes on load - and are
  stored `[out, in]`.
- Norms, QK norms, the two residual gates' scales, the router bias and the expert output norms: F32.
- The token embedding (F32) and the head (BF16) stream in row ranges, so the converter holds no multi-gigabyte
  array.
- The tokenizer (the U+2581 BPE with byte fallback) and the model's settings come from `tokenizer.json`,
  `tokenizer_config.json`, `generation_config.json` and `config.json`.

## Architecture

The `ergo` architecture, as the release's `config.json` and the vLLM and transformers references lay it out:

- 64 layers. Attention is hybrid: every 4th layer (`(i + 1) % 4 == 0`) attends to the whole context with no
  position embeddings; the other 48 attend to the last 512 tokens with RoPE (theta 1,000,000). 64 query heads over
  8 KV heads of 128 each, QK norms, and a gated residual: the post-attention and post-FFN residual scales gate
  each branch before it joins the stream.
- Layer 0 is a dense MLP (32,768); the other 63 are MoE: 256 routed experts, top-8 with the release's sqrt(8)
  routed scaling, a shared expert (8,192) that every token goes through on top, and a per-expert output RMS norm.
- Four norms per layer (pre- and post-attention, pre- and post-FFN), the final norm, the 262,144 × 8,192 embedding
  and the head. Sampling: the release's recommended temperature 1.0 and top_p 0.99 (the pack sets them); min_p
  0.005.

## Prompt and decode

The engine is being written against this pack; what it reads is the GGUF-style tensor table in `gguf` (the router
and the shared expert's stored `[out, in]`, the rest as the release stores it), the experts as one MXFP4 blob per
expert in `experts` with the `experts.layout` lines, and the embedding and the head streamed. The session will
implement the hybrid attention's two layer kinds, the gated residual and the MoE with its shared expert; the
release ships no drafter, so there is nothing to draft with.

## Memory

The trunk (attention, the dense MLP, the shared experts, the norms, the head) sits on the main card; the embedding
stays in RAM; the routed experts live in RAM with as many copies a layer as the card's free memory takes. The
experts are the bulk of the ~583 GiB release, so one card plus a host with plenty of memory is the whole story -
the fork's single-card design. The caches: the 48 sliding-window layers keep 512 positions each; the 16 global
layers grow with the context. `--kv` will take `fp16` (the caches as stored) or `fp8` (unit-scale E4M3); the flag
lands with the engine.

## Precision

The routed experts are the release's own bits (MXFP4, the format they were trained in); the trunk is the release's
BF16 stored as it arrives - the pack rounds nothing. Quality measurements against the vLLM reference land with the
first pack - the method is the [quality suite](../precision/quality-suite.md).
