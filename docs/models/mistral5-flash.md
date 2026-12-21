# Mistral 5 Flash

Mistral's **Mistral 5 Flash Preview** (the NemoChonk family: [Hugging Face](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 422.1B parameters, 24.1B active a token, text and images, a 1M-token context. Runs with the same command as
any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). The [Nano](mistral5.md) is
the same architecture at 95B-A7B; this guide covers what Flash adds and changes.

## Pack

No Basalt pack is published yet; build it from Mistral's consolidated release (`consolidated-*.safetensors`,
`params.json`, `tekken.json` - the ~241 GiB `mistral-5-flash-mxfp4` directory):

```sh
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir ./NemoChonk-Flash-422B-A24B-Preview
python3 tools/convert/convert.py \
  --checkpoint ./NemoChonk-Flash-422B-A24B-Preview \
  --out models/Mistral-5-Flash-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The release stores its trunk in BF16 - only the packed MXFP4 routed
experts are quantized, and no `qscale_weight` tensors ship - so the converter rounds the trunk's projections to
MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16 (the treatment the Nano's
DeltaProduct projections and output head already get), and packs the experts bit-exact as released.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each
  expert one blob of its up rows and its down rows (no gate).
- Trunk projections (attention, shared experts, dense MLPs, the indexer's queries, the MTP input projection, the
  DeltaProduct projections and the output head): MXFP8 with the computed scales, one rounding from the release's
  BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding
  and the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken, n4-v6) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`), as the Nano's - with Flash's dimensions and the
release's two deltas:

- **Sublayers:** 92 in the release's pattern: 40 DeltaProduct mixers, 12 sparse attention layers, 36 expert layers
  (each run right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** 40 heads of 128 query/key and 64 value values, three Householder steps a token, a 4-tap causal
  convolution in front, a gated group norm behind. Its decay - the exponential of a softplus - is clamped at -20
  (the release's safe gate; the Nano's is unbounded). Its state is the cache: its size does not grow with the
  context.
- **Sparse attention:** 32 query heads of 256 over one key and value row a position, no rotary positions. An indexer
  (8 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10, in a latent of 1,536 values (the Nano's is 768): the input
  projected down, each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and
  projected back up, beside a shared expert. The release's router correction bias enters the **logits** (the Nano's
  enters the scores); the weights stay the unbiased scores of the chosen.
- **Residual:** three streams, as the Nano's (a stream forgets at most a tenth a sublayer).
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: one attention and expert layer of its own with its own indexer, the same
  head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of
  patches merged to one row and projected to the model's width. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

The same code path as the Nano's: reads longer than 320 rows with off-card experts run in chunks of up to 16,384
rows, the rest as windows of up to 16 rows; the MXFP8 projections are W8A8 products on the FP8 tensor cores, the
experts run grouped by expert against their MXFP4 bytes, and the DeltaProduct state is kept as the rows go.

## Memory

The projections, the head and the caches sit on the main card; the embedding stays in RAM; the routed experts live
in RAM with as many copies a layer as the card's free memory takes. This is the model the fork's single-card story
is built for: on one Hopper card the trunk, the shared expert and the caches sit beside as deep a copy cache of the
routed experts as the card's free memory takes, and the rest of the 512-a-layer pool streams from host RAM through
the pinned, NUMA-bound staging. `--kv fp8` (default) or `int8` keeps each position's cells small so the copy cache
stays deep; the [Hopper baseline's compressed-KV note](hopper-baseline.md) is the runbook for sizing it.

- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer (the MTP block's
  too) keeps one FP8 row of 528 bytes and one indexer row of 132 bytes a position, as the Nano's.
- **Reasoning effort:** `low`, `high` (default) and `max` per request; the release's recommended sampling is
  temperature 1.0, top_p 1.0, min_p 0.005 (the pack sets the first two).

## Precision

The routed experts are the release's own bits (MXFP4, the format they were trained in); the trunk's one MXFP8
rounding is the pack's. Quality measurements against the vLLM reference land with the first pack - the method is
the [quality suite](../precision/quality-suite.md).
