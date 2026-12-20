# Hopper baseline telemetry

The numbers a `90a` build is measured against, and the way they are taken. Run them on the target machine before
changing anything on it: every later phase compares against this baseline. Every figure is recorded with the power
limit the card was held at and the expert placement it ran with, cold first run, as [building](building.md) and
[CONTRIBUTING](../CONTRIBUTING.md) require of any performance number.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90a \
  -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-vision
```

## What to record

`bin/basalt-bench --model PACK -t conv,struct,prose -p 16384 -o json` (the fixtures in that order: draft state
carries across them) gives, per fixture and in the JSON:

- **Prefill TTFT and read rate** — the prefill row's tokens, milliseconds and rate; the engine's `--decode-timing`
  splits the first token by phase on the serve path.
- **Decode tok/s** — the table's `t/s` column per fixture.
- **Expert VRAM hit-rate** — `hit_pct` per row (hits over lookups), with the tier placement it ran at.
- **Drafter acceptance** — `acceptance_pct` and `tokens_per_pass` per row.

`bin/basalt-bench --hardware` measures the machine's CPU, RAM read speed and, per GPU, the PCIe link (generation and
width) and the pinned host-to-device copy speed, before the engine starts: that is the PCIe H2D utilization figure's
denominator.

## Compressed KV for the expert tier

Set `"kv"` in `basalt_config.json` to one of the model's compressed values - `int8` or `nvfp4` for the Flash-Next
and Qwen4 shapes (`/v1/models` lists each model's accepted values; the serve path passes the key through as `--kv`).
A position then costs about half of `fp16`'s VRAM as `int8`, and `nvfp4` about half of `int8`'s.  The KV pool is
elastic, so what the compressed storage frees goes to the expert cache's slots: every gigabyte saved from the KV
cache is room for more resident MoE experts, and resident-expert hit-rate dominates single-GPU offload speed.

Check the trade before keeping it:

```sh
bin/basalt --model PACK --serve --kv int8 --max-context CTX --gpu-plan
```

answers for every `--kv` value with the largest context that starts and the experts each card holds - compressed
KV buys expert residency with context headroom and a measured accuracy cost (the model guides' memory sections).
Then record the effect as above: `hit_pct` per row against the `fp16` baseline, and the cold fetches' share of the
PCIe link in the nsys trace.

## Overlap and stalls

The engine's NVTX ranges are on by default (`BASALT_NVTX`; the toolkit's nvtx3 headers):

```sh
nsys profile -t cuda,nvtx -o hopper-nsys \
  bin/basalt-bench --model PACK -t conv,struct,prose -p 16384
```

The trace shows whether the cold experts' host-to-device copies (the tier's copy stream) overlap the resident
experts' compute or serialise behind it, and how much of the link the copies hold.

```sh
ncu --set full --launch-skip 400 --launch-count 40 -o hopper-ncu \
  bin/basalt-bench --model PACK -t conv -p 16384
```

The warp-state and scheduler sections give the stall breakdown: **Long Scoreboard** (waiting on a memory result)
against **Barrier** (waiting on a sync) says whether the resident-expert kernels are memory-bound or sync-bound on
this card, which is what the async-streaming and tensor-core phases act on.

## Where the figures land

The bench's own row files (`--community` writes `docs/community/runs/MODEL/ID.json`) and its JSON stdout are the
durable record; a phase's commit carries its ABBA comparison against this baseline with both revisions named.