# Phased Development Plan: Basalt-Hopper (sm_90a)

## Phase 1: Baseline Build & Profiling Harness
1. Change target architecture to sm_90a:
In CMakeLists.txt, add 90a (note the a suffix—sm_90a is required by nvcc to emit Hopper-exclusive instructions like wgmma and TMA):
```Bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90a \
  -DBASALT_MODELS=all
```

2. Audit Basalt-Ada for architecture guards:
Grep for __CUDA_ARCH__ == 890 or sm_89 checks in the CUDA headers and route >= 900 cleanly to the existing Ada FP8/dequant fallback paths first so you have a working baseline binary.

3. Establish baseline telemetry:
Run bin/basalt-bench and profile with nsys (for PCIe H2D copy overlaps) and ncu (for kernel stall reasons: Long Scoreboard vs. Barrier). Record:
 - Baseline prefill TTFT and decode tok/s
 - Expert VRAM hit-rate (%) and PCIe H2D utilization (GB/s)
 - Speculative drafter acceptance rate (acc=)

## Phase 2: Async Expert Streaming & Overlap
This is the highest-ROI optimization for running 594B–1.1T models from system RAM.

1. Double-buffered Pinned Host-to-Device (H2D) Staging:
Ensure Basalt's cold-expert fetch pool allocates pinned (cudaHostAlloc) system RAM buffers matched to your NUMA node (your H200 NVL's closest CPU socket).

2. Overlap Cold Fetches with Resident Expert Compute:
 - When the MoE router selects top-$K$ experts for a layer, partition the selected list into Resident (in HBM3e) and Offloaded (in System RAM).
 - Issue `cudaMemcpyAsync` on a dedicated transfer stream for the offloaded experts immediately, while the compute stream begins executing the resident experts.

3. Hardware-managed TMA (Tensor Memory Accelerator) & Async Barriers:
Swap global-to-shared memory loads inside the resident expert kernels to Hopper's `cp.async.bulk.tensor` (TMA) paired with mbarrier transactions. This frees up warp schedulers and registers so the GPU stays saturated while waiting on the PCIe bus.

## Phase 3: Hopper Tensor Core Kernels (`wgmma` + Dequant)
1. Target the Fused Dequant + GEMM Hotspot:
Because Hopper lacks native hardware FP4 Tensor Cores, 4-bit `.basalt` expert packs (NVFP4/STQ) must be dequantized on the fly.
 - Implement a Warpgroup MMA (`wgmma.mma_async`) path operating on 128-thread warpgroups (4 warps) targeting FP8 (`e4m3`) or BF16 accumulation.
 - For Inkling-2-Small and Mistral 5 Flash, your 141 GB H200 NVL has headroom to run FP8/MXFP8 packs natively without dequantization overhead, directly tapping Hopper's FP8 Tensor Core ceiling.

2. Multi-Token Verification Batching:
Basalt's built-in speculative drafters (DFlash 2 / MTP) verify a window of candidate tokens in a single pass. This converts a memory-bound single-token decode step ($M=1$) into a small-batch matrix multiply ($M=4\text{ to }16$), where Hopper's `wgmma` instructions shine.

## Phase 4: Attention & KV Cache Optimization
1. Long-Context KV Streaming & FlashAttention-3:
Integrate TMA + `wgmma` + warp specialization (producer/consumer warpgroups) into the attention kernel to cut latency on 32K–128K context evaluation prompts.

2. Use `--kv int8` or `--kv nvfp4`:
Enable compressed KV cache in your `basalt_config.json` to reclaim VRAM specifically for your hot expert tier—every 1 GB saved from KV cache gives you room for more resident MoE experts, directly boosting the VRAM hit rate.

## How to Approach the Kernel Work Pragmatically
You do not need to write custom PTX assembly from scratch for every operator:
 - Use CUTLASS 3.x / CuTe (cute::SM90_...): Hopper wgmma and TMA primitives are exposed cleanly via CuTe templates in modern CUDA/CUTLASS headers. Replacing one grouped-GEMM or dequant-GEMM template inside Basalt gives you most of the hardware speedup with maintainable C++ code.
 - Let --max-context protect VRAM: During rapid model shootouts, cap --max-context to 8192 or 16384. On a 1.1T model like Ergo, every gigabyte you give to KV cache is a gigabyte stolen from resident experts—and resident expert hit-rate dominates single-GPU offload speed.
