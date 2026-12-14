# UltraEP

[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.04101)
[![Blog](https://img.shields.io/badge/Blog-Technical%20Report-0A84FF)](https://dots-infra.github.io/UltraEP)
[![Version](https://img.shields.io/badge/Version-v1.1.0-blue)](CHANGELOG.md)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

UltraEP is a lightweight yet high-performance expert load balancing library for large-scale MoE training and inference. In expert parallelism (EP), load imbalance across GPUs creates a significant gap between ideal (perfect balancing) and achievable throughput. Instead of relying on stale load history, UltraEP rebalances on the **exact** post-gating load in **real time**: it replicates hot experts and reroutes tokens within every layer of every microbatch, to achieve **near-optimal** end-to-end performance.

UltraEP is a production-ready, full-stack solution built on the following principles:

- **Self-contained codebase.** As an independent Python/CUDA runtime, UltraEP is decoupled from token dispatcher (e.g., DeepEP) or grouped GEMM. Integrating it into a training or inference framework takes only a few hundred lines.
- **Topology-aware replication.** Confining expert replication to the scale-up fabric, UltraEP adapts to available NVLink domain size automatically. When the NVLink domain is smaller than the EP group, the achievable imbalance floor sits slightly above the ideal 1.0.
- **Efficient, GPU-native kernels.** Highly optimized GPU-resident kernels for balancing plan solving and expert communication. Exposed overhead is under 300 µs at large-scale EP, typically 1%–2% of end-to-end step time.
- **Broad compatibility.** Supports DP/PP/VPP, activation checkpointing, low precision, and CUDA graph.
- **Memory-efficient.** Cross-layer reuse of replica weight/gradient buffers minimizes additional VRAM usage, with no dynamic allocation at runtime.

For more design and evaluation details, see our [paper](https://arxiv.org/abs/2606.04101) and [technical report](https://dots-infra.github.io/UltraEP).

## News

- [2026/12/13] [v1.1.0](CHANGELOG.md) introduces caller-managed placement and removes the NVSHMEM dependency.
- [2026/07/15] ✨ Released UltraEP v1.0.0, which has been deployed in our production MoE training.

## End-to-End Integration & Performance

We provide a fork of [Megatron-LM](https://github.com/Dots-Infra/Megatron-LM-UltraEP) as a reference integration of UltraEP. For a quick start, the [Megatron-LM Training with UltraEP](examples/README.md) guide includes an **8×Hopper runnable demo** with reproducible balancing gains under real training load, plus a Qwen3-235B recipe.

<p align="center"><img src="docs/assets/images/blog-eval_highlights.webp" alt="UltraEP evaluation highlights" width="90%"></p>

We display the overall performance on representative MoE models. Training uses EP64 (scaled by DP/PP); serving prefill uses EP40/EP64. UltraEP shows significant improvements and stays close to the force-balanced ceiling. Check our [paper](https://arxiv.org/abs/2606.04101) for detailed evaluation results.

## Installation

The requirements are:

- NVIDIA GPUs with SM90 or SM100
- Python >= 3.10 and PyTorch >= 2.9
- Compiler with C++17 support
- CUDA Toolkit:
    - CUDA 12.3 or higher for SM90
    - CUDA 12.9 or higher for SM100
- NVLink/P2P access among the GPUs within each NVLink domain

Then build and install. The builder can auto-detect CUDA compute capability; if failed, explicitly set `TORCH_CUDA_ARCH_LIST` to `9.0` (SM90) or `10.0` (SM100).

```bash
python setup.py install
```

You're all set! Simply import `ultra_ep` in your Python project and get started.

## Interface

The training or inference framework owns each layer's expert weights and manages the lifetime of each [`Placement`](ultra_ep/manager.py). It shares one UltraEP `Manager` across layers with the same EP group and expert layout. The manager provides reusable replica buffers and handles communication between GPUs.

UltraEP's four main runtime APIs span the control plane (expert placement and token routing) and the data plane (weight and gradient transfers).

| Runtime API | Plane | What it does |
| --- | --- | --- |
| `solve_placement` | Control | Plans where to replicate busy experts and how to split their tokens across GPUs. |
| `reroute` | Control | For each token–expert pair, routes the token to either the original expert or one of its replicas, preserving the routing probability. |
| `weight_sync` | Data | Transfers each original expert's weights to the replica slots on the GPUs specified by the placement. |
| `grad_reduce` (training only) | Data | Reads replica gradients from peer GPUs and sums them into the original expert's gradients. |

### 1. Initialization

```python
manager = ultra_ep.Manager(
    group=ep_group,
    num_local_master_experts=num_experts // ep_size,  # original experts per rank
    num_local_redundant_experts=R,  # replica slots per rank
    expert_fc1_numel=fc1_numel,
    expert_fc2_numel=fc2_numel,
    weight_data_dtype=torch.bfloat16,
    is_train=training,  # Set to False for inference to skip gradient buffers.
)

# Once per layer, after the framework has finalized parameter storage.
weight_ptrs = manager.make_weight_ptrs(fc1_weights, fc2_weights)
if training:
    grad_ptrs = manager.make_grad_ptrs(fc1_grads, fc2_grads)
```

Use the manager's shared buffers for replicas. For quantized weights such as FP8, configure the scale dtype and sizes, then pass the scale pointers to `weight_sync`.

### 2. Forward

```python
probs, routing_map = router(hidden_states)
placement = manager.solve_placement(routing_map)

# Overlap weight transfers with rerouting.
ready = manager.weight_sync(placement, *weight_ptrs, async_finish=True)
probs, routing_map = manager.reroute(placement, probs, routing_map)
ready.current_stream_wait()
# dispatch -> grouped expert GEMM -> combine
```

For top-k IDs, use `solve_placement_sparse` and `reroute_sparse` (in place).

### 3. Backward (training only)

Backward uses the forward placement to restore replica weights and return gradients to the correct experts. For each forward pass, retain the `Placement` object or save just `maps = placement.maps`. This tuple of CUDA tensors holds the mappings between experts and physical slots and the instance counts. If you saved only the maps, reconstruct `placement = ultra_ep.Placement(*maps)`.

1. If the shared replica slots have been overwritten, call `manager.weight_sync(placement, *weight_ptrs)` before computing input gradients.
2. Once the expert weight gradients are ready, call `manager.grad_reduce(placement, *grad_ptrs)` for every microbatch. It sums gradients from peer GPUs into the original experts' gradients and clears the replica gradient buffers it read.

## Tests

UltraEP provides two test entrypoints. `test_solving.py` runs a single-GPU placement/reroute solving with synthesized Zipf-distributed expert loads at target rank-level imbalance ratios (max/mean). `test_e2e.py` runs the distributed runtime path and further evaluates communication kernels for latency and bitwise correctness.

```bash
# Single-GPU placement/reroute simulation
python tests/test_solving.py

# Distributed runtime test
# Adjust the settings to match your cluster configuration
torchrun --nproc_per_node $GPUS_PER_NODE --nnodes $NNODES --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR --master_port $MASTER_PORT \
    tests/test_e2e.py --num-experts 256
```

The table below reports one EP64, 256-expert `test_e2e.py` run (4 original experts + 2 replica slots per rank, topk = 8, tokens/rank = 8k, bf16 weights, 42 SMs for grad-reduce). The 1.01 final imbalance corresponds to the default balancing tolerance (`ULTRA_EP_QUOTA_ORACLE_EPS=0.01`):

| Initial imbalance (max/mean) | **1.51** | **2.01** | **3.03** |
| :--- | :---: | :---: | :---: |
| Final imbalance (max/mean) | 1.01 | 1.01 | 1.01 |
| `solve_placement` | 0.067 ms | 0.072 ms | 0.078 ms |
| `reroute` | 0.039 ms | 0.037 ms | 0.036 ms |
| `weight_sync` (direct, no relay) | 0.214 ms | 0.265 ms | 0.317 ms |
| Critical-path bandwidth | 706 GB/s | 712 GB/s | 715 GB/s |
| `weight_sync` (adaptive relay) | 0.194 ms | 0.195 ms | 0.188 ms |
| `grad_reduce` (overlapped) | 1.935 ms | 2.181 ms | 2.425 ms |
| Replicas (max per expert / total) | 4 / 38 | 5 / 46 | 6 / 51 |

## Performance Tuning

Algorithm and kernel behaviors are controlled entirely through `ULTRA_EP_*` environment variables.

**Expert communication**

- `ULTRA_EP_GRAD_REDUCE_NUM_SMS` (default `42`): SMs reserved for the persistent grad-reduce kernel. *Tune this to your model:* profile the training and pick a small value that ensures grad-reduce is hidden fully behind the router/attention backward.
- `ULTRA_EP_GRAD_REDUCE_DETERMINISTIC` (default `1`): use the deterministic, non-atomic gradient reduction.
- `ULTRA_EP_WEIGHT_SYNC_PLAN_MODE` (default `adaptive`): weight distribution plan, one of `direct`, `adaptive`, `force_relay`. Forced to `direct` when the NVLink domain has ≤ 8 GPUs.
- `ULTRA_EP_WEIGHT_SYNC_RELAY_MIN_REPLICAS` (default `4`): minimum replica count per expert before adaptive relay is eligible.
- `ULTRA_EP_WEIGHT_SYNC_RELAY_MAX_RELAYS` (default `8`): maximum relays in a staged plan.
- `ULTRA_EP_WEIGHT_SYNC_RELAY_MIN_FANOUT_GAIN` (default `2`): minimum fanout gain required to switch to relay.

**Replication planning**

- `ULTRA_EP_BALANCE_THRESHOLD` (default `1.0`): early-stop target for the balancing binary search.
- `ULTRA_EP_QUOTA_ORACLE_EPS` (default `0.01`): numerical tolerance for the balancing ratio.
- `ULTRA_EP_QUOTA_LOCALITY_AWARE` (default `1`): locality-aware per-rank quota decomposition to cut remote traffic.
- `ULTRA_EP_QUOTA_MIN_TOKENS_PER_REPLICA` (default `1024`): minimal load allocated to a replica.
- `ULTRA_EP_QUOTA_ALLOW_ZERO_MASTER_QUOTA` (default `0`): allow an original expert to send all its tokens to replicas.
- `ULTRA_EP_QUOTA_KERNEL_STAGE` (default `1`): quota kernel stage (`0` or `1`).
- `ULTRA_EP_QUOTA_REROUTE_INTERLEAVE` (default `1`): interleave token order to avoid congestion in subsequent dispatch.

### Load profiler and viewer

An optional profiler records per-microbatch, per-expert load before and after reroute with minor overhead, so you can diagnose the balancing effect instead of inferring it from end-to-end throughput.

- `ULTRA_EP_LOAD_PROFILING` (default `0`): enable tracing.
- `ULTRA_EP_LOAD_PROFILE_DIR` (default `$PWD/ultra_ep_traces`): trace output directory.
- `ULTRA_EP_LOAD_PROFILE_RECORD_INTERVAL` / `ULTRA_EP_LOAD_PROFILE_FLUSH_INTERVAL` (defaults `1` / `128`): how often traces are recorded and flushed to disk.

Launch the HTML viewer to browse balancing statistics and drill into rank- and expert-level details of each EP group, layer, and microbatch:

```bash
python -m ultra_ep.load_viewer --path <trace_dir> --host 0.0.0.0 --port 8765
```

<p align="center"><img src="images/load_viewer_static.webp" alt="UltraEP load viewer" width="90%"></p>

## Related Projects

- [ECHO](https://github.com/NVIDIA/Megatron-LM/pull/2368) clones hot experts onto GPUs with spare capacity to handle excess tokens.
- [MoonEP](https://github.com/MoonshotAI/MoonEP) dynamically replicates experts so every rank processes the same number of tokens.
- [DeepEP](https://github.com/deepseek-ai/DeepEP#expert-load-balancing) has introduced load balancing APIs for weight prefetching, gradient reduction and replica planning since V2.5.
- [MiniMax M4 (§3.2.1)](https://arxiv.org/abs/2612.11484) integrates UltraEP into its interleaved combined-1F1B pipeline for training.

## Acknowledgement

UltraEP draws on low-level implementations of communication kernels from [DeepEP](https://github.com/deepseek-ai/DeepEP) and [HybridEP](https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep). We also thank [EPLB](https://github.com/deepseek-ai/EPLB) and [LPLB](https://github.com/deepseek-ai/LPLB) for pioneering expert-balancing schemes that inspired UltraEP's balancing design.

## Citation

```bibtex
@article{wei2026ultraep,
  title={UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing},
  author={Xinming Wei and Chao Jin and Tuo Dai and Yinmin Zhong and Shan Yu and Chengxu Yang and Bingyang Wu and Zili Zhang and Jing Mai and Qianchao Zhu and Zhouyang Li and Yuliang Liu and Guojie Luo},
  journal={arXiv preprint arXiv:2606.04101},
  year={2026}
}
```
