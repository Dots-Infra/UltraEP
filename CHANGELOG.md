# UltraEP Changelog

## v1.1.0 — 2026-12-13

- **Framework-managed placement.** Training and inference frameworks can retain a separate `Placement` for each forward pass or supply their own expert maps. Layers share replica buffers and communication resources through one `Manager`.
- **PyTorch symmetric memory.** UltraEP no longer requires NVSHMEM. It discovers NVLink domains with NVML and gathers expert loads with a single GPU kernel within one domain or NCCL across domains.
- **Safer buffer reuse.** All ranks, including idle ranks, now wait for peer reads and writes to finish before reusing replica buffers. Fixed relay synchronization during CUDA graph replay.
- **Larger replication plans.** Gradient reduction now sizes its task buffer from the NVLink domain and expert layout, removing the fixed limit of 256 tasks per rank.

### Upgrading from v1.0.0

The Python API has breaking changes. Rebuild the extension with PyTorch 2.9 or later and update callers using the [interface examples](README.md#interface).

| v1.0.0 | v1.1.0 |
| --- | --- |
| `Manager(..., num_layers=..., max_microbatches=...)` | Omit both arguments. The framework tracks in-flight forwards. |
| `construct_local_master_ptr_pool` | Keep the results of `make_weight_ptrs` and, for training, `make_grad_ptrs` per layer. |
| `allocate_microbatch_slot` and `update_placement` / `update_placement_sparse` | Call `solve_placement` or `solve_placement_sparse` directly. Both return a `Placement`. |
| Operations keyed by layer ID | Pass the placement to `reroute` or `reroute_sparse`, and pass it with the layer's pointer tables to `weight_sync` and `grad_reduce`. |

If you call `manager.destroy()` explicitly, all ranks in the NVLink domain must participate before the EP process group is destroyed.

## [v1.0.0](https://github.com/Dots-Infra/UltraEP/releases/tag/v1.0.0) — 2026-07-15

Initial public release for MoE training and inference.

- GPU-based expert replication and token rerouting using the current post-gating load, with dense and sparse routing inputs.
- NVLink weight transfers, including quantization scales, and replica gradient reduction for training.
- Expert load profiling and visualization, a [Megatron-LM integration](https://github.com/Dots-Infra/Megatron-LM-UltraEP) and an [eight-GPU training demo](examples/README.md).
