from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

import ultra_ep._C as _C
from .config import load_tuning_from_env
from .runtime import init_runtime, get_symmetric_group, retain_runtime, release_runtime
from .symm_mem import symm_alloc
from .event import EventHandle
from .profiling import ExpertLoadProfiler, load_profile_config
from .reroute import _DenseRerouteFunction
from .util import (
    profile_physical_loads_from_quota_triton,
    check_dtype,
    dtype_element_size,
)


class Placement(NamedTuple):
    """Ordinary CUDA int32 tensors describing one routing decision.

    E is the global logical expert count, P the global physical expert count,
    and G the EP group size. All tensors are contiguous on the Manager's device.

    physical_to_logical_map: [P], logical expert at each physical slot, or -1.
    logical_to_physical_map: [E, G], master first, replicas next, padded with -1.
    logical_replica_counts: [E], instance counts INCLUDING the master.
    logical_instance_quota: [E, G], token quota for each physical instance.
    logical_instance_quota_prefix: [E, G], cumulative instance quotas.
    rank_quota_prefix: [E, G], cumulative quotas for this source EP rank.

    For example, if rank 0 hosts masters 0 and 1 plus a replica of 3, and
    rank 1 hosts masters 2 and 3 plus a replica of 1, the three maps are::

        physical_to_logical_map = [0, 1, 3, 2, 3, 1]
        logical_to_physical_map = [[0, -1], [1, 5], [3, -1], [4, 2]]
        logical_replica_counts = [1, 2, 1, 2]

    The first three maps agree across EP ranks. Masters are fixed. Each expert
    has at most one instance per rank, all within its master's NVLink domain.
    Quota reroute only needs rank_quota_prefix in addition to the maps. The two
    global quota tensors are solver outputs. Backward needs no quotas.

    Keep the tensors unchanged until every consumer completes. Saving them
    retains references, so reusing ``out=`` or replaying a CUDA graph overwrites
    the saved data. Views of a single buffer share a PyTorch version counter.

    Autograd integrations should save ``*placement.maps`` with save_for_backward
    and reconstruct with ``Placement(*ctx.saved_tensors)``. This keeps lifetime,
    checkpoint and saved-tensor hooks under the framework's control.
    """

    physical_to_logical_map: torch.Tensor
    logical_to_physical_map: torch.Tensor
    logical_replica_counts: torch.Tensor
    logical_instance_quota: Optional[torch.Tensor] = None
    logical_instance_quota_prefix: Optional[torch.Tensor] = None
    rank_quota_prefix: Optional[torch.Tensor] = None

    @property
    def maps(self):
        """The three tensors required by weight sync and grad reduce."""
        return self[:3]

    @property
    def routing(self):
        """Inputs for dense and sparse reroute. Legacy routing ignores the prefix."""
        return (
            self.logical_to_physical_map,
            self.logical_replica_counts,
            self.rank_quota_prefix,
        )


class Manager:
    """Shared replica buffers and communication for one EP group and expert layout.

    Parameters and placement belong to the caller. This object has no layer or
    microbatch state. Use a separate Manager for incompatible expert layouts or
    concurrently executing expert computations.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_local_master_experts: int,
        num_local_redundant_experts: int,
        expert_fc1_numel: int,
        expert_fc2_numel: int,
        is_train: bool = True,
        explicitly_destroy: bool = False,
        legacy_placement: bool = False,
        weight_data_dtype: torch.dtype = torch.bfloat16,
        weight_scale_dtype: torch.dtype = torch.float32,
        expert_fc1_weight_scale_numel: int = 0,
        expert_fc2_weight_scale_numel: int = 0,
        grad_dtype: torch.dtype = torch.float32,
    ):
        self._load_profile_config = load_profile_config()
        if self._load_profile_config.enabled and legacy_placement:
            raise AssertionError(
                "UltraEP load profiling is only supported by quota placement; "
                "disable ULTRA_EP_LOAD_PROFILING or legacy_placement."
            )

        self.nvl_domain_size = init_runtime(group)

        self.group = group
        self.id = id(group)
        self.device = torch.cuda.current_device()
        self.rank = group.rank()
        self.num_ranks = group.size()

        self.num_local_master_experts = num_local_master_experts
        self.num_local_redundant_experts = num_local_redundant_experts
        self.expert_fc1_numel = expert_fc1_numel
        self.expert_fc2_numel = expert_fc2_numel
        self.expert_total_numel = expert_fc1_numel + expert_fc2_numel
        self.expert_fc1_weight_scale_numel = expert_fc1_weight_scale_numel
        self.expert_fc2_weight_scale_numel = expert_fc2_weight_scale_numel
        self.expert_weight_scale_total_numel = (
            expert_fc1_weight_scale_numel + expert_fc2_weight_scale_numel
        )
        self.weight_data_dtype = check_dtype("weight_data_dtype", weight_data_dtype)
        self.weight_scale_dtype = check_dtype("weight_scale_dtype", weight_scale_dtype)
        self.grad_dtype = check_dtype("grad_dtype", grad_dtype)
        if self.grad_dtype is not torch.float32:
            raise ValueError("UltraEP currently supports only fp32 gradients")
        self.weight_data_element_bytes = dtype_element_size(self.weight_data_dtype)
        self.weight_scale_element_bytes = dtype_element_size(self.weight_scale_dtype)
        self.grad_element_bytes = dtype_element_size(self.grad_dtype)
        self.num_local_physical_experts = (
            num_local_master_experts + num_local_redundant_experts
        )
        self.num_global_physical_experts = (
            self.num_local_physical_experts * self.num_ranks
        )
        self.num_global_logical_experts = num_local_master_experts * self.num_ranks
        self.is_train = is_train

        tuning = load_tuning_from_env()
        self.grad_reduce_num_sms = tuning.grad_reduce_num_sms
        self.grad_reduce_deterministic = tuning.grad_reduce_deterministic

        # Create cpp handle
        self.explicitly_destroy = explicitly_destroy
        self.legacy_placement = legacy_placement
        self.quota_kernel_stage = tuning.quota_kernel_stage
        self.quota_reroute_interleave = tuning.quota_reroute_interleave
        weight_sync_plan_mode = tuning.weight_sync_plan_mode
        weight_sync_plan_mode_id = tuning.weight_sync_plan_mode_id
        if self.nvl_domain_size <= 8 and weight_sync_plan_mode != "direct":
            if self.rank == 0:
                print(
                    "UltraEP: NVL domain size <= 8; forcing weight_sync "
                    f"plan mode to direct (was {weight_sync_plan_mode}).",
                    flush=True,
                )
            weight_sync_plan_mode = "direct"
            weight_sync_plan_mode_id = 0
        self.weight_sync_plan_mode = weight_sync_plan_mode
        self.weight_sync_relay_min_replicas = tuning.weight_sync_relay_min_replicas
        self.weight_sync_relay_max_relays = tuning.weight_sync_relay_max_relays
        self.weight_sync_relay_min_fanout_gain = (
            tuning.weight_sync_relay_min_fanout_gain
        )
        self.reroute_mode = "round_robin" if legacy_placement else "quota"

        # Allocation layout comes from the same native helper used by the kernels.
        expert_total_weight_bytes = (
            self.expert_total_numel * self.weight_data_element_bytes
        )
        _, scale_stride_bytes, ready_flags_per_expert = _C.get_replica_buffer_layout(
            expert_fc1_numel,
            expert_fc2_numel,
            self.weight_data_element_bytes,
            expert_fc1_weight_scale_numel,
            expert_fc2_weight_scale_numel,
            self.weight_scale_element_bytes,
        )
        ready_flag_count = self.num_local_redundant_experts * ready_flags_per_expert

        device = torch.device("cuda", self.device)
        symmetric_group = get_symmetric_group()
        self._symm_regions = []

        def alloc(shape, dtype):
            region = symm_alloc(
                shape, dtype=dtype, device=device, group=symmetric_group
            )
            self._symm_regions.append(region)
            return region

        self._nvl_load_peer_ptrs = None
        if not legacy_placement and self.num_ranks == self.nvl_domain_size:
            # One reusable load vector and two peer handshakes, independent of
            # layer IDs and graph replay counts. Placement calls are serialized.
            load_region = alloc(
                self.num_global_logical_experts + 2 * self.num_ranks,
                dtype=torch.int32,
            )
            load_region.tensor.zero_()
            self._nvl_load_peer_ptrs = load_region.remote_ptrs.to(self.device)

        weight_region = alloc(
            (self.num_local_redundant_experts, expert_total_weight_bytes),
            dtype=torch.uint8,
        )
        if self.expert_weight_scale_total_numel > 0:
            scale_region = alloc(
                (self.num_local_redundant_experts, scale_stride_bytes),
                dtype=torch.uint8,
            )
            local_scale_buffer = scale_region.tensor
            remote_scale_ptrs = scale_region.remote_ptrs
        else:
            local_scale_buffer = torch.empty(
                (self.num_local_redundant_experts, 0),
                dtype=torch.uint8,
                device=device,
            )
            remote_scale_ptrs = torch.empty(0, dtype=torch.int64)

        ready_region = alloc(max(ready_flag_count, 1), dtype=torch.uint64)
        # Lifetime barrier signals: kNumLifetimeBarrierChannels slots per peer.
        barrier_region = alloc(4 * self.nvl_domain_size, dtype=torch.int32)
        self._barrier_peer_ptrs = barrier_region.remote_ptrs.to(self.device)

        if is_train:
            grad_region = alloc(
                (self.num_local_redundant_experts, self.expert_total_numel),
                dtype=torch.float32,
            )
            local_grad_buffer = grad_region.tensor
            remote_grad_ptrs = grad_region.remote_ptrs
        else:
            local_grad_buffer = torch.empty(0, dtype=torch.float32, device=device)
            remote_grad_ptrs = torch.empty(0, dtype=torch.int64)

        self.runtime = _C.Manager(
            self.rank,
            self.num_ranks,
            self.nvl_domain_size,
            num_local_master_experts,
            num_local_redundant_experts,
            expert_fc1_numel,
            expert_fc2_numel,
            self.weight_data_element_bytes,
            self.weight_scale_element_bytes,
            expert_fc1_weight_scale_numel,
            expert_fc2_weight_scale_numel,
            self.grad_element_bytes,
            is_train,
            explicitly_destroy,
            legacy_placement,
            tuning.balance_threshold,
            tuning.quota_locality_aware,
            tuning.quota_min_tokens_per_replica,
            tuning.quota_allow_zero_master_quota,
            tuning.quota_oracle_eps,
            tuning.quota_kernel_stage,
            tuning.quota_reroute_interleave,
            self.grad_reduce_num_sms,
            self.grad_reduce_deterministic,
            weight_sync_plan_mode_id,
            tuning.weight_sync_relay_min_replicas,
            tuning.weight_sync_relay_max_relays,
            tuning.weight_sync_relay_min_fanout_gain,
            weight_region.tensor,
            local_scale_buffer,
            ready_region.tensor,
            local_grad_buffer,
            weight_region.remote_ptrs,
            remote_scale_ptrs,
            remote_grad_ptrs,
            ready_region.remote_ptrs,
            barrier_region.tensor,
            barrier_region.remote_ptrs,
        )
        assert self.runtime.is_available()
        retain_runtime()

        # Symmetric rendezvous makes the mapped addresses visible, but the C++
        # constructor also initializes local relay flags and gradient storage.
        # Keep the old constructor-level readiness guarantee without a
        # communication-library-specific barrier.
        dist.barrier(group=self.group)

        # Reuse load buffers across solves. Keep reductions on the GPU and
        # copy only small diagnostic summaries to the host.
        self._local_expert_loads: torch.Tensor = (
            self.runtime.get_local_expert_loads_tensor()
        )
        self._expert_loads_per_rank: torch.Tensor = (
            self.runtime.get_expert_loads_per_rank_tensor()
        )
        self._empty_ptrs = torch.empty(0, dtype=torch.int64, device=device)
        # Full buffers keep the original contiguous expert layout for backward
        # compatibility. The fc1/fc2 tensors below are strided views into these
        # buffers: each expert row is contiguous, while rows use the full-expert stride.
        self.local_replica_weight_buffer: torch.Tensor = (
            self.runtime.get_local_replica_weight_buffer_tensor()
            .view(self.weight_data_dtype)
            .view(self.num_local_redundant_experts, self.expert_total_numel)
        )
        self.local_replica_fc1_weight_buffer: torch.Tensor = (
            self.runtime.get_local_replica_fc1_weight_buffer_tensor()
            .view(self.weight_data_dtype)
            .view(self.num_local_redundant_experts, self.expert_fc1_numel)
        )
        self.local_replica_fc2_weight_buffer: torch.Tensor = (
            self.runtime.get_local_replica_fc2_weight_buffer_tensor()
            .view(self.weight_data_dtype)
            .view(self.num_local_redundant_experts, self.expert_fc2_numel)
        )
        self.local_replica_weight_scale_buffer_raw: torch.Tensor = (
            self.runtime.get_local_replica_weight_scale_buffer_tensor()
        )
        raw_fc1_scale_buffer = (
            self.runtime.get_local_replica_fc1_weight_scale_buffer_tensor()
        )
        raw_fc2_scale_buffer = (
            self.runtime.get_local_replica_fc2_weight_scale_buffer_tensor()
        )
        if self.expert_weight_scale_total_numel > 0:
            self.local_replica_fc1_weight_scale_buffer: (
                torch.Tensor
            ) = raw_fc1_scale_buffer.view(self.weight_scale_dtype).view(
                self.num_local_redundant_experts,
                self.expert_fc1_weight_scale_numel,
            )
            self.local_replica_fc2_weight_scale_buffer: (
                torch.Tensor
            ) = raw_fc2_scale_buffer.view(self.weight_scale_dtype).view(
                self.num_local_redundant_experts,
                self.expert_fc2_weight_scale_numel,
            )
        else:
            self.local_replica_fc1_weight_scale_buffer = torch.empty(
                (self.num_local_redundant_experts, 0),
                dtype=self.weight_scale_dtype,
                device=raw_fc1_scale_buffer.device,
            )
            self.local_replica_fc2_weight_scale_buffer = torch.empty(
                (self.num_local_redundant_experts, 0),
                dtype=self.weight_scale_dtype,
                device=raw_fc2_scale_buffer.device,
            )
        # Grad buffer only available in training mode
        if self.is_train:
            self.local_replica_grad_buffer: torch.Tensor = (
                self.runtime.get_local_replica_grad_buffer_tensor()
            )
            self.local_replica_fc1_grad_buffer: torch.Tensor = (
                self.runtime.get_local_replica_fc1_grad_buffer_tensor()
            )
            self.local_replica_fc2_grad_buffer: torch.Tensor = (
                self.runtime.get_local_replica_fc2_grad_buffer_tensor()
            )
        else:
            self.local_replica_grad_buffer = None
            self.local_replica_fc1_grad_buffer = None
            self.local_replica_fc2_grad_buffer = None

        self._load_profiler = ExpertLoadProfiler(
            config=self._load_profile_config,
            group_rank=self.rank,
            global_rank=dist.get_rank() if dist.is_initialized() else self.rank,
            metadata={
                "ep_group_id": f"{self.id:x}",
                "ep_rank": self.rank,
                "ep_size": self.num_ranks,
                "num_local_master_experts": self.num_local_master_experts,
                "num_local_redundant_experts": self.num_local_redundant_experts,
                "num_local_physical_experts": self.num_local_physical_experts,
                "num_global_logical_experts": self.num_global_logical_experts,
                "num_global_physical_experts": self.num_global_physical_experts,
                "nvl_domain_size": self.nvl_domain_size,
                "placement_mode": self.reroute_mode,
            },
        )

    def destroy(self):
        """Collectively release buffers before destroying the EP process group.

        Outstanding CUDA graphs and user-held buffer aliases must be released
        first. Calling this method more than once is harmless.
        """
        self._destroy(collective=True)

    def _destroy(self, *, collective: bool):
        if self.runtime is None:
            return

        if hasattr(self, "_load_profiler"):
            self._load_profiler.close()
        # Explicit destruction joins peers. Garbage collection cannot impose a
        # collective order: each peer's imported allocation handles keep the
        # backing memory alive until that peer releases its own mappings.
        torch.cuda.synchronize(device=self.device)
        if collective:
            _C.nvl_barrier(self._barrier_peer_ptrs, self.rank % self.nvl_domain_size, 0)
            torch.cuda.synchronize(device=self.device)
        with torch.cuda.device(self.device):
            self.runtime.destroy()
        self.runtime = None
        # Release local aliases before the owning regions. User-held aliases and
        # captured graphs must no longer be in use when collectively destroying.
        self.local_replica_weight_buffer = None
        self.local_replica_fc1_weight_buffer = None
        self.local_replica_fc2_weight_buffer = None
        self.local_replica_weight_scale_buffer_raw = None
        self.local_replica_fc1_weight_scale_buffer = None
        self.local_replica_fc2_weight_scale_buffer = None
        self.local_replica_grad_buffer = None
        self.local_replica_fc1_grad_buffer = None
        self.local_replica_fc2_grad_buffer = None
        # Drop the Python Symmetric Memory handles only after C++ has released
        # all local tensor views and asynchronous kernels have been synchronized.
        self._symm_regions.clear()
        self._nvl_load_peer_ptrs = None
        self._barrier_peer_ptrs = None
        release_runtime()

    def __del__(self):
        # Finalizers can run in different orders on different ranks. Only the
        # explicit destroy() API may enter a collective.
        if (
            not getattr(self, "explicitly_destroy", True)
            and getattr(self, "runtime", None) is not None
        ):
            self._destroy(collective=False)

    def make_ptrs(self, tensors, *, dtype, numel):
        """Build a pointer tensor. The caller must retain the referenced tensors.

        Bind after the framework has finalized parameter and gradient storage.
        Rebuild the pointers if that storage changes. Custom pointer tables
        must be contiguous CUDA int64 vectors with one address per local master.
        """
        if len(tensors) != self.num_local_master_experts:
            raise ValueError("Expected one tensor per local master expert")
        for tensor in tensors:
            if (
                tensor.device != torch.device("cuda", self.device)
                or tensor.dtype != dtype
                or tensor.numel() != numel
                or not tensor.is_contiguous()
            ):
                raise ValueError("Invalid master expert tensor")
        return torch.tensor(
            [t.data_ptr() for t in tensors],
            dtype=torch.int64,
            device=torch.device("cuda", self.device),
        )

    def make_weight_ptrs(self, fc1, fc2):
        """Return caller-owned weight pointer tables for this expert layout."""
        return (
            self.make_ptrs(
                fc1, dtype=self.weight_data_dtype, numel=self.expert_fc1_numel
            ),
            self.make_ptrs(
                fc2, dtype=self.weight_data_dtype, numel=self.expert_fc2_numel
            ),
        )

    def make_grad_ptrs(self, fc1, fc2):
        """Return caller-owned gradient pointer tables for this expert layout."""
        return (
            self.make_ptrs(fc1, dtype=self.grad_dtype, numel=self.expert_fc1_numel),
            self.make_ptrs(fc2, dtype=self.grad_dtype, numel=self.expert_fc2_numel),
        )

    def grad_reduce(
        self,
        placement: Placement,
        fc1_grad_ptrs: torch.Tensor,
        fc2_grad_ptrs: torch.Tensor,
        previous_event: Optional[EventHandle] = None,
        async_finish: bool = False,
    ):
        """Add replica Wgrad to masters and clear the consumed replica gradients.

        Pass the FC1 and FC2 tables from ``make_grad_ptrs``. Each master reads
        the gradients of its replicas from peer buffers and accumulates them
        into its existing FP32 gradient. Reduce every microbatch before the
        same replica slots can be assigned to different masters.

        Use the same maps as forward. All domain ranks participate, including
        those without tasks. The caller stream or ``previous_event`` must cover
        Wgrad producers. With ``async_finish=True``, wait on the returned event
        before reusing replica gradients or reporting masters ready to DDP.
        Completion covers remote reads and clearing of replica gradients.

        ``ULTRA_EP_GRAD_REDUCE_NUM_SMS`` controls the SM budget for overlap.
        ``ULTRA_EP_GRAD_REDUCE_DETERMINISTIC=1`` selects the non-atomic path
        that accumulates replicas in placement order.
        """
        if not self.is_train:
            raise ValueError("grad_reduce requires a training Manager")
        event = self.runtime.grad_reduce(
            placement.maps,
            fc1_grad_ptrs,
            fc2_grad_ptrs,
            getattr(previous_event, "event", None),
            async_finish,
        )
        return EventHandle(event)

    def weight_sync(
        self,
        placement: Placement,
        fc1_weight_ptrs: torch.Tensor,
        fc2_weight_ptrs: torch.Tensor,
        previous_event: Optional[EventHandle] = None,
        async_finish: bool = False,
        *,
        fc1_scale_ptrs: Optional[torch.Tensor] = None,
        fc2_scale_ptrs: Optional[torch.Tensor] = None,
    ):
        """Collectively copy master weights to replicas within each NVLink domain.

        Pass the FC1 and FC2 tables from ``make_weight_ptrs``. Each rank derives
        the same communication plan from the placement maps. Direct fan-out
        sends weights from the master to each replica. For hot experts, staged
        relay lets some replicas forward the weights to reduce master traffic.

        All domain ranks participate in the same order, even those with no
        replicas to send. Keep inputs unchanged until completion. The caller stream or
        ``previous_event`` must cover placement and weight readiness as well as
        previous replica consumers. With ``async_finish=True``, wait on the
        returned event before reading replicas. It covers incoming peer writes
        for both direct and staged relay plans.

        For quantized weights, pass both scale pointer tables. Refresh any
        cached quantized or transposed weights when a slot changes experts.
        """
        with torch.cuda.nvtx.range("Launch weight_sync"):
            event = self.runtime.weight_sync(
                placement.maps,
                fc1_weight_ptrs,
                fc2_weight_ptrs,
                self._empty_ptrs if fc1_scale_ptrs is None else fc1_scale_ptrs,
                self._empty_ptrs if fc2_scale_ptrs is None else fc2_scale_ptrs,
                getattr(previous_event, "event", None),
                async_finish,
            )
            return EventHandle(event)

    def set_weight_sync_plan_mode(self, plan_mode: str):
        normalized = plan_mode.lower().replace("_", "")
        mode_ids = {"direct": 0, "adaptive": 1, "adaptiverelay": 1, "forcerelay": 2}
        if normalized not in mode_ids:
            raise ValueError(
                "plan_mode must be one of: direct, adaptive_relay, force_relay"
            )
        self.weight_sync_plan_mode = normalized
        self.runtime.set_weight_sync_plan_mode(mode_ids[normalized])

    def set_grad_reduce_deterministic(self, deterministic: bool):
        self.grad_reduce_deterministic = bool(deterministic)
        self.runtime.set_grad_reduce_deterministic(
            self.grad_reduce_deterministic, self.grad_reduce_num_sms
        )

    def empty_placement(self) -> Placement:
        """Allocate ordinary, caller-owned tensors; also usable as graph outputs.

        Order: p2l, l2p, counts, quota, quota prefix, rank quota prefix.
        Only the first three are needed after forward reroute has finished.
        """
        L, P, G = (
            self.num_global_logical_experts,
            self.num_global_physical_experts,
            self.num_ranks,
        )
        return Placement(
            *(
                torch.empty(shape, dtype=torch.int32, device=self.device)
                for shape in ((P,), (L, G), (L,), (L, G), (L, G), (L, G))
            )
        )

    def _solve_placement_from_local_loads(self, out, profile_layer):
        """Gather EP-wide loads and solve on the calling CUDA stream."""
        if out is None:
            out = self.empty_placement()
        else:
            # Native writes bypass PyTorch's in-place version tracking.
            torch.autograd.graph.increment_version(out)
        if self.legacy_placement:
            global_loads = self.runtime.get_global_logical_expert_loads_tensor()
            global_loads.copy_(self._local_expert_loads)
            dist.all_reduce(global_loads, group=self.group)
            self.runtime.solve_placement_legacy(out, global_loads)
        else:
            if self._nvl_load_peer_ptrs is not None:
                _C.nvl_all_gather_loads(
                    self._expert_loads_per_rank,
                    self._local_expert_loads,
                    self._nvl_load_peer_ptrs,
                    self.rank,
                )
            else:
                dist.all_gather_into_tensor(
                    self._expert_loads_per_rank,
                    self._local_expert_loads,
                    group=self.group,
                )
            self.runtime.solve_placement(out, self._expert_loads_per_rank)
        if profile_layer is not None and self._load_profiler.enabled:
            self._load_profiler.stage_pre(
                profile_layer,
                profile_layer,
                self.runtime.get_global_logical_expert_loads_tensor(),
            )
            if self._load_profiler.has_staged(profile_layer):
                self._load_profiler.record_post(
                    profile_layer,
                    profile_physical_loads_from_quota_triton(
                        out.physical_to_logical_map,
                        out.logical_to_physical_map,
                        out.logical_instance_quota,
                    ),
                )
        return out

    def solve_placement(
        self,
        routing_map: torch.Tensor,
        *,
        out: Optional[Placement] = None,
        profile_layer: Optional[int] = None,
        verify_reduced_loads: bool = False,
    ) -> Placement:
        """Solve placement from a bool routing map of shape [tokens, logical experts].

        Masters stay fixed. Within each NVLink domain, the GPU solver searches
        for a feasible peak rank load, assigns replica slots to offload busy
        ranks, and divides each expert's token quota among its instances.
        Each EP rank derives the same maps from the gathered loads without a
        broadcast. Only the routing prefix depends on the source rank.

        With ``legacy_placement=True``, the CPU solver greedily replicates hot
        experts and packs replicas in decreasing load order (LPT). This path
        synchronizes with the host and uses round-robin routing.

        Returns fresh tensors by default. To reuse storage, allocate it once
        with ``empty_placement()`` and pass it as ``out`` after all previous
        consumers finish. Serialize solves on the calling CUDA stream and
        establish dependencies for other streams. ``profile_layer`` only labels
        load profiles. ``verify_reduced_loads`` adds a reference all-reduce
        and a synchronizing comparison for debugging.
        """
        with torch.cuda.nvtx.range("Solve placement"):
            self.runtime.compute_local_loads(routing_map.contiguous())
            out = self._solve_placement_from_local_loads(out, profile_layer)
        if verify_reduced_loads:
            loads = routing_map.sum(dim=0, dtype=torch.int32)
            dist.all_reduce(loads, group=self.group)
            assert torch.equal(
                loads, self.runtime.get_global_logical_expert_loads_tensor()
            )
        return out

    def solve_placement_sparse(
        self,
        topk_ids: torch.Tensor,
        *,
        out: Optional[Placement] = None,
        profile_layer: Optional[int] = None,
    ) -> Placement:
        """Like ``solve_placement``, using int64 logical IDs of shape [tokens, top_k].

        Solving leaves the IDs unchanged. ``reroute_sparse`` rewrites them in place.
        """
        self.runtime.compute_local_loads_sparse(topk_ids.contiguous())
        return self._solve_placement_from_local_loads(out, profile_layer)

    def reroute(
        self,
        placement: Placement,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
    ):
        """Expand float32 probabilities and a bool routing map from logical to physical experts.

        Both inputs have shape [tokens, logical experts]. The returned pair
        has shape [tokens, physical experts] for both probabilities and mask.
        For each selected logical expert, the source rank's quota prefix
        selects one physical instance. Legacy routing sends the k-th local
        token for expert l to l2p[l, k % counts[l]], counting from zero.

        Autograd uses the expanded mask to gather gradients from the exact
        instance selected in forward. For token t and physical instance p::

            expanded_probs[t, p] = probs[t, l]           # forward scatter
            grad_probs[t, l] = grad_expanded_probs[t, p]  # backward gather
        """
        if self.is_train and probs.requires_grad and torch.is_grad_enabled():
            return _DenseRerouteFunction.apply(probs, routing_map, self, placement)
        with torch.cuda.nvtx.range("Dense reroute forward"):
            return self.runtime.dense_reroute_forward(
                *placement.routing, probs, routing_map
            )

    def reroute_sparse(self, placement: Placement, topk_ids: torch.Tensor):
        """Remap contiguous int64 top-k IDs from logical to physical experts in place."""
        self.runtime.reroute_sparse(*placement.routing, topk_ids)
        torch.autograd.graph.increment_version(topk_ids)

    def get_comm_stream(self) -> torch.Stream:
        ts: torch.Stream = self.runtime.get_comm_stream()
        return torch.cuda.Stream(
            stream_id=ts.stream_id,
            device_index=ts.device_index,
            device_type=ts.device_type,
        )
