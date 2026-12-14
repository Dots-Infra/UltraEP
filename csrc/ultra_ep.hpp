#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "kernels/api.cuh"
#include "kernels/config.cuh"
#include "utils/event.hpp"
#include "utils/exception.cuh"

namespace ultra_ep {

std::tuple<int64_t, int64_t, int64_t> get_replica_buffer_layout(int64_t fc1_numel,
                                                                int64_t fc2_numel,
                                                                int weight_bytes,
                                                                int64_t fc1_scale_numel,
                                                                int64_t fc2_scale_numel,
                                                                int scale_bytes);

class Manager {
    // Process-group topology (immutable after construction)
    int rank_idx;
    int nvl_rank_idx = -1;
    int num_ranks;
    int num_nvl_ranks;
    int device_id = -1;
    int num_device_sms = 0;

    // Model and expert settings
    int num_local_master_experts;
    int num_local_redundant_experts;
    int num_local_physical_experts;
    int64_t expert_fc1_numel, expert_fc2_numel;
    int64_t expert_total_numel;
    int64_t expert_fc1_weight_scale_numel, expert_fc2_weight_scale_numel;
    int64_t expert_weight_scale_total_numel;
    int64_t expert_fc1_weight_scale_bytes = 0;
    int64_t expert_fc2_weight_scale_bytes = 0;
    int64_t expert_weight_scale_fc2_offset_bytes = 0;
    int64_t expert_weight_scale_stride_bytes = 0;
    int weight_data_element_bytes;
    int weight_scale_element_bytes;
    int grad_element_bytes;
    int num_global_physical_experts;
    int num_global_logical_experts;
    bool is_train;

    // After external symmetric buffers and device workspaces are initialized,
    // this flag will be true.
    bool _available = false;

    // Destructor settings
    bool explicitly_destroy;

    // CUDA streams
    at::cuda::CUDAStream comm_stream;
    at::cuda::CUDAStream relay_stream;
    // NVLink-domain lifetime barriers protect replica buffer publication/reuse.
    int32_t* local_barrier_signals = nullptr;  // [kNumLifetimeBarrierChannels * num_nvl_ranks]
    torch::Tensor local_barrier_signals_tensor;
    int32_t** _remote_barrier_signal_ptrs = nullptr;  // [kMaxNvlDomainSize]

    // Device-side local replica weight data/scale and grad buffers, shared by
    // layers.  The backing allocations are owned by Python's Symmetric Memory
    // tensors; these Tensor members keep them alive for the C++ manager.
    void* local_replica_weight_buffer = nullptr;
    void* local_replica_weight_scale_buffer = nullptr;
    torch::Tensor local_replica_weight_buffer_tensor;
    torch::Tensor local_replica_fc1_weight_buffer_tensor;
    torch::Tensor local_replica_fc2_weight_buffer_tensor;
    torch::Tensor local_replica_weight_scale_buffer_tensor;
    torch::Tensor local_replica_fc1_weight_scale_buffer_tensor;
    torch::Tensor local_replica_fc2_weight_scale_buffer_tensor;
    torch::Tensor local_replica_grad_buffer_tensor;
    torch::Tensor local_replica_fc1_grad_buffer_tensor;
    torch::Tensor local_replica_fc2_grad_buffer_tensor;

    // Intermediate buffers for grad reduce tasks
    kernels::GradReduceTask* _grad_reduce_tasks = nullptr;
    int* _global_task_or_tile_counter = nullptr;
    int* _task_tile_offsets = nullptr;

    // Intermediate buffers for weight sync tasks
    kernels::WeightSyncTask* _weight_sync_tasks = nullptr;
    int _weight_sync_task_capacity = 0;
    int* _weight_sync_task_remaining_tiles = nullptr;
    kernels::WeightSyncTask* _relay_weight_sync_tasks = nullptr;
    int* _relay_task_tile_offsets = nullptr;
    int* _relay_task_metadata = nullptr;
    int* _relay_global_tile_counter = nullptr;
    uint64_t* local_weight_sync_ready_flags = nullptr;
    int64_t local_ready_flag_count = 0;

    // Task metadata: [total_tasks, total_tiles], written by task-build kernels and
    // consumed by the stage-1 persistent kernels.
    int* _task_metadata = nullptr;

    // Device task-build support: config + remote pointer tables.
    kernels::TaskBuildConfig* _task_build_config = nullptr;
    void** _remote_weight_ptrs = nullptr;          // [kMaxNvlDomainSize]
    void** _remote_weight_scale_ptrs = nullptr;    // [kMaxNvlDomainSize]
    void** _remote_grad_ptrs = nullptr;            // [kMaxNvlDomainSize]
    uint64_t** _remote_ready_flag_ptrs = nullptr;  // [kMaxNvlDomainSize]
    // Pre-computed upper bounds for device-path grid sizing
    int _max_ws_total_tiles = 0;

    // Sparse reroute: per-expert round-robin counters [num_global_logical_experts]
    int* _reroute_sparse_counters = nullptr;

    // Early-stop balance threshold for replica allocation
    float balance_threshold_ = 1.0f;

    bool legacy_placement_ = false;
    bool quota_locality_aware_ = true;
    int32_t quota_min_tokens_per_replica_ = 1;
    bool quota_allow_zero_master_quota_ = true;
    float quota_oracle_eps_ = 0.01f;
    int quota_kernel_stage_ = 1;
    bool quota_reroute_interleave_ = true;
    int grad_reduce_num_sms_ = 24;
    bool grad_reduce_deterministic_ = false;
    int weight_sync_plan_mode_ = static_cast<int>(kernels::WeightSyncPlanMode::kAdaptive);
    int weight_sync_relay_min_replicas_ = 6;
    int weight_sync_relay_max_relays_ = 8;
    int weight_sync_relay_min_fanout_gain_ = 2;
    // Placement metadata is ordinary CUDA memory.  Python runs the distributed
    // collective into expert_loads_per_rank; C++ performs the reduction/solve.
    torch::Tensor global_logical_expert_loads_tensor;  // [L]
    torch::Tensor local_expert_loads_tensor;           // [L]
    torch::Tensor expert_loads_per_rank_tensor;        // [num_ranks, L]

    void lifetime_barrier(int channel);
    int64_t* master_ptrs(const torch::Tensor& tensor) const;
    int32_t* placement_ptr(const torch::Tensor& tensor,
                           at::IntArrayRef shape,
                           const at::cuda::CUDAStream& stream) const;
    const int32_t* routing_prefix(const std::optional<torch::Tensor>& prefix) const;
    // Caller-owned tensors in Python Placement order: p2l, l2p, counts, quota,
    // quota prefix, source-rank quota prefix. Backward only needs the first three.
    std::tuple<int32_t*, int32_t*, int32_t*> get_placement_ptrs(const std::vector<torch::Tensor>& placement,
                                                                const at::cuda::CUDAStream& stream) const;
    std::tuple<int32_t*, int32_t*, int32_t*> get_quota_ptrs(const std::vector<torch::Tensor>& placement) const;

public:
    Manager(const int& rank_idx,
            const int& num_ranks,
            const int& num_nvl_ranks,
            const int& num_local_master_experts,
            const int& num_local_redundant_experts,
            const int64_t& expert_fc1_numel,
            const int64_t& expert_fc2_numel,
            const int& weight_data_element_bytes,
            const int& weight_scale_element_bytes,
            const int64_t& expert_fc1_weight_scale_numel,
            const int64_t& expert_fc2_weight_scale_numel,
            const int& grad_element_bytes,
            const bool& is_train,
            const bool& explicitly_destroy,
            const bool& legacy_placement = false,
            const float& balance_threshold = 1.0f,
            const bool& quota_locality_aware = true,
            const int32_t& quota_min_tokens_per_replica = 1,
            const bool& quota_allow_zero_master_quota = true,
            const float& quota_oracle_eps = 0.01f,
            const int& quota_kernel_stage = 1,
            const bool& quota_reroute_interleave = true,
            const int& grad_reduce_num_sms = 24,
            const bool& grad_reduce_deterministic = true,
            const int& weight_sync_plan_mode = static_cast<int>(kernels::WeightSyncPlanMode::kAdaptive),
            const int& weight_sync_relay_min_replicas = 4,
            const int& weight_sync_relay_max_relays = 8,
            const int& weight_sync_relay_min_fanout_gain = 2,
            const torch::Tensor& local_replica_weight_buffer_external = torch::Tensor(),
            const torch::Tensor& local_replica_weight_scale_buffer_external = torch::Tensor(),
            const torch::Tensor& local_weight_sync_ready_flags_external = torch::Tensor(),
            const torch::Tensor& local_replica_grad_buffer_external = torch::Tensor(),
            const torch::Tensor& remote_weight_ptrs_external = torch::Tensor(),
            const torch::Tensor& remote_weight_scale_ptrs_external = torch::Tensor(),
            const torch::Tensor& remote_grad_ptrs_external = torch::Tensor(),
            const torch::Tensor& remote_ready_ptrs_external = torch::Tensor(),
            const torch::Tensor& local_barrier_signals_external = torch::Tensor(),
            const torch::Tensor& remote_barrier_ptrs_external = torch::Tensor());
    ~Manager() noexcept(false);
    void destroy();
    bool is_available() const { return _available; }

    // Aggregate grad from remote replicas to local master
    // then zero-out replica grad buffers
    // Parameters (ptr tensor of local master grad buffers, for the current layer):
    // - local_master_fc1_grad_ptr_tensor: [num_local_master_experts]
    // - local_master_fc2_grad_ptr_tensor: [num_local_master_experts]
    std::optional<EventHandle> grad_reduce(const std::vector<torch::Tensor>& placement,
                                           torch::Tensor& local_master_fc1_grad_ptr_tensor,
                                           torch::Tensor& local_master_fc2_grad_ptr_tensor,
                                           std::optional<EventHandle>& previous_event,
                                           bool async);
    // Sync replica weights with masters
    // Parameters (ptr tensor of local master weight buffers, for the current layer):
    // - local_master_fc1_weight_ptr_tensor: [num_local_master_experts]
    // - local_master_fc2_weight_ptr_tensor: [num_local_master_experts]
    std::optional<EventHandle> weight_sync(const std::vector<torch::Tensor>& placement,
                                           torch::Tensor& local_master_fc1_weight_ptr_tensor,
                                           torch::Tensor& local_master_fc2_weight_ptr_tensor,
                                           torch::Tensor& local_master_fc1_weight_scale_ptr_tensor,
                                           torch::Tensor& local_master_fc2_weight_scale_ptr_tensor,
                                           std::optional<EventHandle>& previous_event,
                                           bool async);

    // Placement is split around the Python torch.distributed collective:
    //   compute_*_local_loads -> all_reduce/all_gather -> solve_placement.
    void compute_local_loads(torch::Tensor& routing_map);
    void compute_local_loads_sparse(torch::Tensor& topk_ids);
    void solve_placement(const std::vector<torch::Tensor>& placement, torch::Tensor& expert_loads_per_rank);
    void solve_placement_legacy(const std::vector<torch::Tensor>& placement, torch::Tensor& global_loads);

    // In-place remap topk_ids from logical to physical expert IDs using current placement.
    // topk_ids: [T, K] int64, modified in-place on GPU.
    void reroute_sparse(const torch::Tensor& l2p,
                        const torch::Tensor& counts,
                        const std::optional<torch::Tensor>& prefix,
                        torch::Tensor& topk_ids);

    // Expand logical routing to physical routing in dense [T, L] form.
    std::tuple<torch::Tensor, torch::Tensor> dense_reroute_forward(const torch::Tensor& l2p,
                                                                   const torch::Tensor& counts,
                                                                   const std::optional<torch::Tensor>& prefix,
                                                                   torch::Tensor& probs,
                                                                   torch::Tensor& routing_map);

    torch::Tensor dense_reroute_backward(const torch::Tensor& l2p,
                                         const torch::Tensor& counts,
                                         torch::Tensor& grad_expanded_probs,
                                         torch::Tensor& routing_map,
                                         torch::Tensor& expanded_routing_map);

    torch::Stream get_comm_stream() const { return comm_stream; }
    void set_weight_sync_plan_mode(const int& plan_mode);
    void set_grad_reduce_deterministic(const bool& deterministic, const int& grad_reduce_num_sms);

    torch::Tensor get_local_replica_weight_buffer_tensor() const { return local_replica_weight_buffer_tensor; }
    torch::Tensor get_local_replica_fc1_weight_buffer_tensor() const { return local_replica_fc1_weight_buffer_tensor; }
    torch::Tensor get_local_replica_fc2_weight_buffer_tensor() const { return local_replica_fc2_weight_buffer_tensor; }
    torch::Tensor get_local_replica_weight_scale_buffer_tensor() const {
        return local_replica_weight_scale_buffer_tensor;
    }
    torch::Tensor get_local_replica_fc1_weight_scale_buffer_tensor() const {
        return local_replica_fc1_weight_scale_buffer_tensor;
    }
    torch::Tensor get_local_replica_fc2_weight_scale_buffer_tensor() const {
        return local_replica_fc2_weight_scale_buffer_tensor;
    }
    torch::Tensor get_local_replica_grad_buffer_tensor() const {
        EP_HOST_ASSERT(is_train && "Grad buffer not available in inference mode");
        return local_replica_grad_buffer_tensor;
    }
    torch::Tensor get_local_replica_fc1_grad_buffer_tensor() const {
        EP_HOST_ASSERT(is_train && "Grad buffer not available in inference mode");
        return local_replica_fc1_grad_buffer_tensor;
    }
    torch::Tensor get_local_replica_fc2_grad_buffer_tensor() const {
        EP_HOST_ASSERT(is_train && "Grad buffer not available in inference mode");
        return local_replica_fc2_grad_buffer_tensor;
    }
    torch::Tensor get_global_logical_expert_loads_tensor() const { return global_logical_expert_loads_tensor; };

    torch::Tensor get_local_expert_loads_tensor() const { return local_expert_loads_tensor; }
    torch::Tensor get_expert_loads_per_rank_tensor() const { return expert_loads_per_rank_tensor; }
};

static void register_apis(pybind11::module_& m) {
    m.def("get_replica_buffer_layout", &get_replica_buffer_layout);
    m.def("nvl_all_gather_loads", [](torch::Tensor output, torch::Tensor input, torch::Tensor peers, int rank) {
        EP_HOST_ASSERT(input.is_cuda() && input.scalar_type() == torch::kInt32 && input.dim() == 1);
        EP_HOST_ASSERT(output.device() == input.device() && output.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(peers.device() == input.device() && peers.scalar_type() == torch::kInt64 && peers.dim() == 1);
        EP_HOST_ASSERT(input.is_contiguous() && output.is_contiguous() && peers.is_contiguous());
        EP_HOST_ASSERT(rank >= 0 && rank < peers.numel() && peers.numel() <= 256);
        EP_HOST_ASSERT(input.numel() > 0 && output.dim() == 2 && output.size(0) == peers.numel() &&
                       output.size(1) == input.numel());
        const at::cuda::CUDAGuard guard(input.device());
        kernels::nvl_all_gather_loads(output.data_ptr<int32_t>(),
                                      input.data_ptr<int32_t>(),
                                      reinterpret_cast<int32_t**>(peers.data_ptr<int64_t>()),
                                      rank,
                                      peers.numel(),
                                      input.numel(),
                                      at::cuda::getCurrentCUDAStream().stream());
    });
    m.def("nvl_barrier", [](torch::Tensor peers, int rank, int channel) {
        EP_HOST_ASSERT(peers.is_cuda() && peers.scalar_type() == torch::kInt64 && peers.dim() == 1 &&
                       peers.is_contiguous());
        EP_HOST_ASSERT(rank >= 0 && rank < peers.numel() && peers.numel() <= kernels::kMaxNvlDomainSize);
        const at::cuda::CUDAGuard guard(peers.device());
        kernels::nvl_barrier(reinterpret_cast<int32_t**>(peers.data_ptr<int64_t>()),
                             rank,
                             peers.numel(),
                             channel,
                             at::cuda::getCurrentCUDAStream().stream());
    });
    pybind11::class_<Manager>(m, "Manager")
        .def(pybind11::init<int,
                            int,
                            int,
                            int,
                            int,
                            int64_t,
                            int64_t,
                            int,
                            int,
                            int64_t,
                            int64_t,
                            int,
                            bool,
                            bool,
                            bool,
                            float,
                            bool,
                            int32_t,
                            bool,
                            float,
                            int,
                            bool,
                            int,
                            bool,
                            int,
                            int,
                            int,
                            int,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor,
                            torch::Tensor>(),
             pybind11::arg("rank_idx"),
             pybind11::arg("num_ranks"),
             pybind11::arg("num_nvl_ranks"),
             pybind11::arg("num_local_master_experts"),
             pybind11::arg("num_local_redundant_experts"),
             pybind11::arg("expert_fc1_numel"),
             pybind11::arg("expert_fc2_numel"),
             pybind11::arg("weight_data_element_bytes"),
             pybind11::arg("weight_scale_element_bytes"),
             pybind11::arg("expert_fc1_weight_scale_numel"),
             pybind11::arg("expert_fc2_weight_scale_numel"),
             pybind11::arg("grad_element_bytes"),
             pybind11::arg("is_train"),
             pybind11::arg("explicitly_destroy"),
             pybind11::arg("legacy_placement") = false,
             pybind11::arg("balance_threshold") = 1.0f,
             pybind11::arg("quota_locality_aware") = true,
             pybind11::arg("quota_min_tokens_per_replica") = 1,
             pybind11::arg("quota_allow_zero_master_quota") = true,
             pybind11::arg("quota_oracle_eps") = 0.01f,
             pybind11::arg("quota_kernel_stage") = 1,
             pybind11::arg("quota_reroute_interleave") = true,
             pybind11::arg("grad_reduce_num_sms") = 24,
             pybind11::arg("grad_reduce_deterministic") = true,
             pybind11::arg("weight_sync_plan_mode") = static_cast<int>(kernels::WeightSyncPlanMode::kAdaptive),
             pybind11::arg("weight_sync_relay_min_replicas") = 4,
             pybind11::arg("weight_sync_relay_max_relays") = 8,
             pybind11::arg("weight_sync_relay_min_fanout_gain") = 2,
             pybind11::arg("local_replica_weight_buffer_external") = torch::Tensor(),
             pybind11::arg("local_replica_weight_scale_buffer_external") = torch::Tensor(),
             pybind11::arg("local_weight_sync_ready_flags_external") = torch::Tensor(),
             pybind11::arg("local_replica_grad_buffer_external") = torch::Tensor(),
             pybind11::arg("remote_weight_ptrs_external") = torch::Tensor(),
             pybind11::arg("remote_weight_scale_ptrs_external") = torch::Tensor(),
             pybind11::arg("remote_grad_ptrs_external") = torch::Tensor(),
             pybind11::arg("remote_ready_ptrs_external") = torch::Tensor(),
             pybind11::arg("local_barrier_signals_external") = torch::Tensor(),
             pybind11::arg("remote_barrier_ptrs_external") = torch::Tensor())
        .def("destroy", &Manager::destroy)
        .def("is_available", &Manager::is_available)
        .def("compute_local_loads", &Manager::compute_local_loads)
        .def("compute_local_loads_sparse", &Manager::compute_local_loads_sparse)
        .def("solve_placement", &Manager::solve_placement)
        .def("solve_placement_legacy", &Manager::solve_placement_legacy)
        .def("reroute_sparse", &Manager::reroute_sparse)
        .def("dense_reroute_forward", &Manager::dense_reroute_forward)
        .def("dense_reroute_backward", &Manager::dense_reroute_backward)
        .def("grad_reduce",
             &Manager::grad_reduce,
             pybind11::arg("placement"),
             pybind11::arg("local_master_fc1_grad_ptr_tensor"),
             pybind11::arg("local_master_fc2_grad_ptr_tensor"),
             pybind11::arg("previous_event"),
             pybind11::arg("async_finish"))
        .def("weight_sync",
             &Manager::weight_sync,
             pybind11::arg("placement"),
             pybind11::arg("local_master_fc1_weight_ptr_tensor"),
             pybind11::arg("local_master_fc2_weight_ptr_tensor"),
             pybind11::arg("local_master_fc1_weight_scale_ptr_tensor"),
             pybind11::arg("local_master_fc2_weight_scale_ptr_tensor"),
             pybind11::arg("previous_event"),
             pybind11::arg("async_finish"))
        .def("set_weight_sync_plan_mode", &Manager::set_weight_sync_plan_mode)
        .def("set_grad_reduce_deterministic", &Manager::set_grad_reduce_deterministic)
        .def("get_comm_stream", &Manager::get_comm_stream)
        .def("get_local_replica_weight_buffer_tensor", &Manager::get_local_replica_weight_buffer_tensor)
        .def("get_local_replica_fc1_weight_buffer_tensor", &Manager::get_local_replica_fc1_weight_buffer_tensor)
        .def("get_local_replica_fc2_weight_buffer_tensor", &Manager::get_local_replica_fc2_weight_buffer_tensor)
        .def("get_local_replica_weight_scale_buffer_tensor", &Manager::get_local_replica_weight_scale_buffer_tensor)
        .def("get_local_replica_fc1_weight_scale_buffer_tensor",
             &Manager::get_local_replica_fc1_weight_scale_buffer_tensor)
        .def("get_local_replica_fc2_weight_scale_buffer_tensor",
             &Manager::get_local_replica_fc2_weight_scale_buffer_tensor)
        .def("get_local_replica_grad_buffer_tensor", &Manager::get_local_replica_grad_buffer_tensor)
        .def("get_local_replica_fc1_grad_buffer_tensor", &Manager::get_local_replica_fc1_grad_buffer_tensor)
        .def("get_local_replica_fc2_grad_buffer_tensor", &Manager::get_local_replica_fc2_grad_buffer_tensor)
        .def("get_global_logical_expert_loads_tensor", &Manager::get_global_logical_expert_loads_tensor)
        .def("get_local_expert_loads_tensor", &Manager::get_local_expert_loads_tensor)
        .def("get_expert_loads_per_rank_tensor", &Manager::get_expert_loads_per_rank_tensor);

    m.def(
        "solve_placement_for_test",
        [](torch::Tensor expert_loads,
           torch::Tensor expert_loads_per_rank,
           int num_ranks,
           int num_local_master_experts,
           int num_local_redundant_experts,
           int num_nvl_ranks,
           bool legacy_placement,
           float balance_threshold,
           int32_t min_tokens_per_replica,
           bool allow_zero_master_quota,
           bool locality_aware,
           float oracle_eps,
           int kernel_stage,
           int rank_quota_source_rank) {
            EP_HOST_ASSERT(expert_loads.is_cuda() && expert_loads.dtype() == torch::kInt32);
            EP_HOST_ASSERT(expert_loads.dim() == 1);
            EP_HOST_ASSERT(num_ranks > 0 && num_nvl_ranks > 0 && num_ranks % num_nvl_ranks == 0);
            EP_HOST_ASSERT(num_local_master_experts > 0 && num_local_redundant_experts >= 0);
            const int num_global_logical_experts = expert_loads.size(0);
            EP_HOST_ASSERT(num_global_logical_experts == num_ranks * num_local_master_experts);
            const int num_local_physical_experts = num_local_master_experts + num_local_redundant_experts;
            const int num_global_physical_experts = num_ranks * num_local_physical_experts;
            auto opts = torch::TensorOptions().dtype(torch::kInt32).device(expert_loads.device());
            auto physical_to_logical_map = torch::empty({num_global_physical_experts}, opts);
            auto logical_to_physical_map = torch::empty({num_global_logical_experts, num_ranks}, opts);
            auto logical_replica_counts = torch::empty({num_global_logical_experts}, opts);
            auto logical_instance_quota = torch::empty({num_global_logical_experts, num_ranks}, opts);
            auto logical_instance_quota_prefix = torch::empty({num_global_logical_experts, num_ranks}, opts);
            auto rank_quota_prefix = torch::empty({num_global_logical_experts, num_ranks}, opts);
            auto stream = at::cuda::getCurrentCUDAStream();
            const int32_t* loads_per_rank_ptr = nullptr;
            if (expert_loads_per_rank.defined()) {
                EP_HOST_ASSERT(expert_loads_per_rank.is_cuda() && expert_loads_per_rank.dtype() == torch::kInt32);
                EP_HOST_ASSERT(expert_loads_per_rank.dim() == 2 && expert_loads_per_rank.size(0) == num_ranks &&
                               expert_loads_per_rank.size(1) == num_global_logical_experts);
                loads_per_rank_ptr = expert_loads_per_rank.data_ptr<int32_t>();
            }
            if (legacy_placement) {
                kernels::legacy::solve_placement(expert_loads.data_ptr<int32_t>(),
                                                 loads_per_rank_ptr,
                                                 physical_to_logical_map.data_ptr<int32_t>(),
                                                 logical_to_physical_map.data_ptr<int32_t>(),
                                                 logical_replica_counts.data_ptr<int32_t>(),
                                                 logical_instance_quota.data_ptr<int32_t>(),
                                                 logical_instance_quota_prefix.data_ptr<int32_t>(),
                                                 rank_quota_prefix.data_ptr<int32_t>(),
                                                 stream.stream(),
                                                 num_global_logical_experts,
                                                 num_ranks,
                                                 num_local_master_experts,
                                                 num_local_redundant_experts,
                                                 num_nvl_ranks,
                                                 num_ranks,
                                                 balance_threshold,
                                                 min_tokens_per_replica,
                                                 allow_zero_master_quota,
                                                 locality_aware,
                                                 oracle_eps,
                                                 kernel_stage);
            } else {
                EP_HOST_ASSERT(loads_per_rank_ptr != nullptr && "quota placement requires per-rank loads");
                kernels::solve_placement(expert_loads.data_ptr<int32_t>(),
                                         loads_per_rank_ptr,
                                         physical_to_logical_map.data_ptr<int32_t>(),
                                         logical_to_physical_map.data_ptr<int32_t>(),
                                         logical_replica_counts.data_ptr<int32_t>(),
                                         logical_instance_quota.data_ptr<int32_t>(),
                                         logical_instance_quota_prefix.data_ptr<int32_t>(),
                                         rank_quota_prefix.data_ptr<int32_t>(),
                                         stream.stream(),
                                         num_global_logical_experts,
                                         num_ranks,
                                         num_local_master_experts,
                                         num_local_redundant_experts,
                                         num_nvl_ranks,
                                         num_ranks,
                                         balance_threshold,
                                         min_tokens_per_replica,
                                         allow_zero_master_quota,
                                         locality_aware,
                                         oracle_eps,
                                         kernel_stage,
                                         rank_quota_source_rank);
            }
            return std::make_tuple(physical_to_logical_map,
                                   logical_to_physical_map,
                                   logical_replica_counts,
                                   logical_instance_quota,
                                   logical_instance_quota_prefix,
                                   rank_quota_prefix);
        },
        pybind11::arg("expert_loads"),
        pybind11::arg("expert_loads_per_rank"),
        pybind11::arg("num_ranks"),
        pybind11::arg("num_local_master_experts"),
        pybind11::arg("num_local_redundant_experts"),
        pybind11::arg("num_nvl_ranks"),
        pybind11::arg("legacy_placement") = false,
        pybind11::arg("balance_threshold") = 1.0f,
        pybind11::arg("min_tokens_per_replica") = 1,
        pybind11::arg("allow_zero_master_quota") = true,
        pybind11::arg("locality_aware") = true,
        pybind11::arg("oracle_eps") = 0.01f,
        pybind11::arg("kernel_stage") = 1,
        pybind11::arg("rank_quota_source_rank") = -1);

    m.def(
        "dense_reroute_for_test",
        [](torch::Tensor routing_map,
           torch::Tensor probs,
           torch::Tensor logical_to_physical_map,
           torch::Tensor logical_replica_counts,
           torch::Tensor rank_quota_prefix,
           int num_global_physical_experts,
           bool quota_reroute,
           bool interleave_by_rank_quota) {
            EP_HOST_ASSERT(routing_map.is_cuda() && routing_map.dtype() == torch::kBool);
            EP_HOST_ASSERT(probs.is_cuda() && probs.dtype() == torch::kFloat32);
            EP_HOST_ASSERT(logical_to_physical_map.is_cuda() && logical_to_physical_map.dtype() == torch::kInt32);
            EP_HOST_ASSERT(logical_replica_counts.is_cuda() && logical_replica_counts.dtype() == torch::kInt32);
            EP_HOST_ASSERT(rank_quota_prefix.is_cuda() && rank_quota_prefix.dtype() == torch::kInt32);
            EP_HOST_ASSERT(routing_map.dim() == 2 && probs.dim() == 2);
            EP_HOST_ASSERT(routing_map.size(0) == probs.size(0) && routing_map.size(1) == probs.size(1));
            EP_HOST_ASSERT(logical_to_physical_map.dim() == 2);
            EP_HOST_ASSERT(logical_replica_counts.dim() == 1);
            EP_HOST_ASSERT(rank_quota_prefix.dim() == 2);
            const int T = routing_map.size(0);
            const int L = routing_map.size(1);
            const int max_replicas = logical_to_physical_map.size(1);
            EP_HOST_ASSERT(logical_to_physical_map.size(0) == L);
            EP_HOST_ASSERT(logical_replica_counts.size(0) == L);
            EP_HOST_ASSERT(rank_quota_prefix.size(0) == L && rank_quota_prefix.size(1) == max_replicas);
            auto routing_contig = routing_map.contiguous();
            auto probs_contig = probs.contiguous();
            auto l2p_contig = logical_to_physical_map.contiguous();
            auto lcnts_contig = logical_replica_counts.contiguous();
            auto rank_quota_contig = rank_quota_prefix.contiguous();
            auto expanded_probs = torch::zeros({T, num_global_physical_experts},
                                               torch::TensorOptions().dtype(torch::kFloat32).device(probs.device()));
            auto expanded_routing_map = torch::zeros({T, num_global_physical_experts},
                                                     torch::TensorOptions().dtype(torch::kBool).device(probs.device()));
            const int num_tiles = (T + kernels::kDenseRerouteTileTokens - 1) / kernels::kDenseRerouteTileTokens;
            auto tile_counts = torch::empty({static_cast<int64_t>(L) * num_tiles},
                                            torch::TensorOptions().dtype(torch::kInt32).device(probs.device()));
            auto stream = at::cuda::getCurrentCUDAStream();
            if (quota_reroute) {
                kernels::run_dense_reroute_forward_quota(routing_contig.data_ptr<bool>(),
                                                         probs_contig.data_ptr<float>(),
                                                         l2p_contig.data_ptr<int32_t>(),
                                                         lcnts_contig.data_ptr<int32_t>(),
                                                         rank_quota_contig.data_ptr<int32_t>(),
                                                         expanded_routing_map.data_ptr<bool>(),
                                                         expanded_probs.data_ptr<float>(),
                                                         tile_counts.data_ptr<int32_t>(),
                                                         T,
                                                         L,
                                                         num_global_physical_experts,
                                                         max_replicas,
                                                         interleave_by_rank_quota,
                                                         stream.stream());
            } else {
                kernels::run_dense_reroute_forward_round_robin(routing_contig.data_ptr<bool>(),
                                                               probs_contig.data_ptr<float>(),
                                                               l2p_contig.data_ptr<int32_t>(),
                                                               lcnts_contig.data_ptr<int32_t>(),
                                                               expanded_routing_map.data_ptr<bool>(),
                                                               expanded_probs.data_ptr<float>(),
                                                               tile_counts.data_ptr<int32_t>(),
                                                               T,
                                                               L,
                                                               num_global_physical_experts,
                                                               max_replicas,
                                                               stream.stream());
            }
            return std::make_tuple(expanded_probs, expanded_routing_map);
        },
        pybind11::arg("routing_map"),
        pybind11::arg("probs"),
        pybind11::arg("logical_to_physical_map"),
        pybind11::arg("logical_replica_counts"),
        pybind11::arg("rank_quota_prefix"),
        pybind11::arg("num_global_physical_experts"),
        pybind11::arg("quota_reroute") = true,
        pybind11::arg("interleave_by_rank_quota") = true);
}

}  // namespace ultra_ep
