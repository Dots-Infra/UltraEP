#include "ultra_ep.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdio>

namespace ultra_ep {

namespace {

int64_t checked_num_bytes(const int64_t numel, const int elem_bytes) {
    EP_HOST_ASSERT(numel >= 0);
    EP_HOST_ASSERT(elem_bytes > 0);
    return numel * static_cast<int64_t>(elem_bytes);
}

int64_t align_up_bytes(const int64_t value, const int64_t alignment) {
    EP_HOST_ASSERT(value >= 0 && alignment > 0);
    return ((value + alignment - 1) / alignment) * alignment;
}

template <typename T>
void copy_remote_pointer_table(const torch::Tensor& table, T**& device_table, const int num_nvl_ranks) {
    EP_HOST_ASSERT(table.defined() && !table.is_cuda() && table.dtype() == torch::kInt64 && table.is_contiguous() &&
                   table.dim() == 1 && table.numel() == num_nvl_ranks);
    T* host_table[kernels::kMaxNvlDomainSize] = {};
    const auto* values = table.data_ptr<int64_t>();
    for (int rank = 0; rank < num_nvl_ranks; ++rank) {
        EP_HOST_ASSERT(values[rank] != 0 && "Symmetric Memory returned a null peer pointer");
        host_table[rank] = reinterpret_cast<T*>(static_cast<uintptr_t>(values[rank]));
    }
    CUDA_RUNTIME_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_table), sizeof(host_table)));
    CUDA_RUNTIME_CHECK(cudaMemcpy(device_table, host_table, sizeof(host_table), cudaMemcpyHostToDevice));
}

void fill_task_build_config(kernels::TaskBuildConfig& config,
                            int rank_idx,
                            int nvl_rank_idx,
                            int num_nvl_ranks,
                            int num_ranks,
                            int num_local_master_experts,
                            int num_local_physical_experts,
                            int num_local_redundant_experts,
                            int64_t expert_fc1_numel,
                            int64_t expert_fc2_numel,
                            int64_t expert_total_numel,
                            int64_t expert_fc1_weight_scale_numel,
                            int64_t expert_fc2_weight_scale_numel,
                            int64_t expert_weight_scale_total_numel,
                            int64_t expert_fc1_weight_scale_bytes,
                            int64_t expert_fc2_weight_scale_bytes,
                            int64_t expert_weight_scale_fc2_offset_bytes,
                            int64_t expert_weight_scale_stride_bytes,
                            int weight_data_element_bytes,
                            int weight_scale_element_bytes,
                            int weight_sync_plan_mode,
                            int weight_sync_relay_min_replicas,
                            int weight_sync_relay_max_relays,
                            int weight_sync_relay_min_fanout_gain) {
    config = {};
    config.rank_idx = rank_idx;
    config.nvl_rank_idx = nvl_rank_idx;
    config.num_nvl_ranks = num_nvl_ranks;
    config.num_local_master_experts = num_local_master_experts;
    config.num_local_physical_experts = num_local_physical_experts;
    config.num_local_redundant_experts = num_local_redundant_experts;
    config.expert_fc1_numel = expert_fc1_numel;
    config.expert_fc2_numel = expert_fc2_numel;
    config.expert_total_numel = expert_total_numel;
    config.expert_fc1_weight_scale_numel = expert_fc1_weight_scale_numel;
    config.expert_fc2_weight_scale_numel = expert_fc2_weight_scale_numel;
    config.expert_weight_scale_total_numel = expert_weight_scale_total_numel;
    config.expert_fc1_weight_scale_bytes = expert_fc1_weight_scale_bytes;
    config.expert_fc2_weight_scale_bytes = expert_fc2_weight_scale_bytes;
    config.expert_weight_scale_fc2_offset_bytes = expert_weight_scale_fc2_offset_bytes;
    config.expert_weight_scale_stride_bytes = expert_weight_scale_stride_bytes;
    config.weight_data_element_bytes = weight_data_element_bytes;
    config.weight_scale_element_bytes = weight_scale_element_bytes;
    config.max_replicas_dim = num_ranks;
    config.weight_sync_plan_mode = weight_sync_plan_mode;
    config.weight_sync_relay_min_replicas = weight_sync_relay_min_replicas;
    config.weight_sync_relay_max_relays = weight_sync_relay_max_relays;
    config.weight_sync_relay_min_fanout_gain = weight_sync_relay_min_fanout_gain;
}

int weight_sync_num_shards(const int64_t expert_weight_scale_total_numel) {
    return expert_weight_scale_total_numel > 0 ? 4 : 2;
}

int weight_sync_chunks_for_shards(int64_t expert_fc1_numel,
                                  int64_t expert_fc2_numel,
                                  int64_t expert_fc1_weight_scale_bytes,
                                  int64_t expert_fc2_weight_scale_bytes,
                                  int weight_data_element_bytes) {
    return kernels::weight_sync_num_chunks(
               static_cast<size_t>(checked_num_bytes(expert_fc1_numel, weight_data_element_bytes))) +
        kernels::weight_sync_num_chunks(
               static_cast<size_t>(checked_num_bytes(expert_fc2_numel, weight_data_element_bytes))) +
        kernels::weight_sync_num_chunks(static_cast<size_t>(expert_fc1_weight_scale_bytes)) +
        kernels::weight_sync_num_chunks(static_cast<size_t>(expert_fc2_weight_scale_bytes));
}

int weight_sync_tiles_for_shards(int64_t expert_fc1_numel,
                                 int64_t expert_fc2_numel,
                                 int64_t expert_fc1_weight_scale_bytes,
                                 int64_t expert_fc2_weight_scale_bytes,
                                 int weight_data_element_bytes) {
    return kernels::weight_sync_num_tiles(
               static_cast<size_t>(checked_num_bytes(expert_fc1_numel, weight_data_element_bytes))) +
        kernels::weight_sync_num_tiles(
               static_cast<size_t>(checked_num_bytes(expert_fc2_numel, weight_data_element_bytes))) +
        kernels::weight_sync_num_tiles(static_cast<size_t>(expert_fc1_weight_scale_bytes)) +
        kernels::weight_sync_num_tiles(static_cast<size_t>(expert_fc2_weight_scale_bytes));
}

int max_weight_sync_chunks_per_shard(int64_t expert_fc1_numel,
                                     int64_t expert_fc2_numel,
                                     int64_t expert_fc1_weight_scale_bytes,
                                     int64_t expert_fc2_weight_scale_bytes,
                                     int weight_data_element_bytes) {
    int max_chunks = 0;
    const int chunks[4] = {
        kernels::weight_sync_num_chunks(
            static_cast<size_t>(checked_num_bytes(expert_fc1_numel, weight_data_element_bytes))),
        kernels::weight_sync_num_chunks(
            static_cast<size_t>(checked_num_bytes(expert_fc2_numel, weight_data_element_bytes))),
        kernels::weight_sync_num_chunks(static_cast<size_t>(expert_fc1_weight_scale_bytes)),
        kernels::weight_sync_num_chunks(static_cast<size_t>(expert_fc2_weight_scale_bytes)),
    };
    for (int value : chunks) {
        max_chunks = std::max(max_chunks, value);
    }
    return max_chunks;
}

}  // namespace

std::tuple<int64_t, int64_t, int64_t> get_replica_buffer_layout(int64_t fc1_numel,
                                                                int64_t fc2_numel,
                                                                int weight_bytes,
                                                                int64_t fc1_scale_numel,
                                                                int64_t fc2_scale_numel,
                                                                int scale_bytes) {
    const auto fc1_bytes = checked_num_bytes(fc1_scale_numel, scale_bytes);
    const auto fc2_bytes = checked_num_bytes(fc2_scale_numel, scale_bytes);
    const auto fc2_offset = align_up_bytes(fc1_bytes, kernels::kNumTMAAlignBytes);
    const auto scale_stride = align_up_bytes(fc2_offset + fc2_bytes, kernels::kNumTMAAlignBytes);
    const auto flags_per_expert = static_cast<int64_t>(weight_sync_num_shards(fc1_scale_numel + fc2_scale_numel)) *
        max_weight_sync_chunks_per_shard(fc1_numel, fc2_numel, fc1_bytes, fc2_bytes, weight_bytes);
    return {fc2_offset, scale_stride, flags_per_expert};
}

// ============================================================================
// Manager
// ============================================================================

Manager::Manager(const int& rank_idx,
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
                 const bool& legacy_placement,
                 const float& balance_threshold,
                 const bool& quota_locality_aware,
                 const int32_t& quota_min_tokens_per_replica,
                 const bool& quota_allow_zero_master_quota,
                 const float& quota_oracle_eps,
                 const int& quota_kernel_stage,
                 const bool& quota_reroute_interleave,
                 const int& grad_reduce_num_sms,
                 const bool& grad_reduce_deterministic,
                 const int& weight_sync_plan_mode,
                 const int& weight_sync_relay_min_replicas,
                 const int& weight_sync_relay_max_relays,
                 const int& weight_sync_relay_min_fanout_gain,
                 const torch::Tensor& local_replica_weight_buffer_external,
                 const torch::Tensor& local_replica_weight_scale_buffer_external,
                 const torch::Tensor& local_weight_sync_ready_flags_external,
                 const torch::Tensor& local_replica_grad_buffer_external,
                 const torch::Tensor& remote_weight_ptrs_external,
                 const torch::Tensor& remote_weight_scale_ptrs_external,
                 const torch::Tensor& remote_grad_ptrs_external,
                 const torch::Tensor& remote_ready_ptrs_external,
                 const torch::Tensor& local_barrier_signals_external,
                 const torch::Tensor& remote_barrier_ptrs_external)
    : rank_idx(rank_idx),
      num_ranks(num_ranks),
      num_nvl_ranks(num_nvl_ranks),
      num_local_master_experts(num_local_master_experts),
      num_local_redundant_experts(num_local_redundant_experts),
      num_local_physical_experts(num_local_master_experts + num_local_redundant_experts),
      expert_fc1_numel(expert_fc1_numel),
      expert_fc2_numel(expert_fc2_numel),
      expert_total_numel(expert_fc1_numel + expert_fc2_numel),
      expert_fc1_weight_scale_numel(expert_fc1_weight_scale_numel),
      expert_fc2_weight_scale_numel(expert_fc2_weight_scale_numel),
      expert_weight_scale_total_numel(expert_fc1_weight_scale_numel + expert_fc2_weight_scale_numel),
      expert_fc1_weight_scale_bytes(0),
      expert_fc2_weight_scale_bytes(0),
      expert_weight_scale_fc2_offset_bytes(0),
      expert_weight_scale_stride_bytes(0),
      weight_data_element_bytes(weight_data_element_bytes),
      weight_scale_element_bytes(weight_scale_element_bytes),
      grad_element_bytes(grad_element_bytes),
      is_train(is_train),
      explicitly_destroy(explicitly_destroy),
      legacy_placement_(legacy_placement),
      quota_locality_aware_(quota_locality_aware),
      quota_min_tokens_per_replica_(quota_min_tokens_per_replica),
      quota_allow_zero_master_quota_(quota_allow_zero_master_quota),
      quota_oracle_eps_(quota_oracle_eps),
      quota_kernel_stage_(quota_kernel_stage),
      quota_reroute_interleave_(quota_reroute_interleave),
      grad_reduce_num_sms_(grad_reduce_num_sms),
      grad_reduce_deterministic_(grad_reduce_deterministic),
      weight_sync_plan_mode_(weight_sync_plan_mode),
      weight_sync_relay_min_replicas_(weight_sync_relay_min_replicas),
      weight_sync_relay_max_relays_(weight_sync_relay_max_relays),
      weight_sync_relay_min_fanout_gain_(weight_sync_relay_min_fanout_gain),
      balance_threshold_(balance_threshold),
      comm_stream(at::cuda::getStreamFromPool(true)),
      relay_stream(at::cuda::getStreamFromPool(true))

{
    // Topology and device checks
    EP_HOST_ASSERT(rank_idx >= 0 && rank_idx < num_ranks);
    EP_HOST_ASSERT(num_ranks > 0 && num_nvl_ranks > 0);
    EP_HOST_ASSERT(num_nvl_ranks <= kernels::kMaxNvlDomainSize);
    EP_HOST_ASSERT(num_ranks % num_nvl_ranks == 0);
    nvl_rank_idx = rank_idx % num_nvl_ranks;
    device_id = at::cuda::current_device();
    cudaDeviceProp device_prop = {};
    CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&device_prop, device_id));
    num_device_sms = device_prop.multiProcessorCount;

    // Common checks
    EP_HOST_ASSERT(weight_data_element_bytes > 0);
    EP_HOST_ASSERT(weight_scale_element_bytes > 0);
    EP_HOST_ASSERT(grad_element_bytes == static_cast<int>(sizeof(float)) &&
                   "UltraEP currently supports only fp32 gradients");
    EP_HOST_ASSERT(expert_fc1_numel >= 0 && expert_fc2_numel >= 0);
    EP_HOST_ASSERT(expert_fc1_weight_scale_numel >= 0 && expert_fc2_weight_scale_numel >= 0);
    const int64_t expert_fc1_weight_bytes = checked_num_bytes(expert_fc1_numel, weight_data_element_bytes);
    const int64_t expert_fc2_weight_bytes = checked_num_bytes(expert_fc2_numel, weight_data_element_bytes);
    EP_HOST_ASSERT(expert_fc1_weight_bytes % kernels::kNumTMAAlignBytes == 0 &&
                   "fc1 weight shard bytes must be 16-byte aligned for TMA weight_sync");
    EP_HOST_ASSERT(expert_fc2_weight_bytes % kernels::kNumTMAAlignBytes == 0 &&
                   "fc2 weight shard bytes must be 16-byte aligned for TMA weight_sync");
    expert_fc1_weight_scale_bytes = checked_num_bytes(expert_fc1_weight_scale_numel, weight_scale_element_bytes);
    expert_fc2_weight_scale_bytes = checked_num_bytes(expert_fc2_weight_scale_numel, weight_scale_element_bytes);
    int64_t ready_flags_per_expert;
    std::tie(expert_weight_scale_fc2_offset_bytes, expert_weight_scale_stride_bytes, ready_flags_per_expert) =
        get_replica_buffer_layout(expert_fc1_numel,
                                  expert_fc2_numel,
                                  weight_data_element_bytes,
                                  expert_fc1_weight_scale_numel,
                                  expert_fc2_weight_scale_numel,
                                  weight_scale_element_bytes);
    EP_HOST_ASSERT(weight_sync_plan_mode_ >= static_cast<int>(kernels::WeightSyncPlanMode::kDirect) &&
                   weight_sync_plan_mode_ <= static_cast<int>(kernels::WeightSyncPlanMode::kForceRelay));
    EP_HOST_ASSERT(weight_sync_relay_min_replicas_ >= 0);
    EP_HOST_ASSERT(weight_sync_relay_max_relays_ >= 1);
    EP_HOST_ASSERT(weight_sync_relay_min_fanout_gain_ >= 0);
    EP_HOST_ASSERT(grad_reduce_num_sms_ > 0);
    EP_HOST_ASSERT(grad_reduce_num_sms_ % 2 == 0 && "grad_reduce_num_sms must be even");
    grad_reduce_num_sms_ = std::min(grad_reduce_num_sms_, num_device_sms);
    EP_HOST_ASSERT((quota_kernel_stage_ == 0 || quota_kernel_stage_ == 1) &&
                   "quota kernel_stage supports only {0,1}; stage 2/3 has been removed");
    num_global_physical_experts = num_local_physical_experts * num_ranks;
    num_global_logical_experts = num_local_master_experts * num_ranks;
    _weight_sync_task_capacity = num_local_physical_experts *
        weight_sync_chunks_for_shards(expert_fc1_numel,
                                      expert_fc2_numel,
                                      expert_fc1_weight_scale_bytes,
                                      expert_fc2_weight_scale_bytes,
                                      weight_data_element_bytes);

    const int64_t expert_total_weight_bytes = checked_num_bytes(expert_total_numel, weight_data_element_bytes);
    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::Device(torch::kCUDA, device_id));
    auto validate_cuda_tensor = [&](const torch::Tensor& tensor, torch::ScalarType dtype) {
        EP_HOST_ASSERT(tensor.defined() && tensor.is_cuda() && tensor.dtype() == dtype && tensor.is_contiguous());
        EP_HOST_ASSERT(tensor.device().index() == device_id && "Symmetric buffers must use the manager's CUDA device");
    };

    // The Python side allocates and rendezvouses these buffers with
    // torch.distributed._symmetric_memory.  C++ only keeps tensor references and
    // extracts local/remote addresses; it never owns or frees the allocations.
    validate_cuda_tensor(local_replica_weight_buffer_external, torch::kUInt8);
    EP_HOST_ASSERT(local_replica_weight_buffer_external.dim() == 2 &&
                   local_replica_weight_buffer_external.size(0) == num_local_redundant_experts &&
                   local_replica_weight_buffer_external.size(1) == expert_total_weight_bytes);
    local_replica_weight_buffer_tensor = local_replica_weight_buffer_external;
    local_replica_weight_buffer = local_replica_weight_buffer_tensor.data_ptr();
    local_replica_fc1_weight_buffer_tensor = local_replica_weight_buffer_tensor.narrow(1, 0, expert_fc1_weight_bytes);
    local_replica_fc2_weight_buffer_tensor =
        local_replica_weight_buffer_tensor.narrow(1, expert_fc1_weight_bytes, expert_fc2_weight_bytes);

    if (expert_weight_scale_total_numel > 0) {
        validate_cuda_tensor(local_replica_weight_scale_buffer_external, torch::kUInt8);
        EP_HOST_ASSERT(local_replica_weight_scale_buffer_external.dim() == 2 &&
                       local_replica_weight_scale_buffer_external.size(0) == num_local_redundant_experts &&
                       local_replica_weight_scale_buffer_external.size(1) == expert_weight_scale_stride_bytes);
        local_replica_weight_scale_buffer_tensor = local_replica_weight_scale_buffer_external;
        local_replica_weight_scale_buffer = local_replica_weight_scale_buffer_tensor.data_ptr();
        local_replica_fc1_weight_scale_buffer_tensor =
            local_replica_weight_scale_buffer_tensor.narrow(1, 0, expert_fc1_weight_scale_bytes);
        local_replica_fc2_weight_scale_buffer_tensor = local_replica_weight_scale_buffer_tensor.narrow(
            1, expert_weight_scale_fc2_offset_bytes, expert_fc2_weight_scale_bytes);
    } else {
        local_replica_weight_scale_buffer_tensor = torch::empty({num_local_redundant_experts, 0}, byte_opts);
        local_replica_fc1_weight_scale_buffer_tensor = local_replica_weight_scale_buffer_tensor;
        local_replica_fc2_weight_scale_buffer_tensor = local_replica_weight_scale_buffer_tensor;
    }

    local_ready_flag_count = num_local_redundant_experts * ready_flags_per_expert;
    validate_cuda_tensor(local_weight_sync_ready_flags_external, torch::kUInt64);
    EP_HOST_ASSERT(local_weight_sync_ready_flags_external.dim() == 1 &&
                   local_weight_sync_ready_flags_external.numel() >= std::max<int64_t>(local_ready_flag_count, 1));
    local_weight_sync_ready_flags = local_weight_sync_ready_flags_external.data_ptr<uint64_t>();
    CUDA_RUNTIME_CHECK(
        cudaMemset(local_weight_sync_ready_flags, 0, std::max<int64_t>(local_ready_flag_count, 1) * sizeof(uint64_t)));

    // Grad buffer only needed for training
    if (is_train) {
        validate_cuda_tensor(local_replica_grad_buffer_external, torch::kFloat32);
        EP_HOST_ASSERT(local_replica_grad_buffer_external.dim() == 2 &&
                       local_replica_grad_buffer_external.size(0) == num_local_redundant_experts &&
                       local_replica_grad_buffer_external.size(1) == expert_total_numel);
        local_replica_grad_buffer_tensor = local_replica_grad_buffer_external;
        local_replica_fc1_grad_buffer_tensor = local_replica_grad_buffer_tensor.narrow(1, 0, expert_fc1_numel);
        local_replica_fc2_grad_buffer_tensor =
            local_replica_grad_buffer_tensor.narrow(1, expert_fc1_numel, expert_fc2_numel);
        local_replica_grad_buffer_tensor.zero_();
    } else {
        local_replica_grad_buffer_tensor = torch::empty(
            {0}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::Device(torch::kCUDA, device_id)));
    }

    copy_remote_pointer_table(remote_weight_ptrs_external, _remote_weight_ptrs, num_nvl_ranks);
    if (expert_weight_scale_total_numel > 0) {
        copy_remote_pointer_table(remote_weight_scale_ptrs_external, _remote_weight_scale_ptrs, num_nvl_ranks);
    }
    if (is_train) {
        copy_remote_pointer_table(remote_grad_ptrs_external, _remote_grad_ptrs, num_nvl_ranks);
    }
    copy_remote_pointer_table(remote_ready_ptrs_external, _remote_ready_flag_ptrs, num_nvl_ranks);

    // NVLink-domain lifetime barrier signals, one slot per (channel, peer).
    validate_cuda_tensor(local_barrier_signals_external, torch::kInt32);
    EP_HOST_ASSERT(local_barrier_signals_external.numel() >= kernels::kNumLifetimeBarrierChannels * num_nvl_ranks);
    local_barrier_signals_tensor = local_barrier_signals_external;
    local_barrier_signals = local_barrier_signals_tensor.data_ptr<int32_t>();
    CUDA_RUNTIME_CHECK(
        cudaMemset(local_barrier_signals, 0, kernels::kNumLifetimeBarrierChannels * num_nvl_ranks * sizeof(int32_t)));
    copy_remote_pointer_table(remote_barrier_ptrs_external, _remote_barrier_signal_ptrs, num_nvl_ranks);

    // Allocate intermediate buffers for task-build and persistent kernels.
    // Two shards per replica. Each peer can host each of our masters at most once.
    const int grad_task_capacity =
        std::max(1, 2 * (num_nvl_ranks - 1) * std::min(num_local_master_experts, num_local_redundant_experts));
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_grad_reduce_tasks, grad_task_capacity * sizeof(kernels::GradReduceTask)));
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_global_task_or_tile_counter, sizeof(int)));
    const int shared_task_capacity = std::max(grad_task_capacity, _weight_sync_task_capacity);
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_task_tile_offsets, (shared_task_capacity + 1) * sizeof(int)));

    CUDA_RUNTIME_CHECK(
        cudaMalloc((void**)&_weight_sync_tasks, _weight_sync_task_capacity * sizeof(kernels::WeightSyncTask)));
    CUDA_RUNTIME_CHECK(
        cudaMalloc((void**)&_weight_sync_task_remaining_tiles, _weight_sync_task_capacity * sizeof(int)));
    CUDA_RUNTIME_CHECK(
        cudaMalloc((void**)&_relay_weight_sync_tasks, _weight_sync_task_capacity * sizeof(kernels::WeightSyncTask)));
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_relay_task_tile_offsets, (_weight_sync_task_capacity + 1) * sizeof(int)));
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_relay_task_metadata, 2 * sizeof(int)));
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_relay_global_tile_counter, sizeof(int)));
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_task_metadata, 2 * sizeof(int)));

    kernels::TaskBuildConfig config_cpu = {};
    fill_task_build_config(config_cpu,
                           rank_idx,
                           nvl_rank_idx,
                           num_nvl_ranks,
                           num_ranks,
                           num_local_master_experts,
                           num_local_physical_experts,
                           num_local_redundant_experts,
                           expert_fc1_numel,
                           expert_fc2_numel,
                           expert_total_numel,
                           expert_fc1_weight_scale_numel,
                           expert_fc2_weight_scale_numel,
                           expert_weight_scale_total_numel,
                           expert_fc1_weight_scale_bytes,
                           expert_fc2_weight_scale_bytes,
                           expert_weight_scale_fc2_offset_bytes,
                           expert_weight_scale_stride_bytes,
                           weight_data_element_bytes,
                           weight_scale_element_bytes,
                           weight_sync_plan_mode_,
                           weight_sync_relay_min_replicas_,
                           weight_sync_relay_max_relays_,
                           weight_sync_relay_min_fanout_gain_);
    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_task_build_config, sizeof(kernels::TaskBuildConfig)));
    CUDA_RUNTIME_CHECK(
        cudaMemcpy(_task_build_config, &config_cpu, sizeof(kernels::TaskBuildConfig), cudaMemcpyHostToDevice));

    const int max_stage_tiles_per_expert = weight_sync_tiles_for_shards(expert_fc1_numel,
                                                                        expert_fc2_numel,
                                                                        expert_fc1_weight_scale_bytes,
                                                                        expert_fc2_weight_scale_bytes,
                                                                        weight_data_element_bytes);
    _max_ws_total_tiles = num_local_physical_experts * max_stage_tiles_per_expert;

    CUDA_RUNTIME_CHECK(cudaMalloc((void**)&_reroute_sparse_counters, num_global_logical_experts * sizeof(int)));

    auto placement_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::Device(torch::kCUDA, device_id));
    global_logical_expert_loads_tensor = torch::empty({num_global_logical_experts}, placement_opts);
    local_expert_loads_tensor = torch::empty({num_global_logical_experts}, placement_opts);
    expert_loads_per_rank_tensor = torch::empty({num_ranks, num_global_logical_experts}, placement_opts);
    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));

    // Ready to use.  Symmetric Memory handles and ownership stay on the Python
    // side; C++ has retained the local tensor views and device pointer tables.
    _available = true;
}

Manager::~Manager() noexcept(false) {
    if (!explicitly_destroy) {
        if (_available) {
            destroy();
        }
    } else if (_available) {
        printf("WARNING: destroy() was not called before UltraEP manager destruction, which can leak resources.\n");
        fflush(stdout);
    }
}

void Manager::destroy() {
    EP_HOST_ASSERT(is_available());

    // The Python owner must keep symmetric allocations alive until this point.
    // C++ only releases its Tensor references after all local work is complete.
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    local_replica_weight_buffer = nullptr;
    local_replica_weight_scale_buffer = nullptr;
    local_weight_sync_ready_flags = nullptr;
    local_replica_weight_buffer_tensor = torch::Tensor();
    local_replica_fc1_weight_buffer_tensor = torch::Tensor();
    local_replica_fc2_weight_buffer_tensor = torch::Tensor();
    local_replica_weight_scale_buffer_tensor = torch::Tensor();
    local_replica_fc1_weight_scale_buffer_tensor = torch::Tensor();
    local_replica_fc2_weight_scale_buffer_tensor = torch::Tensor();
    local_replica_grad_buffer_tensor = torch::Tensor();
    local_replica_fc1_grad_buffer_tensor = torch::Tensor();
    local_replica_fc2_grad_buffer_tensor = torch::Tensor();
    global_logical_expert_loads_tensor = torch::Tensor();
    local_expert_loads_tensor = torch::Tensor();
    expert_loads_per_rank_tensor = torch::Tensor();

    // Free intermediate CUDA buffers
    CUDA_RUNTIME_CHECK(cudaFree(_grad_reduce_tasks));
    CUDA_RUNTIME_CHECK(cudaFree(_global_task_or_tile_counter));
    CUDA_RUNTIME_CHECK(cudaFree(_task_tile_offsets));
    _grad_reduce_tasks = nullptr;
    _global_task_or_tile_counter = nullptr;
    _task_tile_offsets = nullptr;

    // Free weight sync buffers
    CUDA_RUNTIME_CHECK(cudaFree(_weight_sync_tasks));
    CUDA_RUNTIME_CHECK(cudaFree(_weight_sync_task_remaining_tiles));
    CUDA_RUNTIME_CHECK(cudaFree(_relay_weight_sync_tasks));
    CUDA_RUNTIME_CHECK(cudaFree(_relay_task_tile_offsets));
    CUDA_RUNTIME_CHECK(cudaFree(_relay_task_metadata));
    CUDA_RUNTIME_CHECK(cudaFree(_relay_global_tile_counter));
    _weight_sync_tasks = nullptr;
    _weight_sync_task_remaining_tiles = nullptr;
    _relay_weight_sync_tasks = nullptr;
    _relay_task_tile_offsets = nullptr;
    _relay_task_metadata = nullptr;
    _relay_global_tile_counter = nullptr;
    _weight_sync_task_capacity = 0;

    // Free task metadata buffer
    CUDA_RUNTIME_CHECK(cudaFree(_task_metadata));
    _task_metadata = nullptr;

    // Free device task build buffers
    if (_task_build_config) {
        CUDA_RUNTIME_CHECK(cudaFree(_task_build_config));
        _task_build_config = nullptr;
    }
    if (_remote_weight_ptrs) {
        CUDA_RUNTIME_CHECK(cudaFree(_remote_weight_ptrs));
        _remote_weight_ptrs = nullptr;
    }
    if (_remote_weight_scale_ptrs) {
        CUDA_RUNTIME_CHECK(cudaFree(_remote_weight_scale_ptrs));
        _remote_weight_scale_ptrs = nullptr;
    }
    if (_remote_grad_ptrs) {
        CUDA_RUNTIME_CHECK(cudaFree(_remote_grad_ptrs));
        _remote_grad_ptrs = nullptr;
    }
    if (_remote_ready_flag_ptrs) {
        CUDA_RUNTIME_CHECK(cudaFree(_remote_ready_flag_ptrs));
        _remote_ready_flag_ptrs = nullptr;
    }
    if (_remote_barrier_signal_ptrs) {
        CUDA_RUNTIME_CHECK(cudaFree(_remote_barrier_signal_ptrs));
        _remote_barrier_signal_ptrs = nullptr;
    }
    local_barrier_signals = nullptr;
    local_barrier_signals_tensor = torch::Tensor();

    // Free sparse reroute counters
    CUDA_RUNTIME_CHECK(cudaFree(_reroute_sparse_counters));
    _reroute_sparse_counters = nullptr;

    // Ready to destroy
    _available = false;
}

void Manager::compute_local_loads(torch::Tensor& routing_map) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(routing_map.is_cuda() && routing_map.is_contiguous() && routing_map.dim() == 2 &&
                   routing_map.size(1) == num_global_logical_experts && routing_map.dtype() == torch::kBool);

    auto stream = at::cuda::getCurrentCUDAStream();

    kernels::rmap_local_sum(routing_map.size(0),
                            num_global_logical_experts,
                            routing_map.data_ptr<bool>(),
                            local_expert_loads_tensor.data_ptr<int32_t>(),
                            stream.stream());
}

void Manager::compute_local_loads_sparse(torch::Tensor& topk_ids) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt64);
    EP_HOST_ASSERT(topk_ids.dim() == 2 && topk_ids.get_device() == device_id);

    auto stream = at::cuda::getCurrentCUDAStream();
    kernels::topk_local_sum(topk_ids.data_ptr<int64_t>(),
                            topk_ids.size(0),
                            topk_ids.size(1),
                            num_global_logical_experts,
                            local_expert_loads_tensor.data_ptr<int32_t>(),
                            stream.stream());
}

void Manager::solve_placement_legacy(const std::vector<torch::Tensor>& placement, torch::Tensor& global_loads) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(legacy_placement_);
    EP_HOST_ASSERT(global_loads.is_cuda() && global_loads.is_contiguous() && global_loads.dtype() == torch::kInt32 &&
                   global_loads.dim() == 1 && global_loads.size(0) == num_global_logical_experts);

    auto stream = at::cuda::getCurrentCUDAStream();
    if (global_loads.data_ptr<int32_t>() != global_logical_expert_loads_tensor.data_ptr<int32_t>()) {
        global_logical_expert_loads_tensor.copy_(global_loads);
    }
    auto [physical_to_logical_map, logical_to_physical_map, logical_replica_counts] =
        get_placement_ptrs(placement, stream);
    auto [logical_instance_quota, logical_instance_quota_prefix, rank_quota_prefix] = get_quota_ptrs(placement);
    kernels::legacy::solve_placement(global_logical_expert_loads_tensor.data_ptr<int32_t>(),
                                     nullptr,
                                     physical_to_logical_map,
                                     logical_to_physical_map,
                                     logical_replica_counts,
                                     logical_instance_quota,
                                     logical_instance_quota_prefix,
                                     rank_quota_prefix,
                                     stream.stream(),
                                     num_global_logical_experts,
                                     num_ranks,
                                     num_local_master_experts,
                                     num_local_redundant_experts,
                                     num_nvl_ranks,
                                     num_ranks,
                                     balance_threshold_,
                                     quota_min_tokens_per_replica_,
                                     quota_allow_zero_master_quota_,
                                     quota_locality_aware_,
                                     quota_oracle_eps_,
                                     quota_kernel_stage_);
}

void Manager::solve_placement(const std::vector<torch::Tensor>& placement, torch::Tensor& loads_per_rank) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(!legacy_placement_);
    EP_HOST_ASSERT(loads_per_rank.is_cuda() && loads_per_rank.is_contiguous() &&
                   loads_per_rank.dtype() == torch::kInt32 && loads_per_rank.dim() == 2 &&
                   loads_per_rank.size(0) == num_ranks && loads_per_rank.size(1) == num_global_logical_experts);

    auto stream = at::cuda::getCurrentCUDAStream();
    if (loads_per_rank.data_ptr<int32_t>() != expert_loads_per_rank_tensor.data_ptr<int32_t>()) {
        expert_loads_per_rank_tensor.copy_(loads_per_rank);
    }
    auto [physical_to_logical_map, logical_to_physical_map, logical_replica_counts] =
        get_placement_ptrs(placement, stream);
    auto [logical_instance_quota, logical_instance_quota_prefix, rank_quota_prefix] = get_quota_ptrs(placement);
    kernels::reduce_per_rank_loads(expert_loads_per_rank_tensor.data_ptr<int32_t>(),
                                   global_logical_expert_loads_tensor.data_ptr<int32_t>(),
                                   num_ranks,
                                   num_global_logical_experts,
                                   stream.stream());
    kernels::solve_placement(global_logical_expert_loads_tensor.data_ptr<int32_t>(),
                             expert_loads_per_rank_tensor.data_ptr<int32_t>(),
                             physical_to_logical_map,
                             logical_to_physical_map,
                             logical_replica_counts,
                             logical_instance_quota,
                             logical_instance_quota_prefix,
                             rank_quota_prefix,
                             stream.stream(),
                             num_global_logical_experts,
                             num_ranks,
                             num_local_master_experts,
                             num_local_redundant_experts,
                             num_nvl_ranks,
                             num_ranks,
                             balance_threshold_,
                             quota_min_tokens_per_replica_,
                             quota_allow_zero_master_quota_,
                             quota_locality_aware_,
                             quota_oracle_eps_,
                             quota_kernel_stage_,
                             rank_idx);
}

void Manager::reroute_sparse(const torch::Tensor& l2p,
                             const torch::Tensor& counts,
                             const std::optional<torch::Tensor>& prefix,
                             torch::Tensor& topk_ids) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt64);
    EP_HOST_ASSERT(topk_ids.dim() == 2 && topk_ids.get_device() == device_id);

    int T = topk_ids.size(0);
    int K = topk_ids.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();

    const auto* logical_to_physical_map = placement_ptr(l2p, {num_global_logical_experts, num_ranks}, stream);
    const auto* logical_replica_counts = placement_ptr(counts, {num_global_logical_experts}, stream);

    if (!legacy_placement_) {
        const int32_t* rank_quota_prefix = routing_prefix(prefix);
        kernels::run_sparse_reroute_quota(topk_ids.data_ptr<int64_t>(),
                                          logical_to_physical_map,
                                          logical_replica_counts,
                                          rank_quota_prefix,
                                          _reroute_sparse_counters,
                                          T,
                                          K,
                                          num_global_logical_experts,
                                          num_ranks,
                                          stream);
    } else {
        kernels::run_sparse_reroute_round_robin(topk_ids.data_ptr<int64_t>(),
                                                logical_to_physical_map,
                                                logical_replica_counts,
                                                _reroute_sparse_counters,
                                                T,
                                                K,
                                                num_global_logical_experts,
                                                num_ranks,
                                                stream);
    }
}

std::tuple<torch::Tensor, torch::Tensor> Manager::dense_reroute_forward(const torch::Tensor& l2p,
                                                                        const torch::Tensor& counts,
                                                                        const std::optional<torch::Tensor>& prefix,
                                                                        torch::Tensor& probs,
                                                                        torch::Tensor& routing_map) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(routing_map.is_cuda() && probs.is_cuda() && routing_map.get_device() == device_id &&
                   probs.get_device() == device_id);
    EP_HOST_ASSERT(routing_map.dim() == 2 && routing_map.size(1) == num_global_logical_experts &&
                   probs.sizes() == routing_map.sizes());
    EP_HOST_ASSERT(routing_map.dtype() == torch::kBool);

    probs = probs.contiguous();
    routing_map = routing_map.contiguous();

    const int T = routing_map.size(0);
    const int L = routing_map.size(1);
    const int P = num_global_physical_experts;
    auto device = routing_map.device();
    auto stream = at::cuda::getCurrentCUDAStream();

    auto expanded_probs = torch::zeros({T, P}, torch::TensorOptions().dtype(probs.scalar_type()).device(device));
    auto expanded_rmap = torch::zeros({T, P}, torch::TensorOptions().dtype(torch::kBool).device(device));
    void* expand_probs_ptr = expanded_probs.data_ptr();
    bool* expand_rmap_ptr = expanded_rmap.data_ptr<bool>();

    const auto* logical_to_physical_map = placement_ptr(l2p, {num_global_logical_experts, num_ranks}, stream);
    const auto* logical_replica_counts = placement_ptr(counts, {num_global_logical_experts}, stream);

    if (T > 0 && L > 0) {
        constexpr int TILE_T = kernels::kDenseRerouteTileTokens;
        const int num_tiles = (T + TILE_T - 1) / TILE_T;

        int64_t tile_count_numel = static_cast<int64_t>(L) * num_tiles;
        torch::Tensor tile_counts_tensor =
            torch::empty({tile_count_numel}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        int32_t* tile_counts_ptr = tile_counts_tensor.data_ptr<int32_t>();

        EP_HOST_ASSERT(probs.scalar_type() == torch::kFloat32);

        if (!legacy_placement_) {
            const int32_t* rank_quota_prefix = routing_prefix(prefix);
            kernels::run_dense_reroute_forward_quota(routing_map.data_ptr<bool>(),
                                                     probs.data_ptr(),
                                                     logical_to_physical_map,
                                                     logical_replica_counts,
                                                     rank_quota_prefix,
                                                     expand_rmap_ptr,
                                                     expand_probs_ptr,
                                                     tile_counts_ptr,
                                                     T,
                                                     L,
                                                     P,
                                                     num_ranks,
                                                     quota_reroute_interleave_,
                                                     stream);
        } else {
            kernels::run_dense_reroute_forward_round_robin(routing_map.data_ptr<bool>(),
                                                           probs.data_ptr(),
                                                           logical_to_physical_map,
                                                           logical_replica_counts,
                                                           expand_rmap_ptr,
                                                           expand_probs_ptr,
                                                           tile_counts_ptr,
                                                           T,
                                                           L,
                                                           P,
                                                           num_ranks,
                                                           stream);
        }
    }

    return std::make_tuple(expanded_probs, expanded_rmap);
}

torch::Tensor Manager::dense_reroute_backward(const torch::Tensor& l2p,
                                              const torch::Tensor& counts,
                                              torch::Tensor& grad_expanded_probs,
                                              torch::Tensor& routing_map,
                                              torch::Tensor& expanded_routing_map) {
    EP_HOST_ASSERT(is_available());
    EP_HOST_ASSERT(grad_expanded_probs.is_cuda() && routing_map.is_cuda());

    grad_expanded_probs = grad_expanded_probs.contiguous();
    routing_map = routing_map.contiguous();

    const int T = routing_map.size(0);
    const int L = routing_map.size(1);
    const int P = grad_expanded_probs.size(1);
    auto device = routing_map.device();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto grad_probs = torch::zeros({T, L}, torch::TensorOptions().dtype(grad_expanded_probs.dtype()).device(device));
    const auto* logical_to_physical_map = placement_ptr(l2p, {num_global_logical_experts, num_ranks}, stream);
    const auto* logical_replica_counts = placement_ptr(counts, {num_global_logical_experts}, stream);
    const bool* rerouted_map = expanded_routing_map.data_ptr<bool>();

    if (T > 0 && L > 0) {
        EP_HOST_ASSERT(grad_expanded_probs.scalar_type() == torch::kFloat32);

        kernels::run_dense_reroute_backward(grad_expanded_probs.data_ptr(),
                                            routing_map.data_ptr<bool>(),
                                            rerouted_map,
                                            logical_to_physical_map,
                                            logical_replica_counts,
                                            grad_probs.data_ptr(),
                                            T,
                                            L,
                                            P,
                                            num_ranks,
                                            stream);
    }

    return grad_probs;
}

void Manager::set_weight_sync_plan_mode(const int& plan_mode) {
    EP_HOST_ASSERT(plan_mode >= static_cast<int>(kernels::WeightSyncPlanMode::kDirect) &&
                   plan_mode <= static_cast<int>(kernels::WeightSyncPlanMode::kForceRelay));
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    weight_sync_plan_mode_ = plan_mode;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (local_weight_sync_ready_flags != nullptr) {
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(
            local_weight_sync_ready_flags, 0, local_ready_flag_count * sizeof(uint64_t), stream.stream()));
    }
    kernels::TaskBuildConfig config_cpu = {};
    fill_task_build_config(config_cpu,
                           rank_idx,
                           nvl_rank_idx,
                           num_nvl_ranks,
                           num_ranks,
                           num_local_master_experts,
                           num_local_physical_experts,
                           num_local_redundant_experts,
                           expert_fc1_numel,
                           expert_fc2_numel,
                           expert_total_numel,
                           expert_fc1_weight_scale_numel,
                           expert_fc2_weight_scale_numel,
                           expert_weight_scale_total_numel,
                           expert_fc1_weight_scale_bytes,
                           expert_fc2_weight_scale_bytes,
                           expert_weight_scale_fc2_offset_bytes,
                           expert_weight_scale_stride_bytes,
                           weight_data_element_bytes,
                           weight_scale_element_bytes,
                           weight_sync_plan_mode_,
                           weight_sync_relay_min_replicas_,
                           weight_sync_relay_max_relays_,
                           weight_sync_relay_min_fanout_gain_);
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
        _task_build_config, &config_cpu, sizeof(kernels::TaskBuildConfig), cudaMemcpyHostToDevice, stream.stream()));
    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(stream.stream()));
}

void Manager::set_grad_reduce_deterministic(const bool& deterministic, const int& grad_reduce_num_sms) {
    EP_HOST_ASSERT(grad_reduce_num_sms > 0);
    EP_HOST_ASSERT(grad_reduce_num_sms % 2 == 0 && "grad_reduce_num_sms must be even");
    grad_reduce_deterministic_ = deterministic;
    grad_reduce_num_sms_ = std::min(grad_reduce_num_sms, num_device_sms);
}

int64_t* Manager::master_ptrs(const torch::Tensor& tensor) const {
    TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device_id && tensor.scalar_type() == torch::kInt64 &&
                    tensor.is_contiguous() && tensor.dim() == 1 && tensor.size(0) == num_local_master_experts,
                "Expected a contiguous int64 pointer per local master on the Manager device");
    c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), comm_stream);
    return tensor.data_ptr<int64_t>();
}

int32_t* Manager::placement_ptr(const torch::Tensor& tensor,
                                at::IntArrayRef shape,
                                const at::cuda::CUDAStream& stream) const {
    TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device_id && tensor.scalar_type() == torch::kInt32 &&
                    tensor.is_contiguous() && tensor.sizes() == shape,
                "Expected a contiguous int32 placement tensor of shape ",
                shape,
                " on the Manager device");
    c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    return tensor.data_ptr<int32_t>();
}

const int32_t* Manager::routing_prefix(const std::optional<torch::Tensor>& prefix) const {
    TORCH_CHECK(prefix.has_value(), "Quota reroute requires rank_quota_prefix");
    return placement_ptr(*prefix, {num_global_logical_experts, num_ranks}, at::cuda::getCurrentCUDAStream());
}

std::tuple<int32_t*, int32_t*, int32_t*> Manager::get_placement_ptrs(const std::vector<torch::Tensor>& placement,
                                                                     const at::cuda::CUDAStream& stream) const {
    TORCH_CHECK(placement.size() >= 3, "Expected p2l, l2p and replica counts");
    return {placement_ptr(placement[0], {num_global_physical_experts}, stream),
            placement_ptr(placement[1], {num_global_logical_experts, num_ranks}, stream),
            placement_ptr(placement[2], {num_global_logical_experts}, stream)};
}

std::tuple<int32_t*, int32_t*, int32_t*> Manager::get_quota_ptrs(const std::vector<torch::Tensor>& placement) const {
    TORCH_CHECK(placement.size() == 6, "Expected placement with three quota tensors");
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t shape[] = {num_global_logical_experts, num_ranks};
    return {placement_ptr(placement[3], shape, stream),
            placement_ptr(placement[4], shape, stream),
            placement_ptr(placement[5], shape, stream)};
}

void Manager::lifetime_barrier(const int channel) {
    kernels::nvl_barrier(
        _remote_barrier_signal_ptrs, nvl_rank_idx, num_nvl_ranks, channel, at::cuda::getCurrentCUDAStream().stream());
}

std::optional<EventHandle> Manager::grad_reduce(const std::vector<torch::Tensor>& placement,
                                                torch::Tensor& local_master_fc1_grad_ptr_tensor,
                                                torch::Tensor& local_master_fc2_grad_ptr_tensor,
                                                std::optional<EventHandle>& previous_event,
                                                bool async) {
    EP_HOST_ASSERT(is_available());
    auto [physical_to_logical_map, logical_to_physical_map, logical_replica_counts] =
        get_placement_ptrs(placement, comm_stream);

    auto* local_master_fc1_grad_ptrs = master_ptrs(local_master_fc1_grad_ptr_tensor);
    auto* local_master_fc2_grad_ptrs = master_ptrs(local_master_fc2_grad_ptr_tensor);

    const auto caller_stream = at::cuda::getCurrentCUDAStream();
    const c10::cuda::CUDAStreamGuard stream_guard(comm_stream);
    std::optional<EventHandle> event;
    // Wait for previous event to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else if (comm_stream.id() != caller_stream.id()) {
        stream_wait(comm_stream, caller_stream);
    }

    // Peers must finish Wgrad before any rank reads or clears their replicas.
    lifetime_barrier(kernels::kGradBarrierChannelBase);

    kernels::build_grad_reduce_tasks(_task_build_config,
                                     physical_to_logical_map,
                                     logical_to_physical_map,
                                     logical_replica_counts,
                                     _remote_grad_ptrs,
                                     local_master_fc1_grad_ptrs,
                                     local_master_fc2_grad_ptrs,
                                     _grad_reduce_tasks,
                                     _task_tile_offsets,
                                     _task_metadata,
                                     _global_task_or_tile_counter,
                                     comm_stream);

    kernels::run_grad_reduce(_grad_reduce_tasks,
                             _task_tile_offsets,
                             _task_metadata,
                             _global_task_or_tile_counter,
                             comm_stream,
                             grad_reduce_num_sms_,
                             grad_reduce_deterministic_);

    // Include remote reads and clears before the caller may reuse replica buffers.
    lifetime_barrier(kernels::kGradBarrierChannelBase + 1);

    // Wait streams
    if (async) {
        event = EventHandle(comm_stream);
    } else if (comm_stream.id() != caller_stream.id()) {
        stream_wait(caller_stream, comm_stream);
    }

    return event;
}

std::optional<EventHandle> Manager::weight_sync(const std::vector<torch::Tensor>& placement,
                                                torch::Tensor& local_master_fc1_weight_ptr_tensor,
                                                torch::Tensor& local_master_fc2_weight_ptr_tensor,
                                                torch::Tensor& local_master_fc1_weight_scale_ptr_tensor,
                                                torch::Tensor& local_master_fc2_weight_scale_ptr_tensor,
                                                std::optional<EventHandle>& previous_event,
                                                bool async) {
    EP_HOST_ASSERT(is_available());
    auto [physical_to_logical_map, logical_to_physical_map, logical_replica_counts] =
        get_placement_ptrs(placement, comm_stream);

    auto* local_master_fc1_weight_ptrs = master_ptrs(local_master_fc1_weight_ptr_tensor);
    auto* local_master_fc2_weight_ptrs = master_ptrs(local_master_fc2_weight_ptr_tensor);
    auto* local_master_fc1_weight_scale_ptrs =
        expert_weight_scale_total_numel > 0 ? master_ptrs(local_master_fc1_weight_scale_ptr_tensor) : nullptr;
    auto* local_master_fc2_weight_scale_ptrs =
        expert_weight_scale_total_numel > 0 ? master_ptrs(local_master_fc2_weight_scale_ptr_tensor) : nullptr;

    auto compute_stream = at::cuda::getCurrentCUDAStream();
    const c10::cuda::CUDAStreamGuard stream_guard(comm_stream);
    std::optional<EventHandle> event;
    // Wait for previous event to be finished
    if (previous_event.has_value()) {
        stream_wait(comm_stream, previous_event.value());
    } else if (comm_stream.id() != compute_stream.id()) {
        stream_wait(comm_stream, compute_stream);
    }

    const bool enable_relay_stages = weight_sync_plan_mode_ != static_cast<int>(kernels::WeightSyncPlanMode::kDirect) &&
        num_local_redundant_experts > 0 && num_nvl_ranks > 2;
    // A host epoch is frozen during graph capture. Reset the ready slots on
    // every execution, including replay, before any peer may publish new data.
    // The preceding call's completion barrier covers all old relay readers.
    if (enable_relay_stages) {
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(
            local_weight_sync_ready_flags, 0, local_ready_flag_count * sizeof(uint64_t), comm_stream));
    }
    constexpr uint64_t current_epoch = 1;

    // All peers finish consuming old weights and resetting relay flags before overwrite.
    lifetime_barrier(kernels::kWeightBarrierChannelBase);

    kernels::build_weight_sync_task_lists(_task_build_config,
                                          physical_to_logical_map,
                                          logical_to_physical_map,
                                          logical_replica_counts,
                                          _remote_weight_ptrs,
                                          _remote_weight_scale_ptrs,
                                          local_master_fc1_weight_ptrs,
                                          local_master_fc2_weight_ptrs,
                                          local_master_fc1_weight_scale_ptrs,
                                          local_master_fc2_weight_scale_ptrs,
                                          reinterpret_cast<uint8_t*>(local_replica_weight_buffer),
                                          reinterpret_cast<uint8_t*>(local_replica_weight_scale_buffer),
                                          _weight_sync_tasks,
                                          _task_tile_offsets,
                                          _task_metadata,
                                          _weight_sync_task_remaining_tiles,
                                          _global_task_or_tile_counter,
                                          _relay_weight_sync_tasks,
                                          _relay_task_tile_offsets,
                                          _relay_task_metadata,
                                          _relay_global_tile_counter,
                                          comm_stream);
    // Only relay mode needs a task-build event and a second-stream dependency.
    if (enable_relay_stages) {
        stream_wait(relay_stream, comm_stream);
    }

    kernels::run_weight_sync(_weight_sync_tasks,
                             _task_tile_offsets,
                             _task_metadata,
                             _global_task_or_tile_counter,
                             _weight_sync_task_remaining_tiles,
                             local_weight_sync_ready_flags,
                             _remote_ready_flag_ptrs,
                             current_epoch,
                             comm_stream,
                             num_device_sms,
                             num_nvl_ranks,
                             _max_ws_total_tiles,
                             2);

    if (enable_relay_stages) {
        kernels::run_weight_sync(_relay_weight_sync_tasks,
                                 _relay_task_tile_offsets,
                                 _relay_task_metadata,
                                 _relay_global_tile_counter,
                                 nullptr,
                                 local_weight_sync_ready_flags,
                                 _remote_ready_flag_ptrs,
                                 current_epoch,
                                 relay_stream,
                                 num_device_sms,
                                 num_nvl_ranks,
                                 _max_ws_total_tiles,
                                 1);
        stream_wait(comm_stream, relay_stream);
    }

    // The completion event covers incoming writes, including both relay stages.
    lifetime_barrier(kernels::kWeightBarrierChannelBase + 1);

    // Wait streams
    if (async) {
        event = EventHandle(comm_stream);
    } else if (compute_stream.id() != comm_stream.id()) {
        stream_wait(compute_stream, comm_stream);
    }

    return event;
}

}  // namespace ultra_ep
