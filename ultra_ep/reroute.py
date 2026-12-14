"""Autograd wrapper for dense reroute on device."""

import torch


class _DenseRerouteFunction(torch.autograd.Function):
    """Dense reroute autograd bridge backed by the C++ runtime."""

    @staticmethod
    def forward(
        ctx,
        probs: torch.Tensor,  # [T, L] float, requires_grad
        routing_map: torch.Tensor,  # [T, L] bool
        manager,
        placement,
    ):
        expanded_probs, expanded_routing_map = manager.runtime.dense_reroute_forward(
            *placement.routing, probs, routing_map
        )

        ctx.mark_non_differentiable(expanded_routing_map)

        # Keep the Python allocation owner alive until backward has finished.
        ctx.manager = manager
        # The expanded map identifies the selected instance for each token.
        # Quotas are only needed during forward.
        ctx.save_for_backward(
            placement.logical_to_physical_map,
            placement.logical_replica_counts,
            routing_map,
            expanded_routing_map,
        )
        return expanded_probs, expanded_routing_map

    @staticmethod
    def backward(ctx, grad_expanded_probs: torch.Tensor, grad_expanded_routing_map):
        l2p, counts, routing_map, expanded_routing_map = ctx.saved_tensors
        grad_probs = ctx.manager.runtime.dense_reroute_backward(
            l2p, counts, grad_expanded_probs, routing_map, expanded_routing_map
        )
        return grad_probs, None, None, None
