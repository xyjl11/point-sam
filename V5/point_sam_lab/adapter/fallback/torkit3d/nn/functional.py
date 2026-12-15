def batch_index_select(points, index, dim=1):
    """Gather each batch's point indices, preserving the batch dimension."""
    import torch
    if dim != 1 or index.ndim < 1 or index.shape[0] != points.shape[0]:
        raise ValueError("Only batched selection on axis 1 is supported here")
    batch = torch.arange(points.shape[0], device=points.device)
    batch = batch.reshape((len(batch),) + (1,) * (index.ndim - 1))
    return points[batch, index.long()]
