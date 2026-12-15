import torch


@torch.no_grad()
def sample_farthest_points(points, num_samples, transpose=False):
    """Greedy farthest-point sampling from index 0, matching torkit3d's algorithm.

    Tied distances use torch.argmax's first index; a parallel CUDA reduction
    may choose a different one of several equally far points.
    """
    xyz = points.transpose(1, 2) if transpose else points
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not 0 < num_samples <= xyz.shape[1]:
        raise ValueError("Expected (batch,points,3) with 1 <= num_samples <= number of points")
    batch, n, _ = xyz.shape
    chosen = torch.zeros((batch,num_samples), dtype=torch.long, device=xyz.device)
    dist = xyz.new_full((batch,n), float("inf"))
    b = torch.arange(batch,device=xyz.device)
    for j in range(1,num_samples):
        delta = xyz - xyz[b,chosen[:,j-1]][:,None,:]
        dist = torch.minimum(dist, (delta*delta).sum(-1))
        chosen[:,j] = dist.argmax(1)
    return chosen
