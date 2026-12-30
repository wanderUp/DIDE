"""Small configuration helpers shared by DIDE convolution paths."""


def odd_kernel_sizes(count):
    """Return ``count`` consecutive odd kernel lengths starting at one."""
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("dice_num_kernels must be a positive integer")
    return list(range(1, 2 * count, 2))
