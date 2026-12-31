# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Adapted from VGGT, whose rotation conversion is based on PyTorch3D.
# See the VGGT and PyTorch3D notices in LICENSE.

import torch


def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert scalar-last XYZW quaternions of shape [..., 4] to rotation matrices."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))
