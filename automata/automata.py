import torch
from torch import Tensor
import torch.nn.functional as F


def toroidal_pad(tensor: Tensor, pad: int) -> Tensor:
    """
    Apply toroidal padding to a 2D tensor.
    :param tensor: A 2D tensor to pad.
    :param pad: The amount of padding to apply on each side.
    :return: A padded 2D tensor.
    """
    return F.pad(tensor, (pad, pad, pad, pad), mode="circular")


# Interval values taken from "Larger than Life" paper
def conway(
    canvas: Tensor,
    # birth_interval=(3 / 9, 3 / 9),
    # survival_interval=(3 / 9, 4 / 9),
    birth_interval=(706 / 2601, 958 / 2601),
    survival_interval=(706 / 2601, 1216 / 2601),
    radius=5,
    eps=1e-6,
) -> Tensor:
    """
    Conway's Game of Life implementation.
    :param canvas: A 2D boolean tensor representing the current state of the grid.
    :return: A 2D tensor representing the next state of the grid.
    """

    kernel_size = radius * 2 + 1
    # Define the kernel for convolution
    kernel = torch.ones(
        1, 1, kernel_size, kernel_size, dtype=torch.float32, device=canvas.device
    )
    kernel = kernel / kernel.sum()  # Normalize the kernel

    # Apply convolution to count neighbors
    convolvable_canvas = canvas.unsqueeze(0).unsqueeze(0).float()
    convolvable_canvas = toroidal_pad(convolvable_canvas, kernel_size // 2)
    neighbors = F.conv2d(convolvable_canvas, kernel, padding=0)

    neighbors = neighbors.squeeze(0).squeeze(0)  # Remove extra dimensions

    next_canvas = torch.zeros_like(canvas)

    # Survival
    next_canvas = torch.where(
        torch.logical_and(
            canvas,
            torch.logical_and(
                neighbors >= (survival_interval[0] - eps),
                neighbors <= (survival_interval[1] + eps),
            ),
        ),
        True,
        next_canvas,
    )

    # Birth
    next_canvas = torch.where(
        torch.logical_and(
            torch.logical_not(canvas),
            torch.logical_and(
                neighbors >= (birth_interval[0] - eps),
                neighbors <= (birth_interval[1] + eps),
            ),
        ),
        True,
        next_canvas,
    )

    return next_canvas


automata_dict = {
    "conway": conway,
    # Add other automata functions here as needed
}
