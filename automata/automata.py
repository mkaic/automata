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


def conway(canvas: Tensor) -> Tensor:
    """
    Conway's Game of Life implementation.
    :param canvas: A 2D boolean tensor representing the current state of the grid.
    :return: A 2D tensor representing the next state of the grid.
    """

    # Define the kernel for convolution
    kernel = (
        torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(canvas.device)
    )

    # Apply convolution to count neighbors
    convolvable_canvas = canvas.unsqueeze(0).unsqueeze(0).float()
    convolvable_canvas = toroidal_pad(convolvable_canvas, 1)
    neighbors = F.conv2d(convolvable_canvas, kernel, padding=0)

    neighbors = neighbors.squeeze(0).squeeze(0)  # Remove extra dimensions
    neighbors = neighbors.to(torch.int32)  # Convert to int for counting

    next_canvas = canvas.clone()

    # Live cells with fewer than 2 neighbors die
    next_canvas = torch.where(
        torch.logical_and(canvas, (neighbors < 2)), False, next_canvas
    )
    # Live cells with more than 3 neighbors die
    next_canvas = torch.where(
        torch.logical_and(canvas, (neighbors > 3)), False, next_canvas
    )
    # Dead cells with exactly 3 neighbors become alive
    next_canvas = torch.where(
        torch.logical_and(torch.logical_not(canvas), (neighbors == 3)),
        True,
        next_canvas,
    )
    # Live cells with 2 or 3 neighbors stay alive
    next_canvas = torch.where(
        torch.logical_and(canvas, torch.logical_or(neighbors == 2, neighbors == 3)),
        True,
        next_canvas,
    )

    return next_canvas


def conway5(canvas: Tensor) -> Tensor:
    """
    :param canvas: A 2D boolean tensor representing the current state of the grid.
    :return: A 2D tensor representing the next state of the grid.
    """

    # Define the kernel for convolution
    kernel = torch.ones((1, 1, 5, 5), dtype=torch.float32).to(canvas.device)
    kernel[0, 0, 2, 2] = 0  # Center cell is not counted

    # Apply convolution to count neighbors
    convolvable_canvas = canvas.unsqueeze(0).unsqueeze(0).float()
    convolvable_canvas = toroidal_pad(convolvable_canvas, 2)
    neighbors = F.conv2d(convolvable_canvas, kernel, padding=0)

    neighbors = neighbors.squeeze(0).squeeze(0)  # Remove extra dimensions
    neighbors = neighbors.to(torch.int32)  # Convert to int for counting

    next_canvas = canvas.clone()

    # Live cells with fewer than 6 neighbors die
    next_canvas = torch.where(
        torch.logical_and(
            canvas,
            (neighbors < 6),
        ),
        False,
        next_canvas,
    )
    # Live cells with more than 9 neighbors die
    next_canvas = torch.where(
        torch.logical_and(
            canvas,
            (neighbors > 9),
        ),
        False,
        next_canvas,
    )
    # Dead cells with exactly between 7-9 neighbors become alive
    next_canvas = torch.where(
        torch.logical_and(
            torch.logical_not(canvas),
            torch.logical_and(
                neighbors >= 7,
                neighbors <= 9,
            ),
        ),
        True,
        next_canvas,
    )
    # Live cells with 4-9 neighbors stay alive
    next_canvas = torch.where(
        torch.logical_and(
            canvas,
            torch.logical_and(
                neighbors >= 5,
                neighbors <= 9,
            ),
        ),
        True,
        next_canvas,
    )

    return next_canvas


automata_dict = {
    "conway": conway,
    "conway5": conway5,
    # Add other automata functions here as needed
}
