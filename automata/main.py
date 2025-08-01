from pathlib import Path
from tqdm import tqdm
import torch
from torch import Tensor
import torchvision.transforms.functional as F
import torchvision
from torchvision.io import write_jpeg
import shutil
import argparse
from .automata import automata_dict

parser = argparse.ArgumentParser()
parser.add_argument(
    "--automata",
    type=str,
    default="conway",
    choices=list(automata_dict.keys()),
    help="The automata function to use.",
)
parser.add_argument(
    "--grid_size",
    type=int,
    default=16,
)
parser.add_argument(
    "--iterations",
    type=int,
    default=4096,
)

args = parser.parse_args()

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def float_to_uint8(image: Tensor) -> Tensor:
    return (image.cpu() * 255.0).clamp(0, 255).to(torch.uint8)


def grayscale_to_rgb(image: Tensor) -> Tensor:
    return image.unsqueeze(0).repeat(3, 1, 1)


def upscale_image(image: Tensor, scale_factor: int) -> Tensor:
    size = (image.shape[1] * scale_factor, image.shape[2] * scale_factor)
    return F.resize(
        image, size, interpolation=torchvision.transforms.InterpolationMode.NEAREST
    )


AUTOMATA_FUNCTION = automata_dict[args.automata]
CANVAS_HEIGHT_PX = args.grid_size
CANVAS_WIDTH_PX = args.grid_size
NUM_ITERATIONS = args.iterations

# Ensure the output directory exists
output_dir = Path("outputs")
shutil.rmtree(output_dir, ignore_errors=True)  # Clear previous outputs
output_dir.mkdir(parents=True, exist_ok=True)


print(f"height: {CANVAS_HEIGHT_PX}, width: {CANVAS_WIDTH_PX}")


with torch.no_grad():
    canvas = torch.rand(CANVAS_HEIGHT_PX, CANVAS_WIDTH_PX, device=DEVICE) > 0.5
    canvas_uint8 = float_to_uint8(canvas)
    canvas_rgb = grayscale_to_rgb(canvas_uint8)
    canvas_upscaled = upscale_image(canvas_rgb, 8)  # Upscale for better visibility
    write_jpeg(canvas_upscaled, "outputs/00000.jpeg")  # Save the start image

    for i in tqdm(range(1, NUM_ITERATIONS + 1)):
        canvas = AUTOMATA_FUNCTION(canvas)
        canvas_uint8 = float_to_uint8(canvas)
        canvas_rgb = grayscale_to_rgb(canvas_uint8)
        canvas_upscaled = upscale_image(canvas_rgb, 8)  # Upscale for better visibility

        write_jpeg(canvas_upscaled, f"latest.jpeg", quality=95)
        write_jpeg(canvas_upscaled, output_dir / f"{i:05d}.jpeg")  # Save each iteration
