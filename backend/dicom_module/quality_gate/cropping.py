
import numpy as np


def assess_lung_boundaries(lung_mask):

    # Check whether a mask was provided
    if lung_mask is None:
        raise ValueError("No lung mask provided")

    # Check whether the mask is two-dimensional
    if len(lung_mask.shape) != 2:
        raise ValueError("Expected a 2D lung mask")

    # Convert the mask into a Boolean array
    mask = np.asarray(lung_mask) > 0

    # Get image dimensions
    height, width = mask.shape

    # Find all lung-mask pixel positions
    positions = np.argwhere(mask)

    # Check whether the mask contains lung pixels
    if len(positions) == 0:
        raise ValueError("Lung mask is empty")

    # Find the bounding box
    top = int(positions[:, 0].min())
    bottom = int(positions[:, 0].max())
    left = int(positions[:, 1].min())
    right = int(positions[:, 1].max())

    # Calculate distance from each image boundary
    top_margin = top
    bottom_margin = height - 1 - bottom
    left_margin = left
    right_margin = width - 1 - right

    # Check whether the lung mask touches image boundaries
    boundary_contact = {
        "top": top == 0,
        "bottom": bottom == height - 1,
        "left": left == 0,
        "right": right == width - 1
    }

    return {
        "image_height": height,
        "image_width": width,
        "bounding_box": {
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right
        },
        "boundary_margins": {
            "top": top_margin,
            "bottom": bottom_margin,
            "left": left_margin,
            "right": right_margin
        },
        "boundary_contact": boundary_contact
    }
