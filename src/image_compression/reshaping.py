# image-compression/src/"image compression"/reshaping.py

import numpy as np


def get_patches(img_matrix, patch_size=8):

    # Should be 2048.
    length_per_side = img_matrix.shape[0]

    # length_per_side // patch_size = 2048 / 8 = 256
    patches_per_side = length_per_side // patch_size

    # Create a 4D array to mimic having a 2D array of 2D arrays.
    # AKA, we create a grid of patches.
    patch_grid = np.reshape(img_matrix, (patches_per_side, patch_size, patches_per_side, patch_size))

    # Reshapes the 4D array to be addressed as row, column, patch row, patch column.
    patch_grid = np.transpose(patch_grid, (0, 2, 1, 3))

    return patch_grid


def to_columns(patch_grid):
    patches_per_side = patch_grid.shape[0]
    pixels_per_patch_side = patch_grid.shape[2]

    num_patches = patches_per_side ** 2
    pixels_per_patch = pixels_per_patch_side ** 2

    # Convert the patch grid into a single vector of matrix patches. 3D
    tile_matrix = np.reshape(patch_grid,(num_patches, pixels_per_patch_side, pixels_per_patch_side))

    # Flattens the vector into a vector of patch where patch vectors are ordered by row.
    # Had we swapped the row and column axes previously for patches, then the patch vectors would be ordered by column.
    # In both cases, the patch vector is a 1D flattening of a patch matrix.
    # patch_vectors is a 2D matrix.
    patch_vectors = np.reshape(tile_matrix, (num_patches, pixels_per_patch))

    # Return the transpose of patch_vectors to order matrix in the form of patch_pixel x patch_number.
    # Each column is one patch.
    # The first 8 entries of a patch are the first row of the 2D representation of the patch,
        # the next 8 are the second row, etc.
    # This is our "Y" matrix.
    return patch_vectors.T


def from_columns(patch_matrix, patches_per_side, pixels_per_patch_side):
    """Undo to_columns: (64, 65536) -> (256, 256, 8, 8)."""
    # Undo the final transpose: columns back to rows -> (65536, 64)
    patch_vectors = patch_matrix.T

    # Undo the flatten, then split the patch number into (patch row, patch column)
    patch_grid = patch_vectors.reshape(
        patches_per_side, patches_per_side,
        pixels_per_patch_side, pixels_per_patch_side
    )
    return patch_grid


def assemble_patches(patch_grid):
    """Undo get_patches: (256, 256, 8, 8) -> (2048, 2048)."""
    patches_per_side = patch_grid.shape[0]
    patch_size = patch_grid.shape[2]
    image_size = patches_per_side * patch_size

    # Undo the transpose: (patch row, patch col, pixel row, pixel col)
    #                  -> (patch row, pixel row, patch col, pixel col)
    regrouped_grid = np.transpose(patch_grid, (0, 2, 1, 3))

    # Undo the reshape: merge (patch row, pixel row) into image rows
    # and (patch col, pixel col) into image columns
    image_matrix = np.reshape(regrouped_grid, (image_size, image_size))
    return image_matrix
