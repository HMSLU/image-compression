import sys
from pathlib import Path
from PIL import Image

import numpy as np

# Make `src` importable no matter where the script is launched from.
SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from src.image_import.import_image import import_image
from src.image_compression.png_to_matrix import png_to_matrix
from src.image_compression.reshaping import get_patches, to_columns, from_columns, assemble_patches
from src.image_compression.linear_algebra import SVD
from src.image_compression.compression import project_onto_bases, snr
from src.display.display import display_comparison

IMAGE_PATH = PROJECT_DIR / "resources" / "image1.png"
OUTPUT_DIR = PROJECT_DIR / "outputs"
PATCH_SIZE = 8
COMPRESSION_LEVELS = (1, 8, 16)     # number of basis vectors; ratios 64:1, 8:1, 4:1

def file_size_kb(file_path):
    """Size of a file on disk, in kilobytes."""
    return file_path.stat().st_size / 1024

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ---- 1. Load the image and convert to a float matrix ----
    image = import_image(str(IMAGE_PATH))
    image_matrix = png_to_matrix(image)
    patches_per_side = image_matrix.shape[0] // PATCH_SIZE
    pixels_per_patch = PATCH_SIZE ** 2

    # ---- 2. Split into patches and build the patch matrix Y (64 x 65536) ----
    patch_grid = get_patches(image_matrix, PATCH_SIZE)
    patch_matrix = to_columns(patch_grid)
    print("patch matrix shape:", patch_matrix.shape)

    # ---- 3. Round-trip test: reassembly must reproduce the image exactly ----
    patch_grid_back = from_columns(patch_matrix, patches_per_side, PATCH_SIZE)
    image_back = assemble_patches(patch_grid_back)
    assert np.array_equal(patch_grid_back, patch_grid), "from_columns does not undo to_columns"
    assert np.array_equal(image_back, image_matrix), "assemble_patches does not undo get_patches"
    assert np.isclose(np.sum(patch_matrix ** 2), np.sum(image_matrix ** 2)), "energy mismatch"
    print("round-trip test passed")

    # ---- 4. Compute the basis once (power iteration + Hotelling deflation) ----
    max_basis_vectors = max(COMPRESSION_LEVELS)
    eigenvalues, basis_matrix = SVD(patch_matrix, max_basis_vectors)

    orthonormality_error = np.max(np.abs(basis_matrix.T @ basis_matrix - np.eye(max_basis_vectors)))
    print(f"orthonormality error: {orthonormality_error:.2e}")

    total_energy = np.sum(patch_matrix ** 2)      # equals trace(Y Y^T) and ||X||^2

    # ---- 5. Compress at each level, measure, compare with prediction, display ----
    print()
    print(f"{'k':>3} {'ratio':>7} {'predicted SNR':>15} {'measured SNR':>14}")

    original_size_kb = file_size_kb(IMAGE_PATH)
    size_rows = []

    for num_bases in COMPRESSION_LEVELS:
        approximated_patch_matrix = project_onto_bases(patch_matrix, basis_matrix, num_bases)
        approximated_grid = from_columns(approximated_patch_matrix, patches_per_side, PATCH_SIZE)
        approximated_image = assemble_patches(approximated_grid)


        kept_energy = np.sum(eigenvalues[:num_bases])
        predicted_snr = 10 * np.log10(total_energy / (total_energy - kept_energy))
        measured_snr = snr(image_matrix, approximated_image)    # unclipped, so it matches the prediction

        compression_ratio = pixels_per_patch / num_bases
        print(f"{num_bases:>3} {compression_ratio:>6.0f}:1 {predicted_snr:>13.2f} dB {measured_snr:>11.2f} dB")

        # Save the approximation by itself. Clipping and rounding apply only to
        # the saved file; the SNR above was computed on the unclipped array.
        approximated_path = OUTPUT_DIR / f"approx_k{num_bases}.png"
        Image.fromarray(np.clip(approximated_image, 0, 255).round().astype(np.uint8)).save(approximated_path)
        size_rows.append((num_bases, compression_ratio, file_size_kb(approximated_path)))

        display_comparison(
            image_matrix,
            approximated_image,
            f"k = {num_bases} ({compression_ratio:.0f}:1), SNR = {measured_snr:.2f} dB",
            save_path=str(OUTPUT_DIR / f"comparison_k{num_bases}.png"),
        )

    print()
    print(f"original PNG: {original_size_kb:.1f} KB")
    print(f"{'k':>3} {'ratio':>7} {'PNG size':>12} {'vs original':>12}")
    for num_bases, compression_ratio, size_kb in size_rows:
        print(f"{num_bases:>3} {compression_ratio:>6.0f}:1 {size_kb:>9.1f} KB {size_kb / original_size_kb:>11.2f}x")


if __name__ == "__main__":
    main()