# image-compresion/src/display/display.py

import matplotlib.pyplot as plt


def display_image(image_matrix, title=None):
    """Display a 2D grayscale image matrix."""
    plt.figure(figsize=(8, 8))
    plt.imshow(image_matrix, cmap="gray", vmin=0, vmax=255)
    if title is not None:
        plt.title(title)
    plt.axis("off")
    plt.show()


def display_comparison(original_matrix, approximated_matrix, title, save_path=None):
    """Show the original and an approximation side by side."""
    figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(16, 8))

    left_axis.imshow(original_matrix, cmap="gray", vmin=0, vmax=255)
    left_axis.set_title("Original")
    left_axis.axis("off")

    right_axis.imshow(approximated_matrix, cmap="gray", vmin=0, vmax=255)
    right_axis.set_title(title)
    right_axis.axis("off")

    figure.tight_layout()
    if save_path is not None:
        figure.savefig(save_path, dpi=200)
    plt.show()
