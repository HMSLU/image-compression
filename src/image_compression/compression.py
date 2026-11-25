# image-compression/src/"image compression"/compression.py

import numpy as np


def project_onto_bases(patch_matrix, basis_matrix, num_bases):
    """

    :param patch_matrix:
    :param basis_matrix:
    :param num_bases: The number of bases to use. Any integer from 1 to number of bases included in basis_matrix.
    :return:
    """

    selected_bases = basis_matrix[:, :num_bases]

    # Coefficients: how much of each basis pattern every patch contains.
    # Why this works is a little lost on me.
    coefficients_matrix = selected_bases.T @ patch_matrix

    approximated_patch_matrix = selected_bases @ coefficients_matrix

    return approximated_patch_matrix


def snr(original_matrix, approximated_matrix):
    """Signal-to-noise ratio in dB, using sums of squares over all entries."""
    signal_energy = np.sum(original_matrix ** 2)
    error_energy = np.sum((original_matrix - approximated_matrix) ** 2)
    return 10 * np.log10(signal_energy / error_energy)
