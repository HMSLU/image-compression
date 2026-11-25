# image-compression/src/image_compression/linear_algebra.py

import numpy as np


# Y = UΣV^T
# U = basis vectors
# Σ = "Importance" of each vector. A diagonal matrix.
# V is actually not needed. It has orthonormal columns
def SVD(Y_matrix : np.ndarray, num_basis_vectors : int, seed=42, max_power_iterations = 1_000_000,power_tolerance=1e-12):
    # We create a compressed matrix that has a few desirable properties:
    # 1) It is symmetric. C = Y*Y^T -> (Y*Y^T)^T = Y*Y^T
    # 2) All eigenvalues are >= 0.
    # 3) Trace of C = ||Y||^2.
    # C is 64 x 64
    # Note: The @ operator is matrix multiplication.
    compressed_matrix = Y_matrix @ Y_matrix.T

    # C = Y*Y^T = UΣV^T * VΣU^T = U * Σ^2 * I * U^T
    # C = U*Σ^2*U^T follows the form of diagonalization, implying that the columns of U are the eigenvectors of C.

    # We want to find the k largest eigenvalues of compressed_matrix.
        # k = basis_vectors
    temp_matrix = compressed_matrix.copy()
    eigenvalues = np.zeros(num_basis_vectors)
    eigenvectors = np.zeros((compressed_matrix.shape[0], num_basis_vectors))

    for i in range(num_basis_vectors):
        eigenvalue, eigenvector = power_iteration(temp_matrix,max_power_iterations, seed + i, power_tolerance)
        eigenvalues[i] = eigenvalue
        eigenvectors[:, i] = eigenvector

        # We create a matrix piece using the largest eigenvalue times the outer product of the eigenvector and itself.
            # Outer product is a 2D matrix defined as entry (a,b) = eigenvector_a * eigenvector_b
        piece = eigenvalue * np.outer(eigenvector, eigenvector)

        # We "deflate" the matrix, which will let us see the next largest eigenvalue in the next power_iteration.
        # This variant of deflation is Hotelling deflation.
        temp_matrix = temp_matrix - piece

    return eigenvalues, eigenvectors



def power_iteration(matrix, max_iterations=1_000_000, seed=42, tolerance=1e-12):
    np.random.seed(seed)

    # We want to find the largest eigenvalue of C (where C is compressed_matrix).
    # We start with a random vector, v, for "vector".
    size_v = matrix.shape[0]
    random_v = np.random.random(size_v)
    v_magnitude = np.linalg.norm(random_v)

    # Normalize V
    random_v = random_v / v_magnitude

    iterations = 0
    # We now repeatedly transform v with the compressed matrix.
    for _ in range(max_iterations):
        iterations = iterations + 1

        worked_vector = matrix @ random_v
        normalized_worked = worked_vector / np.linalg.norm(worked_vector)

        change = np.linalg.norm(normalized_worked - random_v)
        random_v = normalized_worked

        # If the change in v has converged, then we move on.
        if change < tolerance:
            break

    # From the relationship that Cv = λv for eigenvalues λ, we get:
        # v^T * C * v = λ(v^T * v) = λ (keeping in mind that v is a unit vector)
    large_eigenvalue = random_v.T @ matrix @ random_v

    if iterations == max_iterations:
        print("Eigenvalue did not converge!")
        print(matrix)
        print()
        print(f"Seed = {seed}")

    # Return the eigenvalue and the eigenvector.
    return large_eigenvalue, random_v






