# High-Performance Gaussian Process Regression in C++

This project is a from-scratch implementation of a 2D Gaussian Process Regression (GPR) model in C++. The core focus is on high performance, achieved by parallelizing the computationally intensive matrix decomposition step using OpenMP. The program performs a grid search to find the optimal hyperparameters for the GPR model.

This work demonstrates proficiency in numerical computing, C++ algorithm implementation, and parallel programming concepts for performance optimization.

## Features

-   **Gaussian Process Regression:** Full GPR pipeline including kernel matrix generation, solver, and prediction.
-   **LU Decomposition:** An in-place, parallelized LU decomposition is used to efficiently solve the system of linear equations `Kx = f`.
-   **Hyperparameter Tuning:** A grid search is performed to find the optimal length-scale hyperparameters (`l1`, `l2`) that minimize the Mean Squared Error (MSE) on a validation dataset.
-   **High-Performance Computing:** Leverages **OpenMP** to parallelize the most expensive part of the algorithm (`O(n³)` matrix decomposition), significantly reducing runtime on multi-core processors.
-   **Custom Datasets:** Generates two different 2D datasets with added noise for model training and validation.

## Algorithm Overview

The program follows these main steps:

1.  **Data Generation:** A 2D grid of points is created. A function (user's choice of two) is evaluated at each point, and random noise is added to simulate real-world data.
2.  **Data Splitting:** The dataset is split into a training set (e.g., 70%) and a validation set (e.g., 30%).
3.  **Hyperparameter Search:** The program iterates through a grid of possible `l1` and `l2` hyperparameter values. For each pair:
    a. **Kernel Construction:** The covariance (kernel) matrix `K` for the training data and the covariance vectors `k*` between training and validation data are constructed using the Squared Exponential kernel.
    b. **LU Decomposition:** The `K` matrix is decomposed into lower (`L`) and upper (`U`) triangular matrices. This is the main computational bottleneck and is parallelized.
    c. **Solve & Predict:** The system is solved for the weights using forward and backward substitution (`Ly = f` then `Ux = y`). These weights are then used to predict the values at the validation points (`f* = k*^T * x`).
    d. **Error Calculation:** The Mean Squared Error (MSE) between the predicted values and the actual validation labels is calculated.
4.  **Optimal Parameters:** The `(l1, l2)` pair that resulted in the lowest MSE is reported as the optimal set of hyperparameters.

### Pseudo-Code
```
main() {
    generate_dataset()
    split_dataset()

    for l1 in range {
        for l2 in range {
            GPR(l1, l2) {
                generate_K_matrix()
                generate_k_vector()
                LU_Decompose()       // Parallelized part
                Solver() {
                    L_solve()
                    U_solve()
                    predict()
                }
            }
            calculate_mse()
            check_for_optimum_hyperparameters()
        }
    }
    print_results()
}
```

## Parallelization Strategy

The primary goal of optimization was to reduce the runtime of the hyperparameter search. The most computationally expensive operation in the GPR pipeline is the LU Decomposition of the `n x n` kernel matrix, which has a time complexity of `O(n³)`. Other operations like kernel generation and solving are `O(n²)`, making them less critical targets for parallelization at scale.

My optimization process was as follows:

1.  **Identify Bottleneck:** Profiling confirmed that `LU_decompose()` consumed the vast majority of the runtime.
2.  **Analyze Dependencies:** The outer loop of the LU decomposition algorithm (the `k` loop) is sequential and cannot be parallelized due to data dependencies. However, the inner loops that update the submatrix for each `k` are independent across rows.
3.  **Implement Parallelism:** The `for` loop over `i` (the rows of the active submatrix) was parallelized using an OpenMP `#pragma omp parallel for` directive.
4.  **Affinity and Coherence:** The `proc_bind(close)` clause was added to ensure that threads are bound to cores physically close to each other. This improves performance by reducing latency from memory access across different CPU sockets, which was observed to be a limiting factor as the thread count increased.
5.  **Iterative Refinement:** Different scheduling clauses (`static`, `dynamic`) were tested, with the default (static) providing the best performance for this workload, as the work for each row update is relatively uniform.

This targeted parallelization strategy resulted in a significant speedup, allowing for a much faster and more extensive hyperparameter search.

## How to Compile and Run

### Prerequisites

-   A C++ compiler that supports C++11 and OpenMP (e.g., GCC, Clang, Intel C++ Compiler).

### Compilation

Compile the program using the `-fopenmp` flag to enable OpenMP support. It is recommended to use optimization flags like `-O3`.

```sh
g++ -std=c++11 -O3 -fopenmp gpr_hpc.cpp -o gpr_hpc
```

### Execution

The program requires three command-line arguments:

1.  `<grid_dimension>`: The side length of the total grid (e.g., `64` for a 64x64 grid).
2.  `<dataset_choice>`: The dataset function to use (`1` or `2`).
3.  `<num_threads>`: The number of OpenMP threads to use for parallel computation.

```sh
./gpr_hpc <grid_dimension> <dataset_choice> <num_threads>
```

### Example

To run the program on a 40x40 grid, using dataset type 1, with 8 threads:

```sh
./gpr_hpc 40 1 8
```

#### Expected Output:
```
Total grid size: 40x40
Training on 28x28 (784 points)
Validating on 12x12 (144 points)
Using 8 OpenMP threads.

Starting hyperparameter grid search...
Grid search complete.
-------------------------------------------
Total Execution Time: 15.2345 seconds
Optimum Hyperparameters Found:
l1: 0.4
l2: 0.5
Minimum MSE: 0.00123456
-------------------------------------------
```
*Note: This project was originally developed for a cluster environment using `bsub` job submission scripts. The provided instructions are for a standard command-line environment.*
