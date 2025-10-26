#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <omp.h>
#include <cfloat> // For DBL_MAX

using namespace std;

/**
 * @brief Generates label data for training or validation based on a specified function.
 * @param f Vector to store the generated labels (output).
 * @param m The grid dimension (m x m grid).
 * @param dataset_choice Integer to select the dataset function (1 or 2).
 */
void generate_label(vector<double> &f, unsigned int m, int dataset_choice) {
    double h = 1.0 / (m + 1);
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    default_random_engine generator(seed);
    uniform_real_distribution<double> distribution(-0.05, 0.05);

    // This loop is serial because std::default_random_engine is not thread-safe.
    for (unsigned int i = 1; i <= m; i++) {
        for (unsigned int j = 1; j <= m; j++) {
            size_t index = (i - 1) * m + (j - 1);
            if (dataset_choice == 1) {
                f[index] = 1.0 - (pow(i * h - 0.5, 2) + pow(j * h - 0.5, 2)) + distribution(generator);
            } else if (dataset_choice == 2) {
                f[index] = sin(i * h) + cos(j * h) + distribution(generator);
            }
        }
    }
}

/**
 * @brief Generates the covariance matrix (Kernel) K.
 * @param K The matrix to be filled (output).
 * @param n Total number of data points (m*m).
 * @param h Grid spacing.
 * @param t Tolerance value added to the diagonal (nugget).
 * @param l1 Hyperparameter for the first dimension.
 * @param l2 Hyperparameter for the second dimension.
 */
void generate_K_matrix(vector<vector<double>> &K, long n, double h, double t, double l1, double l2) {
    unsigned int m = static_cast<unsigned int>(sqrt(n));
    double l1_sq = 2.0 * l1 * l1;
    double l2_sq = 2.0 * l2 * l2;

    for (long i = 0; i < n; i++) {
        for (long j = 0; j < n; j++) {
            double term1 = pow((floor(i / m) - floor(j / m)) * h, 2) / l1_sq;
            double term2 = pow((fmod(i, m) - fmod(j, m)) * h, 2) / l2_sq;
            K[i][j] = (1.0 / sqrt(2.0 * M_PI)) * exp(-1.0 * (term1 + term2));
        }
        K[i][i] += t; // Add tolerance to the diagonal
    }
}

/**
 * @brief Performs in-place Doolittle LU decomposition of matrix K.
 * @param K The matrix to be decomposed. The lower triangle will contain L (with unit diagonal implied) and the upper triangle will contain U.
 * @param n The dimension of the matrix.
 */
void LU_decompose(vector<vector<double>> &K, long n) {
    vector<double> M(n, 1.0); // Stores multipliers for each row
    for (int k = 0; k < n - 1; k++) {
        #pragma omp parallel for shared(K, k, M) firstprivate(n) proc_bind(close)
        for (int i = k + 1; i < n; i++) {
            M[i] = K[i][k] / K[k][k];
            for (int j = k + 1; j < n; j++) {
                K[i][j] -= M[i] * K[k][j];
            }
            K[i][k] = M[i];
        }
    }
}

/**
 * @brief Generates the covariance vectors between validation and training points.
 * @param k Matrix where each row is a k_star vector (output).
 * @param n Number of training points.
 * @param nval Number of validation points.
 * @param l1 Hyperparameter for the first dimension.
 * @param l2 Hyperparameter for the second dimension.
 * @param h Grid spacing for training data.
 */
void generate_k_vector(vector<vector<double>> &k, long n, long nval, double l1, double l2, double h) {
    int m = static_cast<int>(sqrt(n));
    int mval = static_cast<int>(sqrt(nval));
    double hval = 1.0 / (mval + 1);
    double l1_sq = 2.0 * l1 * l1;
    double l2_sq = 2.0 * l2 * l2;

    for (long i = 0; i < nval; i++) {
        for (long j = 0; j < n; j++) {
            double term1 = pow((floor(j / m) * h) - (floor(i / mval) * hval), 2) / l1_sq;
            double term2 = pow((fmod(j, m) * h) - (fmod(i, mval) * hval), 2) / l2_sq;
            k[i][j] = (1.0 / sqrt(2.0 * M_PI)) * exp(-1.0 * (term1 + term2));
        }
    }
}

/**
 * @brief Solves the lower triangular system Ly = f (forward substitution).
 * @param K The LU-decomposed matrix.
 * @param f The right-hand side vector.
 * @param n The size of the system.
 * @return The solution vector y.
 */
vector<double> L_solve(const vector<vector<double>> &K, const vector<double> &f, long n) {
    vector<double> y(n, 0.0);
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < i; j++) {
            sum += K[i][j] * y[j];
        }
        y[i] = f[i] - sum;
    }
    return y;
}

/**
 * @brief Solves the upper triangular system Ux = y (backward substitution).
 * @param K The LU-decomposed matrix.
 * @param y1 The right-hand side vector (result from L_solve).
 * @param n The size of the system.
 * @return The final solution vector x.
 */
vector<double> U_solve(const vector<vector<double>> &K, const vector<double> &y1, long n) {
    vector<double> y(n, 0.0);
    for (int i = n - 1; i >= 0; i--) {
        double sum = 0.0;
        for (int j = n - 1; j > i; j--) {
            sum += K[i][j] * y[j];
        }
        y[i] = (y1[i] - sum) / K[i][i];
    }
    return y;
}

/**
 * @brief Solves the system Kx = f using the pre-computed LU decomposition and predicts f_star.
 * @param K LU-decomposed kernel matrix.
 * @param f Training labels.
 * @param k Covariance vectors between validation and training points.
 * @param fstar Vector for predicted values (output).
 * @param n Number of training points.
 * @param nval Number of validation points.
 */
void solve_and_predict(const vector<vector<double>> &K, const vector<double> &f, const vector<vector<double>> &k, vector<double> &fstar, long n, long nval) {
    vector<double> y1 = L_solve(K, f, n);
    vector<double> y2 = U_solve(K, y1, n);

    fill(fstar.begin(), fstar.end(), 0.0); // Reset predictions
    for (int i = 0; i < nval; i++) {
        for (int j = 0; j < n; j++) {
            fstar[i] += k[i][j] * y2[j];
        }
    }
}

/**
 * @brief Main Gaussian Process Regression routine for a given set of hyperparameters.
 * @param f Training labels.
 * @param fstar Vector for predicted values (output).
 * @param K Kernel matrix (workspace).
 * @param k Covariance vectors (workspace).
 * @param l1 Hyperparameter for the first dimension.
 * @param l2 Hyperparameter for the second dimension.
 * @param n Number of training points.
 * @param nval Number of validation points.
 */
void GPR(const vector<double> &f, vector<double> &fstar, vector<vector<double>> &K, vector<vector<double>> &k, double l1, double l2, long n, long nval) {
    unsigned int m = static_cast<unsigned int>(sqrt(n));
    double t = 0.01;
    double h = 1.0 / (m + 1);

    generate_K_matrix(K, n, h, t, l1, l2);
    generate_k_vector(k, n, nval, l1, l2, h);
    LU_decompose(K, n);
    solve_and_predict(K, f, k, fstar, n, nval);
}

/**
 * @brief Calculates the Mean Squared Error between predicted and actual values.
 * @param fval Actual validation labels.
 * @param fstar Predicted values.
 * @return The MSE value.
 */
double mse(const vector<double> &fval, const vector<double> &fstar) {
    double sum = 0.0;
    for (size_t i = 0; i < fval.size(); i++) {
        sum += pow(fstar[i] - fval[i], 2);
    }
    return sum / fval.size();
}

/**
 * @brief Updates the optimal hyperparameter set if the current error is lower.
 * @param l1 Current value of l1.
 * @param l2 Current value of l2.
 * @param error Current MSE.
 * @param opt Vector storing the best [l1, l2, error] found so far.
 */
void check_for_optimum(double l1, double l2, double error, vector<double> &opt) {
    if (error < opt[2]) {
        opt[0] = l1;
        opt[1] = l2;
        opt[2] = error;
    }
}

////////////////////////////////////////////////////
int main(int argc, char *argv[]) {
    if (argc != 4) {
        cerr << "Usage: " << argv[0] << " <grid_dimension> <dataset_choice> <num_threads>" << endl;
        return 1;
    }

    int m_total = atoi(argv[1]);
    int dataset_choice = atoi(argv[2]);
    int num_threads = atoi(argv[3]);

    omp_set_nested(true);
    omp_set_num_threads(num_threads);

    // Data Splitting
    double split = 0.7;
    unsigned int m_train = static_cast<unsigned int>(floor(split * m_total));
    unsigned int m_val = m_total - m_train;
    long n_train = m_train * m_train;
    long n_val = m_val * m_val;

    cout << "Total grid size: " << m_total << "x" << m_total << endl;
    cout << "Training on " << m_train << "x" << m_train << " (" << n_train << " points)" << endl;
    cout << "Validating on " << m_val << "x" << m_val << " (" << n_val << " points)" << endl;
    cout << "Using " << num_threads << " OpenMP threads." << endl;

    // Data Generation
    vector<double> f_train(n_train);
    vector<double> f_val(n_val);
    generate_label(f_train, m_train, dataset_choice);
    generate_label(f_val, m_val, dataset_choice);

    // Workspace Allocation (reused in each iteration)
    vector<double> f_star_pred(n_val);
    vector<vector<double>> K(n_train, vector<double>(n_train));
    vector<vector<double>> k(n_val, vector<double>(n_train));
    vector<double> opt_params = {0.0, 0.0, DBL_MAX}; // {best_l1, best_l2, min_error}

    // Hyperparameter Grid Search
    double hp_max = 1.0;
    double hp_min = 0.1;
    int hp_steps = 10;
    double hp_step_size = (hp_max - hp_min) / (hp_steps - 1);

    cout << "\nStarting hyperparameter grid search..." << endl;
    double start_time = omp_get_wtime();

    for (int i = 0; i < hp_steps; ++i) {
        double l1 = hp_min + i * hp_step_size;
        for (int j = 0; j < hp_steps; ++j) {
            double l2 = hp_min + j * hp_step_size;

            GPR(f_train, f_star_pred, K, k, l1, l2, n_train, n_val);
            double current_mse = mse(f_val, f_star_pred);
            check_for_optimum(l1, l2, current_mse, opt_params);
            
            // Optional: Print progress
            // cout << "l1=" << l1 << ", l2=" << l2 << ", MSE=" << current_mse << endl;
        }
    }

    double end_time = omp_get_wtime();
    cout << "Grid search complete." << endl;
    cout << "-------------------------------------------" << endl;
    cout << "Total Execution Time: " << end_time - start_time << " seconds" << endl;
    cout << "Optimum Hyperparameters Found:" << endl;
    cout << "l1: " << opt_params[0] << endl;
    cout << "l2: " << opt_params[1] << endl;
    cout << "Minimum MSE: " << opt_params[2] << endl;
    cout << "-------------------------------------------" << endl;

    return 0;
}
