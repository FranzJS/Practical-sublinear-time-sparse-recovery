#include "fastcs_cpp/gaussian_cosamp.hpp"

#include "fastcs_cpp/hash_utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace fastcs_cpp {
namespace {
constexpr std::uint64_t GAUSSIAN_SEED_A = 0xA0761D6478BD642FULL;
constexpr std::uint64_t GAUSSIAN_SEED_B = 0xE7037ED1A0B428DBULL;

void validate_measurement_shape(const GaussianMatrixOperator& matrix, const std::vector<double>& values) {
  if (values.size() != matrix.rows()) {
    throw std::invalid_argument("measurement vector length does not match Gaussian matrix row count");
  }
}

std::vector<std::size_t> largest_local_indices_by_magnitude(const std::vector<double>& values, std::size_t count) {
  if (count == 0 || values.empty()) {
    return {};
  }
  count = std::min(count, values.size());
  std::vector<std::size_t> order(values.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  if (count < order.size()) {
    std::nth_element(order.begin(), order.end() - static_cast<std::ptrdiff_t>(count), order.end(), [&](std::size_t a, std::size_t b) {
      return std::abs(values[a]) < std::abs(values[b]);
    });
    order.erase(order.begin(), order.end() - static_cast<std::ptrdiff_t>(count));
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    const double abs_a = std::abs(values[a]);
    const double abs_b = std::abs(values[b]);
    if (abs_a == abs_b) {
      return a < b;
    }
    return abs_a > abs_b;
  });
  return order;
}

std::vector<Index> largest_global_indices_by_magnitude(const std::vector<double>& values, std::size_t count) {
  const auto local = largest_local_indices_by_magnitude(values, count);
  std::vector<Index> indices;
  indices.reserve(local.size());
  for (std::size_t index : local) {
    indices.push_back(static_cast<Index>(index));
  }
  return indices;
}

std::vector<Index> sorted_union(std::vector<Index> left, const std::vector<Index>& right) {
  left.insert(left.end(), right.begin(), right.end());
  std::sort(left.begin(), left.end());
  left.erase(std::unique(left.begin(), left.end()), left.end());
  return left;
}

bool cholesky_solve(std::vector<double> matrix, std::vector<double> rhs, std::size_t size, std::vector<double>& solution) {
  for (std::size_t i = 0; i < size; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double sum = matrix[i * size + j];
      for (std::size_t k = 0; k < j; ++k) {
        sum -= matrix[i * size + k] * matrix[j * size + k];
      }
      if (i == j) {
        if (!(sum > 0.0) || !std::isfinite(sum)) {
          return false;
        }
        matrix[i * size + j] = std::sqrt(sum);
      } else {
        matrix[i * size + j] = sum / matrix[j * size + j];
      }
    }
    for (std::size_t j = i + 1; j < size; ++j) {
      matrix[i * size + j] = 0.0;
    }
  }

  std::vector<double> y(size, 0.0);
  for (std::size_t i = 0; i < size; ++i) {
    double sum = rhs[i];
    for (std::size_t j = 0; j < i; ++j) {
      sum -= matrix[i * size + j] * y[j];
    }
    y[i] = sum / matrix[i * size + i];
  }

  solution.assign(size, 0.0);
  for (std::size_t offset = 0; offset < size; ++offset) {
    const std::size_t i = size - 1 - offset;
    double sum = y[i];
    for (std::size_t j = i + 1; j < size; ++j) {
      sum -= matrix[j * size + i] * solution[j];
    }
    solution[i] = sum / matrix[i * size + i];
  }
  return true;
}

std::vector<double> residual_after_support(const GaussianMatrixOperator& matrix, const std::vector<double>& measurements, const std::vector<Index>& support, const std::vector<double>& values) {
  auto predicted = matrix.multiply_support(support, values);
  std::vector<double> residual(measurements.size());
  for (std::size_t i = 0; i < measurements.size(); ++i) {
    residual[i] = measurements[i] - predicted[i];
  }
  return residual;
}
}  // namespace

GaussianMatrixOperator::GaussianMatrixOperator(std::size_t rows, Index cols, std::uint64_t seed)
    : rows_(rows), cols_(cols), seed_(seed), scale_(rows == 0 ? 1.0 : 1.0 / std::sqrt(static_cast<double>(rows))) {
  if (rows_ < 1 || cols_ < 1) {
    throw std::invalid_argument("Gaussian matrix dimensions must be positive");
  }
}

double GaussianMatrixOperator::entry(std::size_t row, Index col) const {
  if (row >= rows_ || col >= cols_) {
    throw std::invalid_argument("Gaussian matrix entry index out of range");
  }
  return scale_ * hash_to_normal(seed_ ^ GAUSSIAN_SEED_A, seed_ ^ GAUSSIAN_SEED_B, col, static_cast<std::uint64_t>(row));
}

std::vector<double> GaussianMatrixOperator::multiply_dense(const std::vector<double>& values) const {
  if (values.size() != static_cast<std::size_t>(cols_)) {
    throw std::invalid_argument("dense signal length does not match Gaussian matrix column count");
  }
  std::vector<double> output(rows_, 0.0);
  for (std::size_t row = 0; row < rows_; ++row) {
    double sum = 0.0;
    for (Index col = 0; col < cols_; ++col) {
      sum += entry(row, col) * values[static_cast<std::size_t>(col)];
    }
    output[row] = sum;
  }
  return output;
}

std::vector<double> GaussianMatrixOperator::multiply_support(const std::vector<Index>& support, const std::vector<double>& values) const {
  if (support.size() != values.size()) {
    throw std::invalid_argument("support and values must have matching sizes");
  }
  std::vector<double> output(rows_, 0.0);
  for (std::size_t pos = 0; pos < support.size(); ++pos) {
    const Index col = support[pos];
    if (col >= cols_) {
      throw std::invalid_argument("support index exceeds Gaussian matrix column count");
    }
    const double value = values[pos];
    for (std::size_t row = 0; row < rows_; ++row) {
      output[row] += entry(row, col) * value;
    }
  }
  return output;
}

std::vector<double> GaussianMatrixOperator::transpose_multiply(const std::vector<double>& values) const {
  validate_measurement_shape(*this, values);
  if (cols_ > static_cast<Index>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("Gaussian transpose output exceeds platform vector size");
  }
  std::vector<double> output(static_cast<std::size_t>(cols_), 0.0);
  for (std::size_t row = 0; row < rows_; ++row) {
    const double value = values[row];
    for (Index col = 0; col < cols_; ++col) {
      output[static_cast<std::size_t>(col)] += entry(row, col) * value;
    }
  }
  return output;
}

std::vector<double> gaussian_least_squares_on_support(
    const GaussianMatrixOperator& matrix,
    const std::vector<double>& measurements,
    const std::vector<Index>& support,
    double ridge) {
  validate_measurement_shape(matrix, measurements);
  if (support.empty()) {
    return {};
  }
  if (ridge < 0.0 || !std::isfinite(ridge)) {
    throw std::invalid_argument("ridge must be finite and non-negative");
  }

  const std::size_t size = support.size();
  std::vector<double> gram(size * size, 0.0);
  std::vector<double> rhs(size, 0.0);
  std::vector<double> row_values(size, 0.0);
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t j = 0; j < size; ++j) {
      row_values[j] = matrix.entry(row, support[j]);
      rhs[j] += row_values[j] * measurements[row];
    }
    for (std::size_t i = 0; i < size; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        gram[i * size + j] += row_values[i] * row_values[j];
      }
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    for (std::size_t j = i + 1; j < size; ++j) {
      gram[i * size + j] = gram[j * size + i];
    }
  }

  double trace = 0.0;
  for (std::size_t i = 0; i < size; ++i) {
    trace += gram[i * size + i];
  }
  const double base_ridge = std::max(ridge * std::max(1.0, trace / static_cast<double>(size)), std::numeric_limits<double>::epsilon());
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto regularized = gram;
    const double lambda = base_ridge * std::pow(10.0, attempt);
    for (std::size_t i = 0; i < size; ++i) {
      regularized[i * size + i] += lambda;
    }
    std::vector<double> solution;
    if (cholesky_solve(std::move(regularized), rhs, size, solution)) {
      return solution;
    }
  }
  throw std::runtime_error("Gaussian least-squares normal equations were not positive definite");
}

GaussianCosampResult gaussian_cosamp_recover(
    const GaussianMatrixOperator& matrix,
    const std::vector<double>& measurements,
    std::size_t output_sparsity,
    const GaussianCosampOptions& options) {
  validate_measurement_shape(matrix, measurements);
  if (output_sparsity < 1) {
    throw std::invalid_argument("output_sparsity must be positive");
  }
  if (options.max_iters < 1) {
    throw std::invalid_argument("max_iters must be positive");
  }
  if (options.relative_tolerance < 0.0 || !std::isfinite(options.relative_tolerance)) {
    throw std::invalid_argument("relative_tolerance must be finite and non-negative");
  }
  if (matrix.cols() > static_cast<Index>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("Gaussian CoSaMP output exceeds platform vector size");
  }

  const std::size_t s = std::min<std::size_t>(output_sparsity, static_cast<std::size_t>(matrix.cols()));
  const std::size_t identification_count = s > std::numeric_limits<std::size_t>::max() / 2 ? std::numeric_limits<std::size_t>::max() : 2 * s;
  std::vector<Index> support;
  std::vector<double> values;
  std::vector<double> residual = measurements;
  const double y_norm = l2_norm(measurements);
  const double stop_scale = std::max(y_norm, std::numeric_limits<double>::epsilon());
  double previous_residual_norm = l2_norm(residual);

  GaussianCosampResult result;
  result.signal_length = matrix.cols();
  result.final_residual_norm = previous_residual_norm;
  result.converged = previous_residual_norm <= options.relative_tolerance * stop_scale;

  for (int iteration = 1; iteration <= options.max_iters; ++iteration) {
    result.iterations = iteration;
    auto proxy = matrix.transpose_multiply(residual);
    auto omega = largest_global_indices_by_magnitude(proxy, identification_count);
    auto merged = sorted_union(support, omega);
    if (merged.empty()) {
      result.converged = true;
      break;
    }

    auto merged_values = gaussian_least_squares_on_support(matrix, measurements, merged, options.ridge);
    auto keep_local = largest_local_indices_by_magnitude(merged_values, s);
    support.clear();
    support.reserve(keep_local.size());
    for (std::size_t local_index : keep_local) {
      support.push_back(merged[local_index]);
    }
    std::sort(support.begin(), support.end());
    values = gaussian_least_squares_on_support(matrix, measurements, support, options.ridge);
    residual = residual_after_support(matrix, measurements, support, values);
    const double residual_norm = l2_norm(residual);
    result.final_residual_norm = residual_norm;
    if (residual_norm <= options.relative_tolerance * stop_scale) {
      result.converged = true;
      break;
    }
    if (previous_residual_norm > 0.0 && std::abs(previous_residual_norm - residual_norm) <= options.relative_tolerance * previous_residual_norm) {
      result.converged = true;
      break;
    }
    previous_residual_norm = residual_norm;
  }

  result.support = std::move(support);
  result.values = std::move(values);
  return result;
}

}  // namespace fastcs_cpp
