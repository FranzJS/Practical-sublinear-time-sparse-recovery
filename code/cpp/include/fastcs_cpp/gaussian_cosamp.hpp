#pragma once

#include "fastcs_cpp/sparse_signal.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastcs_cpp {

struct GaussianCosampOptions {
  int max_iters = 10;
  double relative_tolerance = 1e-4;
  double ridge = 1e-10;
};

struct GaussianCosampResult {
  Index signal_length = 0;
  std::vector<Index> support;
  std::vector<double> values;
  int iterations = 0;
  double final_residual_norm = 0.0;
  bool converged = false;
};

class GaussianMatrixOperator {
 public:
  GaussianMatrixOperator(std::size_t rows, Index cols, std::uint64_t seed);

  std::size_t rows() const { return rows_; }
  Index cols() const { return cols_; }
  std::uint64_t seed() const { return seed_; }
  double entry(std::size_t row, Index col) const;

  std::vector<double> multiply_dense(const std::vector<double>& values) const;
  std::vector<double> multiply_support(const std::vector<Index>& support, const std::vector<double>& values) const;
  std::vector<double> transpose_multiply(const std::vector<double>& values) const;

 private:
  std::size_t rows_ = 0;
  Index cols_ = 0;
  std::uint64_t seed_ = 0;
  double scale_ = 1.0;
};

GaussianCosampResult gaussian_cosamp_recover(
    const GaussianMatrixOperator& matrix,
    const std::vector<double>& measurements,
    std::size_t output_sparsity,
    const GaussianCosampOptions& options = {});

std::vector<double> gaussian_least_squares_on_support(
    const GaussianMatrixOperator& matrix,
    const std::vector<double>& measurements,
    const std::vector<Index>& support,
    double ridge);

}  // namespace fastcs_cpp
