#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace fastcs_cpp {

using Index = std::uint64_t;

struct SparseSignal {
  Index n = 0;
  std::vector<Index> support;
  std::vector<double> values;

  SparseSignal() = default;
  SparseSignal(Index n_value, std::vector<Index> support_value, std::vector<double> values_value);

  std::size_t nnz() const { return support.size(); }
  double l2_norm() const;
  void scale_in_place(double scale);
  SparseSignal scaled(double scale) const;
  std::vector<double> to_dense() const;
  std::vector<Index> top_k_support(std::size_t k) const;
  double best_k_tail_norm(std::size_t k) const;
  double error_norm_against(const std::vector<Index>& estimate_support, const std::vector<double>& estimate_values) const;
};

double l2_norm(const std::vector<double>& values);
std::vector<Index> top_k_support_dense(const std::vector<double>& values, std::size_t k);
double best_k_tail_norm_dense(const std::vector<double>& values, std::size_t k);
double error_norm_dense(const std::vector<double>& truth, const std::vector<Index>& support, const std::vector<double>& values);
std::vector<Index> sample_support(Index n, std::size_t count, std::mt19937_64& rng);
int random_sign(std::mt19937_64& rng);
std::vector<double> random_signs(std::size_t count, std::mt19937_64& rng);

}  // namespace fastcs_cpp
