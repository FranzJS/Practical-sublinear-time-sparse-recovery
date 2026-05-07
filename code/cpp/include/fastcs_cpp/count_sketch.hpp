#pragma once

#include "fastcs_cpp/sparse_signal.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace fastcs_cpp {

struct CountSketchMeasurement {
  std::vector<std::vector<double>> table;
};

class CountSketchPlan {
 public:
  Index n = 0;
  std::size_t width = 0;
  std::size_t depth = 0;
  std::vector<std::uint64_t> bucket_seeds;
  std::vector<std::uint64_t> sign_seeds;

  static CountSketchPlan random(Index n, std::size_t width, std::size_t depth, std::mt19937_64& rng);
  CountSketchMeasurement measure_dense(const std::vector<double>& values) const;
  CountSketchMeasurement measure_sparse(const std::vector<Index>& support, const std::vector<double>& values) const;
  double query(const CountSketchMeasurement& measurement, Index index) const;
};

}  // namespace fastcs_cpp
