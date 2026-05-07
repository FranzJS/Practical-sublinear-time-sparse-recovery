#pragma once

#include "fastcs_cpp/sparse_signal.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace fastcs_cpp {

struct TailEstimatorMeasurement {
  std::vector<double> values;
};

std::string normalize_tail_estimation_model(const std::string& model);

class TailEstimatorPlan {
 public:
  Index n = 0;
  std::size_t k = 0;
  double alpha_sample = 0.0;
  int c0 = 0;
  std::size_t repetitions = 0;
  std::vector<std::uint64_t> mask_seeds;
  std::vector<std::uint64_t> weight_seeds_a;
  std::vector<std::uint64_t> weight_seeds_b;
  std::string estimation_model = "default";

  static TailEstimatorPlan random(Index n, std::size_t k, double alpha_sample, int c0, std::size_t repetitions, std::mt19937_64& rng, const std::string& estimation_model);
  double sample_probability() const;
  double block_hit_probability() const;
  double estimate_scale_factor() const;
  TailEstimatorMeasurement measure_dense(const std::vector<double>& values) const;
  TailEstimatorMeasurement measure_sparse(const std::vector<Index>& support, const std::vector<double>& values) const;
  double estimate_per_k_from_measurement(const TailEstimatorMeasurement& measurement) const;
  double estimate_total_from_measurement(const TailEstimatorMeasurement& measurement) const;
};

}  // namespace fastcs_cpp
