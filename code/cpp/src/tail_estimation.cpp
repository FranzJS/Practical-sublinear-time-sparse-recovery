#include "fastcs_cpp/tail_estimation.hpp"

#include "fastcs_cpp/hash_utils.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fastcs_cpp {

std::string normalize_tail_estimation_model(const std::string& model) {
  if (model == "legacy") {
    return "default";
  }
  if (model == "default" || model == "alpha-calibrated" || model == "alpha-hit-calibrated") {
    return model;
  }
  throw std::invalid_argument("unsupported tail estimation model");
}

TailEstimatorPlan TailEstimatorPlan::random(Index n_value, std::size_t k_value, double alpha_sample_value, int c0_value, std::size_t repetitions_value, std::mt19937_64& rng, const std::string& model) {
  if (n_value < 1 || k_value < 1 || alpha_sample_value <= 0.0 || c0_value < 1 || repetitions_value < 1) {
    throw std::invalid_argument("invalid tail-estimator parameters");
  }
  TailEstimatorPlan plan;
  plan.n = n_value;
  plan.k = k_value;
  plan.alpha_sample = alpha_sample_value;
  plan.c0 = c0_value;
  plan.repetitions = repetitions_value;
  plan.estimation_model = normalize_tail_estimation_model(model);
  plan.mask_seeds.resize(repetitions_value);
  plan.weight_seeds_a.resize(repetitions_value);
  plan.weight_seeds_b.resize(repetitions_value);
  for (std::size_t row = 0; row < repetitions_value; ++row) {
    plan.mask_seeds[row] = rng();
    plan.weight_seeds_a[row] = rng();
    plan.weight_seeds_b[row] = rng();
  }
  return plan;
}

double TailEstimatorPlan::sample_probability() const {
  return std::min(1.0, 1.0 / (alpha_sample * static_cast<double>(k)));
}

double TailEstimatorPlan::block_hit_probability() const {
  return 1.0 - std::pow(1.0 - sample_probability(), static_cast<double>(c0) * static_cast<double>(k));
}

double TailEstimatorPlan::estimate_scale_factor() const {
  if (estimation_model == "default") {
    return 1.0;
  }
  if (estimation_model == "alpha-calibrated") {
    return alpha_sample;
  }
  return alpha_sample / std::max(block_hit_probability(), std::numeric_limits<double>::min());
}

TailEstimatorMeasurement TailEstimatorPlan::measure_dense(const std::vector<double>& values) const {
  if (values.size() != n) {
    throw std::invalid_argument("dense tail-estimator input has wrong length");
  }
  TailEstimatorMeasurement measurement{std::vector<double>(repetitions, 0.0)};
  const double probability = sample_probability();
  for (std::size_t row = 0; row < repetitions; ++row) {
    double total = 0.0;
    for (Index index = 0; index < n; ++index) {
      if (hash_to_uniform(mask_seeds[row], index) < probability) {
        total += hash_to_normal(weight_seeds_a[row], weight_seeds_b[row], index) * values[static_cast<std::size_t>(index)];
      }
    }
    measurement.values[row] = total;
  }
  return measurement;
}

TailEstimatorMeasurement TailEstimatorPlan::measure_sparse(const std::vector<Index>& support, const std::vector<double>& values) const {
  if (support.size() != values.size()) {
    throw std::invalid_argument("sparse tail-estimator support and values must match");
  }
  TailEstimatorMeasurement measurement{std::vector<double>(repetitions, 0.0)};
  const double probability = sample_probability();
  for (std::size_t row = 0; row < repetitions; ++row) {
    double total = 0.0;
    for (std::size_t j = 0; j < support.size(); ++j) {
      const Index index = support[j];
      if (index >= n) {
        throw std::invalid_argument("tail-estimator index out of range");
      }
      if (hash_to_uniform(mask_seeds[row], index) < probability) {
        total += hash_to_normal(weight_seeds_a[row], weight_seeds_b[row], index) * values[j];
      }
    }
    measurement.values[row] = total;
  }
  return measurement;
}

double TailEstimatorPlan::estimate_per_k_from_measurement(const TailEstimatorMeasurement& measurement) const {
  if (measurement.values.empty()) {
    throw std::invalid_argument("empty tail measurement");
  }
  std::vector<double> squares(measurement.values.size());
  for (std::size_t i = 0; i < measurement.values.size(); ++i) {
    squares[i] = measurement.values[i] * measurement.values[i];
  }
  const std::size_t mid = squares.size() / 2;
  std::nth_element(squares.begin(), squares.begin() + static_cast<std::ptrdiff_t>(mid), squares.end());
  double median = squares[mid];
  if (squares.size() % 2 == 0) {
    const double upper = median;
    std::nth_element(squares.begin(), squares.begin() + static_cast<std::ptrdiff_t>(mid - 1), squares.begin() + static_cast<std::ptrdiff_t>(mid));
    median = 0.5 * (squares[mid - 1] + upper);
  }
  return estimate_scale_factor() * median;
}

double TailEstimatorPlan::estimate_total_from_measurement(const TailEstimatorMeasurement& measurement) const {
  return static_cast<double>(k) * estimate_per_k_from_measurement(measurement);
}

}  // namespace fastcs_cpp
