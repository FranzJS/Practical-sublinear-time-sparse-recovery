#include "fastcs_cpp/count_sketch.hpp"

#include "fastcs_cpp/hash_utils.hpp"

#include <algorithm>
#include <stdexcept>

namespace fastcs_cpp {

CountSketchPlan CountSketchPlan::random(Index n_value, std::size_t width_value, std::size_t depth_value, std::mt19937_64& rng) {
  if (n_value < 1 || width_value < 1 || depth_value < 1) {
    throw std::invalid_argument("invalid Count-Sketch dimensions");
  }
  CountSketchPlan plan;
  plan.n = n_value;
  plan.width = width_value;
  plan.depth = depth_value;
  plan.bucket_seeds.resize(depth_value);
  plan.sign_seeds.resize(depth_value);
  for (std::size_t row = 0; row < depth_value; ++row) {
    plan.bucket_seeds[row] = rng();
    plan.sign_seeds[row] = rng();
  }
  return plan;
}

CountSketchMeasurement CountSketchPlan::measure_dense(const std::vector<double>& values) const {
  if (values.size() != n) {
    throw std::invalid_argument("dense Count-Sketch input has wrong length");
  }
  CountSketchMeasurement measurement{std::vector<std::vector<double>>(depth, std::vector<double>(width, 0.0))};
  for (std::size_t row = 0; row < depth; ++row) {
    auto& target = measurement.table[row];
    const auto bucket_seed = bucket_seeds[row];
    const auto sign_seed = sign_seeds[row];
    for (Index index = 0; index < n; ++index) {
      const double value = values[static_cast<std::size_t>(index)];
      if (value == 0.0) {
        continue;
      }
      const auto bucket = hash_to_bucket(bucket_seed, index, width);
      target[static_cast<std::size_t>(bucket)] += static_cast<double>(hash_to_sign(sign_seed, index)) * value;
    }
  }
  return measurement;
}

CountSketchMeasurement CountSketchPlan::measure_sparse(const std::vector<Index>& support, const std::vector<double>& values) const {
  if (support.size() != values.size()) {
    throw std::invalid_argument("sparse Count-Sketch support and values must match");
  }
  CountSketchMeasurement measurement{std::vector<std::vector<double>>(depth, std::vector<double>(width, 0.0))};
  for (std::size_t row = 0; row < depth; ++row) {
    auto& target = measurement.table[row];
    const auto bucket_seed = bucket_seeds[row];
    const auto sign_seed = sign_seeds[row];
    for (std::size_t j = 0; j < support.size(); ++j) {
      const Index index = support[j];
      if (index >= n) {
        throw std::invalid_argument("sparse Count-Sketch index out of range");
      }
      const auto bucket = hash_to_bucket(bucket_seed, index, width);
      target[static_cast<std::size_t>(bucket)] += static_cast<double>(hash_to_sign(sign_seed, index)) * values[j];
    }
  }
  return measurement;
}

double CountSketchPlan::query(const CountSketchMeasurement& measurement, Index index) const {
  if (index >= n) {
    throw std::invalid_argument("query index out of range");
  }
  std::vector<double> estimates(depth, 0.0);
  for (std::size_t row = 0; row < depth; ++row) {
    const auto bucket = hash_to_bucket(bucket_seeds[row], index, width);
    estimates[row] = measurement.table[row][static_cast<std::size_t>(bucket)] * static_cast<double>(hash_to_sign(sign_seeds[row], index));
  }
  const std::size_t mid = estimates.size() / 2;
  std::nth_element(estimates.begin(), estimates.begin() + static_cast<std::ptrdiff_t>(mid), estimates.end());
  if (estimates.size() % 2 == 1) {
    return estimates[mid];
  }
  const double upper = estimates[mid];
  std::nth_element(estimates.begin(), estimates.begin() + static_cast<std::ptrdiff_t>(mid - 1), estimates.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (estimates[mid - 1] + upper);
}

}  // namespace fastcs_cpp
