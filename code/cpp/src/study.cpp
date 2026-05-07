#include "fastcs_cpp/study.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace fastcs_cpp {

MeasurementBreakdown measurement_breakdown(const Fischer2025Parameters& params) {
  MeasurementBreakdown breakdown;
  breakdown.bucket_measurements = params.bucket_count() * static_cast<std::size_t>(params.signature_length());
  breakdown.count_sketch_measurements = params.count_sketch_width() * static_cast<std::size_t>(params.count_sketch_depth);
  breakdown.tail_measurements = static_cast<std::size_t>(params.tail_repetitions);
  breakdown.measurement_count = breakdown.bucket_measurements + breakdown.count_sketch_measurements + breakdown.tail_measurements;
  return breakdown;
}

std::size_t measurement_count(const Fischer2025Parameters& params) {
  return measurement_breakdown(params).measurement_count;
}

RecoveryMetrics evaluate_recovery(const Signal& signal, const RecoveryResult& result, std::size_t k) {
  RecoveryMetrics metrics;
  std::vector<Index> true_support;
  if (std::holds_alternative<std::vector<double>>(signal)) {
    const auto& dense = std::get<std::vector<double>>(signal);
    metrics.error_norm = error_norm_dense(dense, result.support, result.values);
    metrics.tail_norm = best_k_tail_norm_dense(dense, k);
    true_support = top_k_support_dense(dense, k);
  } else {
    const auto& sparse = std::get<SparseSignal>(signal);
    metrics.error_norm = sparse.error_norm_against(result.support, result.values);
    metrics.tail_norm = sparse.best_k_tail_norm(k);
    true_support = sparse.top_k_support(k);
  }

  std::unordered_set<Index> true_set(true_support.begin(), true_support.end());
  std::unordered_set<Index> recovered_set(result.support.begin(), result.support.end());
  std::size_t overlap = 0;
  for (Index index : recovered_set) {
    if (true_set.contains(index)) {
      ++overlap;
    }
  }
  metrics.support_overlap = overlap;
  metrics.support_recall = true_set.empty() ? 1.0 : static_cast<double>(overlap) / static_cast<double>(true_set.size());
  metrics.support_precision = recovered_set.empty() ? 1.0 : static_cast<double>(overlap) / static_cast<double>(recovered_set.size());
  metrics.support_f1 = (metrics.support_precision + metrics.support_recall == 0.0) ? 0.0 : 2.0 * metrics.support_precision * metrics.support_recall / (metrics.support_precision + metrics.support_recall);
  if (metrics.tail_norm == 0.0) {
    metrics.normalized_l2_over_tail = metrics.error_norm == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
  } else {
    metrics.normalized_l2_over_tail = metrics.error_norm / metrics.tail_norm;
  }
  metrics.estimate_size = result.support.size();
  metrics.candidate_count = result.candidate_support.size();
  metrics.exact_support_recovery = true_set == recovered_set;
  return metrics;
}

int scheduled_count_sketch_depth(double multiplier, Index n) {
  if (multiplier <= 0.0) {
    throw std::invalid_argument("count_sketch_depth_multiplier must be positive");
  }
  return std::max(1, static_cast<int>(std::ceil(multiplier * std::log2(static_cast<double>(std::max<Index>(n, 2))))));
}

double c_constant(const Fischer2025Parameters& params) {
  return static_cast<double>(measurement_count(params)) / (static_cast<double>(params.k) * std::log2(static_cast<double>(std::max<Index>(params.n, 2))));
}

}  // namespace fastcs_cpp
