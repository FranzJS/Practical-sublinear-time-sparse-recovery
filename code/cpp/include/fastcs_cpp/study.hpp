#pragma once

#include "fastcs_cpp/fischer2025.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace fastcs_cpp {

struct MeasurementBreakdown {
  std::size_t bucket_measurements = 0;
  std::size_t count_sketch_measurements = 0;
  std::size_t tail_measurements = 0;
  std::size_t measurement_count = 0;
};

struct RecoveryMetrics {
  double error_norm = 0.0;
  double tail_norm = 0.0;
  double normalized_l2_over_tail = 0.0;
  double support_recall = 0.0;
  double support_precision = 0.0;
  double support_f1 = 0.0;
  std::size_t support_overlap = 0;
  std::size_t estimate_size = 0;
  std::size_t candidate_count = 0;
  bool exact_support_recovery = false;
};

MeasurementBreakdown measurement_breakdown(const Fischer2025Parameters& params);
std::size_t measurement_count(const Fischer2025Parameters& params);
RecoveryMetrics evaluate_recovery(const Signal& signal, const RecoveryResult& result, std::size_t k);
int scheduled_count_sketch_depth(double multiplier, Index n);
double c_constant(const Fischer2025Parameters& params);

}  // namespace fastcs_cpp
