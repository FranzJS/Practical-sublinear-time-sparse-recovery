#pragma once

#include "fastcs_cpp/coding.hpp"
#include "fastcs_cpp/count_sketch.hpp"
#include "fastcs_cpp/manuscript_signals.hpp"
#include "fastcs_cpp/tail_estimation.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace fastcs_cpp {

struct Fischer2025Parameters {
  Index n = 0;
  std::size_t k = 0;
  double epsilon = 1.0;
  int d_hash = 3;
  std::string coding_scheme = "structured-balanced";
  double alpha_bucket = 3.0;
  double alpha_signature = 1.0;
  double structured_redundancy_factor = 1.1;
  int structured_min_symbol_errors = 1;
  int structured_min_inner_distance = 2;
  double alpha_count_sketch = 3.0;
  int count_sketch_depth = 1;
  double theta_accept = 1.5;
  double beta_output = 3.0;
  double alpha_sample = 8.0;
  int c0 = 128;
  std::string tail_estimation_model = "default";
  int tail_repetitions = 100;
  double decode_max_distance_fraction = 0.15;
  bool compute_code_distance_diagnostics = false;

  void validate() const;
  std::size_t bucket_count() const;
  int signature_length() const;
  std::size_t count_sketch_width() const;
  std::size_t output_cap() const;
};

struct Fischer2025Measurement {
  TailEstimatorMeasurement tail_measurement;
  CountSketchMeasurement count_sketch_measurement;
  std::vector<std::vector<double>> bucket_table;
};

struct RecoveryDiagnostics {
  double tail_estimate_per_k = 0.0;
  double tail_estimate_total = 0.0;
  double acceptance_threshold = 0.0;
  std::string tail_estimation_model;
  std::size_t bucket_pops = 0;
  std::size_t accepted_candidates = 0;
  std::size_t invalid_decodes = 0;
  std::size_t duplicate_candidates = 0;
  std::size_t below_threshold = 0;
  std::size_t count_sketch_queries = 0;
  std::size_t max_queue_size = 0;
  std::string coding_scheme;
  int codebook_min_distance = -1;
  double tail_block_hit_probability = 0.0;
};

struct RecoveryResult {
  Index signal_length = 0;
  std::vector<Index> support;
  std::vector<double> values;
  std::vector<Index> candidate_support;
  std::vector<double> candidate_values;
  RecoveryDiagnostics diagnostics;
};

class Fischer2025Plan {
 public:
  Fischer2025Parameters params;
  StructuredBalancedCodebook codebook;
  CountSketchPlan count_sketch;
  TailEstimatorPlan tail_estimator;
  std::uint64_t seed = 0;
  std::vector<std::uint64_t> bucket_seeds;
  std::vector<std::uint64_t> sigma_seeds;

  static Fischer2025Plan random(const Fischer2025Parameters& params, std::uint64_t seed);
  Fischer2025Measurement measure_dense(const std::vector<double>& values) const;
  Fischer2025Measurement measure_sparse(const std::vector<Index>& support, const std::vector<double>& values) const;
  Fischer2025Measurement measure_signal(const Signal& signal) const;
  RecoveryResult recover(const Fischer2025Measurement& measurement) const;
  RecoveryResult measure_and_recover(const Signal& signal) const;

 private:
  Fischer2025Plan(const Fischer2025Parameters& params, StructuredBalancedCodebook codebook, CountSketchPlan count_sketch, TailEstimatorPlan tail_estimator, std::uint64_t seed, std::vector<std::uint64_t> bucket_seeds, std::vector<std::uint64_t> sigma_seeds);
  std::vector<std::size_t> bucket_indices_for_index(Index index) const;
  std::vector<int> signed_codeword(Index index) const;
};

}  // namespace fastcs_cpp
