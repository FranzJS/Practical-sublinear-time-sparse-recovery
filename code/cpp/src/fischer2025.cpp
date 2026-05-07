#include "fastcs_cpp/fischer2025.hpp"

#include "fastcs_cpp/hash_utils.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fastcs_cpp {

void Fischer2025Parameters::validate() const {
  if (n < 1 || k < 1 || k > n) {
    throw std::invalid_argument("k must lie in [1, n]");
  }
  if (!(epsilon > 0.0 && epsilon <= 1.0)) {
    throw std::invalid_argument("epsilon must lie in (0, 1]");
  }
  if (d_hash < 1) {
    throw std::invalid_argument("d_hash must be positive");
  }
  if (coding_scheme != "structured-balanced") {
    throw std::invalid_argument("C++ port currently supports structured-balanced coding only");
  }
  if (alpha_bucket <= 0.0 || alpha_signature <= 0.0 || alpha_count_sketch <= 0.0) {
    throw std::invalid_argument("alpha parameters must be positive");
  }
  if (structured_redundancy_factor <= 1.0 || structured_min_symbol_errors < 1 || structured_min_inner_distance < 2) {
    throw std::invalid_argument("invalid structured-code parameters");
  }
  if (count_sketch_depth < 1 || theta_accept < 0.0 || beta_output <= 0.0 || alpha_sample <= 0.0 || c0 < 1 || tail_repetitions < 1) {
    throw std::invalid_argument("invalid algorithm parameters");
  }
  if (decode_max_distance_fraction <= 0.0 || decode_max_distance_fraction > 0.5) {
    throw std::invalid_argument("decode_max_distance_fraction must lie in (0, 0.5]");
  }
}

std::size_t Fischer2025Parameters::bucket_count() const {
  return std::max<std::size_t>(static_cast<std::size_t>(d_hash), static_cast<std::size_t>(std::ceil(alpha_bucket * static_cast<double>(k) / epsilon)));
}

int Fischer2025Parameters::signature_length() const {
  return structured_signature_length(n, structured_redundancy_factor, structured_min_symbol_errors, structured_min_inner_distance);
}

std::size_t Fischer2025Parameters::count_sketch_width() const {
  return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(alpha_count_sketch * static_cast<double>(k) / epsilon)));
}

std::size_t Fischer2025Parameters::output_cap() const {
  return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(beta_output * static_cast<double>(k))));
}

Fischer2025Plan::Fischer2025Plan(const Fischer2025Parameters& params_value, StructuredBalancedCodebook codebook_value, CountSketchPlan count_sketch_value, TailEstimatorPlan tail_estimator_value, std::uint64_t seed_value, std::vector<std::uint64_t> bucket_seed_values, std::vector<std::uint64_t> sigma_seed_values)
    : params(params_value), codebook(std::move(codebook_value)), count_sketch(std::move(count_sketch_value)), tail_estimator(std::move(tail_estimator_value)), seed(seed_value), bucket_seeds(std::move(bucket_seed_values)), sigma_seeds(std::move(sigma_seed_values)) {}

Fischer2025Plan Fischer2025Plan::random(const Fischer2025Parameters& params, std::uint64_t seed) {
  params.validate();
  std::mt19937_64 rng(seed);
  std::vector<std::uint64_t> bucket_seeds(static_cast<std::size_t>(params.d_hash));
  std::vector<std::uint64_t> sigma_seeds(static_cast<std::size_t>(params.signature_length()));
  for (auto& value : bucket_seeds) {
    value = rng();
  }
  for (auto& value : sigma_seeds) {
    value = rng();
  }
  auto codebook = StructuredBalancedCodebook::build(
      params.n,
      params.decode_max_distance_fraction,
      params.structured_redundancy_factor,
      params.structured_min_symbol_errors,
      params.structured_min_inner_distance);
  auto count_sketch = CountSketchPlan::random(params.n, params.count_sketch_width(), static_cast<std::size_t>(params.count_sketch_depth), rng);
  auto tail_estimator = TailEstimatorPlan::random(params.n, params.k, params.alpha_sample, params.c0, static_cast<std::size_t>(params.tail_repetitions), rng, params.tail_estimation_model);
  return Fischer2025Plan(params, std::move(codebook), std::move(count_sketch), std::move(tail_estimator), seed, std::move(bucket_seeds), std::move(sigma_seeds));
}

std::vector<std::size_t> Fischer2025Plan::bucket_indices_for_index(Index index) const {
  std::unordered_set<std::size_t> seen;
  seen.reserve(static_cast<std::size_t>(params.d_hash) * 2);
  std::vector<std::size_t> buckets(static_cast<std::size_t>(params.d_hash));
  const auto bucket_count = params.bucket_count();
  for (int slot = 0; slot < params.d_hash; ++slot) {
    std::uint64_t attempt = 0;
    while (true) {
      auto candidate = static_cast<std::size_t>(hash_to_bucket(bucket_seeds[static_cast<std::size_t>(slot)], index, bucket_count, attempt));
      if (seen.insert(candidate).second) {
        buckets[static_cast<std::size_t>(slot)] = candidate;
        break;
      }
      ++attempt;
    }
  }
  std::sort(buckets.begin(), buckets.end());
  return buckets;
}

std::vector<int> Fischer2025Plan::signed_codeword(Index index) const {
  auto bits = codebook.codeword(index);
  std::vector<int> signed_word(bits.size(), 0);
  for (std::size_t i = 0; i < bits.size(); ++i) {
    signed_word[i] = bits[i] != 0 ? hash_to_sign(sigma_seeds[i], index) : 0;
  }
  return signed_word;
}

Fischer2025Measurement Fischer2025Plan::measure_dense(const std::vector<double>& values) const {
  if (values.size() != params.n) {
    throw std::invalid_argument("dense signal has wrong length");
  }
  std::vector<Index> support;
  std::vector<double> amplitudes;
  support.reserve(values.size());
  amplitudes.reserve(values.size());
  for (Index index = 0; index < params.n; ++index) {
    const double value = values[static_cast<std::size_t>(index)];
    if (value != 0.0) {
      support.push_back(index);
      amplitudes.push_back(value);
    }
  }
  return measure_sparse(support, amplitudes);
}

Fischer2025Measurement Fischer2025Plan::measure_sparse(const std::vector<Index>& support, const std::vector<double>& values) const {
  if (support.size() != values.size()) {
    throw std::invalid_argument("support and values must match");
  }
  auto tail_measurement = tail_estimator.measure_sparse(support, values);
  auto count_sketch_measurement = count_sketch.measure_sparse(support, values);
  std::vector<std::vector<double>> bucket_table(params.bucket_count(), std::vector<double>(static_cast<std::size_t>(params.signature_length()), 0.0));
  for (std::size_t j = 0; j < support.size(); ++j) {
    const Index index = support[j];
    const double amplitude = values[j];
    const auto signature = signed_codeword(index);
    const auto buckets = bucket_indices_for_index(index);
    for (auto bucket : buckets) {
      auto& row = bucket_table[bucket];
      for (std::size_t pos = 0; pos < signature.size(); ++pos) {
        row[pos] += amplitude * static_cast<double>(signature[pos]);
      }
    }
  }
  return Fischer2025Measurement{std::move(tail_measurement), std::move(count_sketch_measurement), std::move(bucket_table)};
}

Fischer2025Measurement Fischer2025Plan::measure_signal(const Signal& signal) const {
  if (std::holds_alternative<std::vector<double>>(signal)) {
    return measure_dense(std::get<std::vector<double>>(signal));
  }
  const auto& sparse = std::get<SparseSignal>(signal);
  if (sparse.n != params.n) {
    throw std::invalid_argument("sparse signal length mismatch");
  }
  return measure_sparse(sparse.support, sparse.values);
}

RecoveryResult Fischer2025Plan::recover(const Fischer2025Measurement& measurement) const {
  const double tail_per_k = tail_estimator.estimate_per_k_from_measurement(measurement.tail_measurement);
  const double tail_total = tail_estimator.estimate_total_from_measurement(measurement.tail_measurement);
  const double threshold = params.theta_accept * (params.epsilon / static_cast<double>(params.k)) * tail_total;

  auto residual = measurement.bucket_table;
  std::deque<std::size_t> queue;
  for (std::size_t bucket = 0; bucket < params.bucket_count(); ++bucket) {
    queue.push_back(bucket);
  }
  std::size_t max_queue_size = queue.size();
  std::unordered_map<Index, double> cached;
  std::unordered_set<Index> recovered;
  std::vector<Index> candidate_support;
  std::vector<double> candidate_values;

  std::size_t bucket_pops = 0;
  std::size_t accepted_candidates = 0;
  std::size_t invalid_decodes = 0;
  std::size_t duplicate_candidates = 0;
  std::size_t below_threshold = 0;
  std::size_t count_sketch_queries = 0;

  while (!queue.empty()) {
    max_queue_size = std::max(max_queue_size, queue.size());
    const auto bucket = queue.front();
    queue.pop_front();
    ++bucket_pops;
    auto bits = top_half_indicator(residual[bucket]);
    auto decoded = codebook.decode(bits);
    if (!decoded.index.has_value()) {
      ++invalid_decodes;
      continue;
    }
    const Index index = *decoded.index;
    auto cache_it = cached.find(index);
    if (cache_it == cached.end()) {
      cache_it = cached.emplace(index, count_sketch.query(measurement.count_sketch_measurement, index)).first;
      ++count_sketch_queries;
    }
    const double value = cache_it->second;
    if (recovered.contains(index)) {
      ++duplicate_candidates;
      continue;
    }
    if (value * value < threshold) {
      ++below_threshold;
      continue;
    }
    recovered.insert(index);
    candidate_support.push_back(index);
    candidate_values.push_back(value);
    ++accepted_candidates;

    const auto signature = signed_codeword(index);
    const auto target_buckets = bucket_indices_for_index(index);
    for (auto target_bucket : target_buckets) {
      queue.push_back(target_bucket);
      auto& row = residual[target_bucket];
      for (std::size_t pos = 0; pos < signature.size(); ++pos) {
        row[pos] -= static_cast<double>(signature[pos]) * value;
      }
    }
  }

  std::vector<std::size_t> order(candidate_values.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return std::abs(candidate_values[a]) > std::abs(candidate_values[b]);
  });
  const std::size_t keep_count = std::min(params.output_cap(), order.size());
  std::vector<Index> support;
  std::vector<double> values;
  support.reserve(keep_count);
  values.reserve(keep_count);
  for (std::size_t i = 0; i < keep_count; ++i) {
    support.push_back(candidate_support[order[i]]);
    values.push_back(candidate_values[order[i]]);
  }

  RecoveryDiagnostics diagnostics;
  diagnostics.tail_estimate_per_k = tail_per_k;
  diagnostics.tail_estimate_total = tail_total;
  diagnostics.acceptance_threshold = threshold;
  diagnostics.tail_estimation_model = params.tail_estimation_model;
  diagnostics.bucket_pops = bucket_pops;
  diagnostics.accepted_candidates = accepted_candidates;
  diagnostics.invalid_decodes = invalid_decodes;
  diagnostics.duplicate_candidates = duplicate_candidates;
  diagnostics.below_threshold = below_threshold;
  diagnostics.count_sketch_queries = count_sketch_queries;
  diagnostics.max_queue_size = max_queue_size;
  diagnostics.coding_scheme = params.coding_scheme;
  diagnostics.codebook_min_distance = -1;
  diagnostics.tail_block_hit_probability = tail_estimator.block_hit_probability();

  return RecoveryResult{params.n, std::move(support), std::move(values), std::move(candidate_support), std::move(candidate_values), std::move(diagnostics)};
}

RecoveryResult Fischer2025Plan::measure_and_recover(const Signal& signal) const {
  return recover(measure_signal(signal));
}

}  // namespace fastcs_cpp
