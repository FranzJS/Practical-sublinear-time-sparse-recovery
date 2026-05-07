#include "fastcs_cpp/manuscript_signals.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace fastcs_cpp {

extern const char* const DENSE_GAUSSIAN_NOISE = "dense-gaussian";
extern const char* const DENSE_STUDENT_T_NOISE = "dense-student-t";
extern const char* const SPARSE_PARETO_IMPULSES_NOISE = "sparse-pareto-impulses";
extern const char* const POWER_LAW_TAIL_FAMILY = "c1-power-law-tail";
extern const char* const NEAR_THRESHOLD_DECOY_FAMILY = "c2-near-threshold-decoy";
extern const char* const MULTISCALE_DYADIC_TAIL_FAMILY = "c3-multiscale-dyadic-tail";
extern const char* const HEAVY_TAIL_SHOULDER_FAMILY = "h1-heavy-tail-shoulder-guard-dust";
extern const char* const EXPONENTIAL_PROFILE_FAMILY = "g1-exponential-profile";
extern const char* const POWER_LAW_PROFILE_FAMILY = "g2-power-law-profile";
extern const char* const CROWDED_SHOULDER_PROFILE_FAMILY = "g3-crowded-shoulder-profile";

namespace {
void validate_n_k(Index n, std::size_t k) {
  if (n < 1 || k > n) {
    throw std::invalid_argument("invalid n or k");
  }
}

void validate_family_inputs(Index n, std::size_t k) {
  validate_n_k(n, k);
  if (k < 1) {
    throw std::invalid_argument("family generators require k >= 1");
  }
  if (k >= n) {
    throw std::invalid_argument("family generators require k < n");
  }
}

std::vector<Index> tail_support_from_head(Index n, const std::vector<Index>& head_support, std::mt19937_64& rng) {
  if (n > 20'000'000ULL) {
    std::unordered_set<Index> head(head_support.begin(), head_support.end());
    std::vector<Index> support;
    support.reserve(static_cast<std::size_t>(n) - head_support.size());
    for (Index i = 0; i < n; ++i) {
      if (!head.contains(i)) {
        support.push_back(i);
      }
    }
    std::shuffle(support.begin(), support.end(), rng);
    return support;
  }
  std::vector<char> mask(static_cast<std::size_t>(n), 1);
  for (Index index : head_support) {
    mask[static_cast<std::size_t>(index)] = 0;
  }
  std::vector<Index> support;
  support.reserve(static_cast<std::size_t>(n) - head_support.size());
  for (Index i = 0; i < n; ++i) {
    if (mask[static_cast<std::size_t>(i)] != 0) {
      support.push_back(i);
    }
  }
  std::shuffle(support.begin(), support.end(), rng);
  return support;
}

void normalize_in_place(std::vector<double>& vector) {
  const double norm = l2_norm(vector);
  if (norm == 0.0) {
    throw std::invalid_argument("cannot normalize zero vector");
  }
  for (double& value : vector) {
    value /= norm;
  }
}

std::vector<double> generate_dense_gaussian_perturbation(Index n, std::mt19937_64& rng) {
  std::normal_distribution<double> normal(0.0, 1.0 / std::sqrt(static_cast<double>(n)));
  std::vector<double> vector(static_cast<std::size_t>(n));
  for (double& value : vector) {
    value = normal(rng);
  }
  return vector;
}

std::vector<double> generate_dense_student_t_perturbation(Index n, std::mt19937_64& rng, double degrees_of_freedom = 3.0) {
  if (degrees_of_freedom <= 2.0) {
    throw std::invalid_argument("degrees_of_freedom must exceed 2");
  }
  std::student_t_distribution<double> student(degrees_of_freedom);
  const double variance = degrees_of_freedom / (degrees_of_freedom - 2.0);
  const double scale = 1.0 / std::sqrt(variance * static_cast<double>(n));
  std::vector<double> vector(static_cast<std::size_t>(n));
  for (double& value : vector) {
    value = student(rng) * scale;
  }
  return vector;
}

std::vector<double> generate_sparse_pareto_impulse_perturbation(Index n, std::size_t k, std::mt19937_64& rng, std::size_t impulse_count = 0, double pareto_alpha = 3.0, double x_min = 1.0) {
  validate_n_k(n, k);
  if (pareto_alpha <= 2.0 || x_min <= 0.0) {
    throw std::invalid_argument("invalid Pareto parameters");
  }
  const std::size_t count = std::min<std::size_t>(static_cast<std::size_t>(n), impulse_count == 0 ? k : impulse_count);
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  if (count == 0) {
    return vector;
  }
  auto support = sample_support(n, count, rng);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double second_moment = pareto_alpha * x_min * x_min / (pareto_alpha - 2.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(count) * second_moment);
  for (Index index : support) {
    const double u = std::max(uniform(rng), std::numeric_limits<double>::min());
    const double magnitude = x_min / std::pow(u, 1.0 / pareto_alpha);
    vector[static_cast<std::size_t>(index)] = static_cast<double>(random_sign(rng)) * magnitude * scale;
  }
  return vector;
}

std::vector<double> generate_power_law_tail_signal(Index n, std::size_t k, std::mt19937_64& rng, double tau, double alpha_power = 1.0, double lambda_power = 4.0) {
  validate_family_inputs(n, k);
  if (!(tau > 0.0 && tau < 1.0) || alpha_power <= 0.0 || lambda_power <= 0.0) {
    throw std::invalid_argument("invalid power-law tail parameters");
  }
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  auto head_support = sample_support(n, k, rng);
  auto tail_support = tail_support_from_head(n, head_support, rng);
  const double head_amplitude = std::sqrt((1.0 - tau * tau) / static_cast<double>(k));
  for (Index index : head_support) {
    vector[static_cast<std::size_t>(index)] = static_cast<double>(random_sign(rng)) * head_amplitude;
  }
  std::vector<double> raw_weights(tail_support.size());
  double sumsq = 0.0;
  for (std::size_t j = 0; j < tail_support.size(); ++j) {
    raw_weights[j] = std::pow(lambda_power + static_cast<double>(j + 1) / static_cast<double>(k), -alpha_power);
    sumsq += raw_weights[j] * raw_weights[j];
  }
  const double norm = std::sqrt(sumsq);
  for (std::size_t j = 0; j < tail_support.size(); ++j) {
    vector[static_cast<std::size_t>(tail_support[j])] = static_cast<double>(random_sign(rng)) * tau * raw_weights[j] / norm;
  }
  return vector;
}

std::vector<double> generate_near_threshold_decoy_signal(Index n, std::size_t k, std::mt19937_64& rng, double tau, double beta_decoy = 0.9) {
  validate_family_inputs(n, k);
  if (!(tau > 0.0 && tau < 1.0) || !(beta_decoy > 0.0 && beta_decoy < 1.0)) {
    throw std::invalid_argument("invalid decoy parameters");
  }
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  auto head_support = sample_support(n, k, rng);
  auto tail_support = tail_support_from_head(n, head_support, rng);
  std::shuffle(tail_support.begin(), tail_support.end(), rng);
  const double head_amplitude = std::sqrt((1.0 - tau * tau) / static_cast<double>(k));
  const double decoy_amplitude = beta_decoy * head_amplitude;
  const std::size_t decoy_count = static_cast<std::size_t>(std::floor((tau * tau) / (decoy_amplitude * decoy_amplitude)));
  if (decoy_count + 1 > tail_support.size()) {
    throw std::invalid_argument("decoy family infeasible for this (n, k, tau)");
  }
  for (Index index : head_support) {
    vector[static_cast<std::size_t>(index)] = static_cast<double>(random_sign(rng)) * head_amplitude;
  }
  for (std::size_t j = 0; j < decoy_count; ++j) {
    vector[static_cast<std::size_t>(tail_support[j])] = static_cast<double>(random_sign(rng)) * decoy_amplitude;
  }
  const double leftover_energy = std::max(0.0, tau * tau - static_cast<double>(decoy_count) * decoy_amplitude * decoy_amplitude);
  if (leftover_energy > 0.0) {
    vector[static_cast<std::size_t>(tail_support[decoy_count])] = static_cast<double>(random_sign(rng)) * std::sqrt(leftover_energy);
  }
  return vector;
}

std::vector<double> generate_multiscale_dyadic_tail_signal(Index n, std::size_t k, std::mt19937_64& rng, double tau) {
  validate_family_inputs(n, k);
  if (!(tau > 0.0 && tau < 1.0)) {
    throw std::invalid_argument("tau must lie in (0, 1)");
  }
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  auto head_support = sample_support(n, k, rng);
  auto tail_support = tail_support_from_head(n, head_support, rng);
  const double head_amplitude = std::sqrt((1.0 - tau * tau) / static_cast<double>(k));
  for (Index index : head_support) {
    vector[static_cast<std::size_t>(index)] = static_cast<double>(random_sign(rng)) * head_amplitude;
  }

  std::vector<std::size_t> block_sizes;
  std::size_t position = 0;
  std::size_t block_level = 1;
  while (position < tail_support.size()) {
    const std::size_t block_size = std::min((std::size_t{1} << block_level) * k, tail_support.size() - position);
    block_sizes.push_back(block_size);
    position += block_size;
    ++block_level;
  }
  std::vector<double> weights(block_sizes.size());
  double sumsq = 0.0;
  for (std::size_t i = 0; i < block_sizes.size(); ++i) {
    weights[i] = std::pow(2.0, -static_cast<double>(i + 1));
    sumsq += weights[i] * weights[i];
  }
  const double weight_norm = std::sqrt(sumsq);
  for (double& weight : weights) {
    weight /= weight_norm;
  }

  position = 0;
  for (std::size_t block_index = 0; block_index < block_sizes.size(); ++block_index) {
    const std::size_t block_size = block_sizes[block_index];
    const double amplitude = tau * weights[block_index] / std::sqrt(static_cast<double>(block_size));
    for (std::size_t j = 0; j < block_size; ++j) {
      vector[static_cast<std::size_t>(tail_support[position + j])] = static_cast<double>(random_sign(rng)) * amplitude;
    }
    position += block_size;
  }
  return vector;
}

std::vector<double> generate_heavy_tail_shoulder_guard_dust_signal(Index n, std::size_t k, std::mt19937_64& rng, double tau, double mu_shoulder = 5.0, double phi_shoulder = 0.85, double alpha_shoulder = 3.0, double beta_cap = 0.9) {
  validate_family_inputs(n, k);
  if (!(tau > 0.0 && tau < 1.0) || mu_shoulder <= 0.0 || !(phi_shoulder > 0.0 && phi_shoulder < 1.0) || alpha_shoulder <= 0.0 || !(beta_cap > 0.0 && beta_cap < 1.0)) {
    throw std::invalid_argument("invalid heavy-tail shoulder parameters");
  }
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  auto head_support = sample_support(n, k, rng);
  auto tail_support = tail_support_from_head(n, head_support, rng);
  const std::size_t shoulder_count = static_cast<std::size_t>(std::ceil(mu_shoulder * static_cast<double>(k)));
  if (shoulder_count >= tail_support.size()) {
    throw std::invalid_argument("h1 family requires at least one guard-dust coordinate");
  }

  const double head_amplitude = std::sqrt((1.0 - tau * tau) / static_cast<double>(k));
  for (Index index : head_support) {
    vector[static_cast<std::size_t>(index)] = static_cast<double>(random_sign(rng)) * head_amplitude;
  }

  const double cap = beta_cap * head_amplitude;
  const double target_shoulder_energy = phi_shoulder * tau * tau;
  const double max_capped_energy = static_cast<double>(shoulder_count) * cap * cap;
  if (max_capped_energy + 1e-15 < target_shoulder_energy) {
    throw std::invalid_argument("h1 cap makes requested shoulder energy infeasible");
  }

  std::vector<double> raw_weights(shoulder_count);
  double raw_sumsq = 0.0;
  for (std::size_t j = 0; j < shoulder_count; ++j) {
    raw_weights[j] = std::pow(1.0 + static_cast<double>(j) / static_cast<double>(k), -alpha_shoulder);
    raw_sumsq += raw_weights[j] * raw_weights[j];
  }

  auto capped_energy = [&](double scale) {
    double sumsq = 0.0;
    for (double weight : raw_weights) {
      const double magnitude = std::min(scale * weight, cap);
      sumsq += magnitude * magnitude;
    }
    return sumsq;
  };

  double low = 0.0;
  double high = std::sqrt(target_shoulder_energy / std::max(raw_sumsq, std::numeric_limits<double>::min()));
  if (!(high > 0.0) || !std::isfinite(high)) {
    high = cap;
  }
  const double last_weight = std::max(raw_weights.back(), std::numeric_limits<double>::min());
  const double max_reasonable_high = 2.0 * cap / last_weight;
  while (capped_energy(high) < target_shoulder_energy && high < max_reasonable_high) {
    high *= 2.0;
  }
  for (int iteration = 0; iteration < 80; ++iteration) {
    const double mid = 0.5 * (low + high);
    if (capped_energy(mid) < target_shoulder_energy) {
      low = mid;
    } else {
      high = mid;
    }
  }

  for (std::size_t j = 0; j < shoulder_count; ++j) {
    const double magnitude = std::min(high * raw_weights[j], cap);
    vector[static_cast<std::size_t>(tail_support[j])] = static_cast<double>(random_sign(rng)) * magnitude;
  }

  const double dust_energy = (1.0 - phi_shoulder) * tau * tau;
  const std::size_t dust_count = tail_support.size() - shoulder_count;
  const double dust_amplitude = std::sqrt(dust_energy / static_cast<double>(dust_count));
  for (std::size_t j = shoulder_count; j < tail_support.size(); ++j) {
    vector[static_cast<std::size_t>(tail_support[j])] = static_cast<double>(random_sign(rng)) * dust_amplitude;
  }
  return vector;
}

std::vector<double> generate_exponential_profile_signal(Index n, std::size_t k, std::mt19937_64& rng, double lambda_exp) {
  validate_family_inputs(n, k);
  if (lambda_exp <= 0.0) {
    throw std::invalid_argument("lambda_exp must be positive");
  }
  std::vector<double> raw(static_cast<std::size_t>(n));
  for (std::size_t j = 0; j < raw.size(); ++j) {
    raw[j] = std::exp(-lambda_exp * static_cast<double>(j) / static_cast<double>(k));
  }
  const double norm = l2_norm(raw);
  std::vector<Index> permutation(static_cast<std::size_t>(n));
  std::iota(permutation.begin(), permutation.end(), Index{0});
  std::shuffle(permutation.begin(), permutation.end(), rng);
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  for (std::size_t j = 0; j < raw.size(); ++j) {
    vector[static_cast<std::size_t>(permutation[j])] = static_cast<double>(random_sign(rng)) * raw[j] / norm;
  }
  return vector;
}

std::vector<double> generate_power_law_profile_signal(Index n, std::size_t k, std::mt19937_64& rng, double alpha_pl) {
  validate_family_inputs(n, k);
  if (alpha_pl <= 0.5) {
    throw std::invalid_argument("alpha_pl must exceed 1/2");
  }
  std::vector<double> raw(static_cast<std::size_t>(n));
  for (std::size_t j = 0; j < raw.size(); ++j) {
    raw[j] = std::pow(1.0 + static_cast<double>(j) / static_cast<double>(k), -alpha_pl);
  }
  const double norm = l2_norm(raw);
  std::vector<Index> permutation(static_cast<std::size_t>(n));
  std::iota(permutation.begin(), permutation.end(), Index{0});
  std::shuffle(permutation.begin(), permutation.end(), rng);
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  for (std::size_t j = 0; j < raw.size(); ++j) {
    vector[static_cast<std::size_t>(permutation[j])] = static_cast<double>(random_sign(rng)) * raw[j] / norm;
  }
  return vector;
}

std::vector<double> generate_crowded_shoulder_profile_signal(Index n, std::size_t k, std::mt19937_64& rng, double gamma_shoulder, double lambda_roll = 2.0) {
  validate_family_inputs(n, k);
  if (gamma_shoulder < 1.0 || lambda_roll <= 0.0) {
    throw std::invalid_argument("invalid shoulder parameters");
  }
  std::vector<double> raw(static_cast<std::size_t>(n));
  for (std::size_t j = 0; j < raw.size(); ++j) {
    raw[j] = std::exp(-lambda_roll * std::max(0.0, static_cast<double>(j) / static_cast<double>(k) - gamma_shoulder));
  }
  const double norm = l2_norm(raw);
  std::vector<Index> permutation(static_cast<std::size_t>(n));
  std::iota(permutation.begin(), permutation.end(), Index{0});
  std::shuffle(permutation.begin(), permutation.end(), rng);
  std::vector<double> vector(static_cast<std::size_t>(n), 0.0);
  for (std::size_t j = 0; j < raw.size(); ++j) {
    vector[static_cast<std::size_t>(permutation[j])] = static_cast<double>(random_sign(rng)) * raw[j] / norm;
  }
  return vector;
}
}  // namespace

double signal_l2_norm(const Signal& signal) {
  if (std::holds_alternative<std::vector<double>>(signal)) {
    return l2_norm(std::get<std::vector<double>>(signal));
  }
  return std::get<SparseSignal>(signal).l2_norm();
}

Signal scale_signal(const Signal& signal, double scale) {
  if (!std::isfinite(scale) || scale <= 0.0) {
    throw std::invalid_argument("scale must be positive and finite");
  }
  if (std::holds_alternative<std::vector<double>>(signal)) {
    auto values = std::get<std::vector<double>>(signal);
    for (double& value : values) {
      value *= scale;
    }
    return values;
  }
  return std::get<SparseSignal>(signal).scaled(scale);
}

double analytical_rms_calibration_scale(double perturbation_strength) {
  if (!std::isfinite(perturbation_strength) || perturbation_strength < 0.0) {
    throw std::invalid_argument("perturbation_strength must be non-negative and finite");
  }
  return 1.0 / std::sqrt(1.0 + perturbation_strength * perturbation_strength);
}

std::vector<double> generate_clean_signal(const std::string& family_name, Index n, std::size_t k, std::mt19937_64& rng, double family_parameter) {
  if (family_name == POWER_LAW_TAIL_FAMILY) {
    return generate_power_law_tail_signal(n, k, rng, family_parameter);
  }
  if (family_name == NEAR_THRESHOLD_DECOY_FAMILY) {
    return generate_near_threshold_decoy_signal(n, k, rng, family_parameter);
  }
  if (family_name == MULTISCALE_DYADIC_TAIL_FAMILY) {
    return generate_multiscale_dyadic_tail_signal(n, k, rng, family_parameter);
  }
  if (family_name == HEAVY_TAIL_SHOULDER_FAMILY) {
    return generate_heavy_tail_shoulder_guard_dust_signal(n, k, rng, family_parameter);
  }
  if (family_name == EXPONENTIAL_PROFILE_FAMILY) {
    return generate_exponential_profile_signal(n, k, rng, family_parameter);
  }
  if (family_name == POWER_LAW_PROFILE_FAMILY) {
    return generate_power_law_profile_signal(n, k, rng, family_parameter);
  }
  if (family_name == CROWDED_SHOULDER_PROFILE_FAMILY) {
    return generate_crowded_shoulder_profile_signal(n, k, rng, family_parameter);
  }
  throw std::invalid_argument("unsupported family_name");
}

std::vector<double> generate_noise_signal(const std::string& noise_model, Index n, std::size_t k, std::mt19937_64& rng) {
  if (noise_model == DENSE_GAUSSIAN_NOISE) {
    return generate_dense_gaussian_perturbation(n, rng);
  }
  if (noise_model == DENSE_STUDENT_T_NOISE) {
    return generate_dense_student_t_perturbation(n, rng);
  }
  if (noise_model == SPARSE_PARETO_IMPULSES_NOISE) {
    return generate_sparse_pareto_impulse_perturbation(n, k, rng);
  }
  throw std::invalid_argument("unsupported noise_model");
}

std::vector<double> generate_full_support_signal(const std::string& family_name, Index n, std::size_t k, std::mt19937_64& rng, double family_parameter, const std::string& noise_model, double perturbation_strength) {
  if (perturbation_strength < 0.0) {
    throw std::invalid_argument("perturbation_strength must be non-negative");
  }
  auto clean = generate_clean_signal(family_name, n, k, rng, family_parameter);
  auto noise = generate_noise_signal(noise_model, n, k, rng);
  for (std::size_t i = 0; i < clean.size(); ++i) {
    clean[i] += perturbation_strength * noise[i];
  }
  return clean;
}

SparseSignal generate_dimensionally_hidden_signal(const std::string& family_name, Index n, std::size_t k, std::mt19937_64& rng, double family_parameter, const std::string& noise_model, double perturbation_strength, int active_multiplier) {
  validate_n_k(n, k);
  if (active_multiplier < 1) {
    throw std::invalid_argument("active_multiplier must be positive");
  }
  const std::size_t active_dimension = static_cast<std::size_t>(active_multiplier) * k;
  if (active_dimension > n) {
    throw std::invalid_argument("active_dimension must not exceed n");
  }
  auto local_vector = generate_full_support_signal(family_name, active_dimension, k, rng, family_parameter, noise_model, perturbation_strength);
  auto active_universe = sample_support(n, active_dimension, rng);
  std::vector<Index> support;
  std::vector<double> values;
  support.reserve(active_dimension);
  values.reserve(active_dimension);
  for (std::size_t i = 0; i < local_vector.size(); ++i) {
    if (local_vector[i] != 0.0) {
      support.push_back(active_universe[i]);
      values.push_back(local_vector[i]);
    }
  }
  return SparseSignal(n, std::move(support), std::move(values));
}

}  // namespace fastcs_cpp
