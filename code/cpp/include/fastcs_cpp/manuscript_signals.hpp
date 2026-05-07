#pragma once

#include "fastcs_cpp/sparse_signal.hpp"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace fastcs_cpp {

constexpr int CALIBRATION_SAMPLE_COUNT = 100;
constexpr int DEFAULT_ACTIVE_SET_MULTIPLIER = 50;

extern const char* const DENSE_GAUSSIAN_NOISE;
extern const char* const DENSE_STUDENT_T_NOISE;
extern const char* const SPARSE_PARETO_IMPULSES_NOISE;
extern const char* const POWER_LAW_TAIL_FAMILY;
extern const char* const NEAR_THRESHOLD_DECOY_FAMILY;
extern const char* const MULTISCALE_DYADIC_TAIL_FAMILY;
extern const char* const HEAVY_TAIL_SHOULDER_FAMILY;
extern const char* const EXPONENTIAL_PROFILE_FAMILY;
extern const char* const POWER_LAW_PROFILE_FAMILY;
extern const char* const CROWDED_SHOULDER_PROFILE_FAMILY;

using Signal = std::variant<std::vector<double>, SparseSignal>;

double signal_l2_norm(const Signal& signal);
Signal scale_signal(const Signal& signal, double scale);
double analytical_rms_calibration_scale(double perturbation_strength);

std::vector<double> generate_clean_signal(const std::string& family_name, Index n, std::size_t k, std::mt19937_64& rng, double family_parameter);
std::vector<double> generate_noise_signal(const std::string& noise_model, Index n, std::size_t k, std::mt19937_64& rng);
std::vector<double> generate_full_support_signal(const std::string& family_name, Index n, std::size_t k, std::mt19937_64& rng, double family_parameter, const std::string& noise_model, double perturbation_strength);
SparseSignal generate_dimensionally_hidden_signal(const std::string& family_name, Index n, std::size_t k, std::mt19937_64& rng, double family_parameter, const std::string& noise_model, double perturbation_strength, int active_multiplier = DEFAULT_ACTIVE_SET_MULTIPLIER);

template <typename Sampler>
double estimate_expected_norm_scaling(Sampler raw_sampler, int calibration_samples, std::uint64_t calibration_seed) {
  if (calibration_samples < 1) {
    throw std::invalid_argument("calibration_samples must be positive");
  }
  std::mt19937_64 rng(calibration_seed);
  double total = 0.0;
  for (int i = 0; i < calibration_samples; ++i) {
    total += signal_l2_norm(raw_sampler(rng));
  }
  const double mean_norm = total / static_cast<double>(calibration_samples);
  if (mean_norm == 0.0) {
    throw std::invalid_argument("calibration sampler produced zero-norm signals");
  }
  return 1.0 / mean_norm;
}

}  // namespace fastcs_cpp
