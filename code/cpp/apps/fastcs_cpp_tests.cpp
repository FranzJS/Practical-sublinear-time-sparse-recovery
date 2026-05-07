#include "fastcs_cpp/fischer2025.hpp"
#include "fastcs_cpp/gaussian_cosamp.hpp"
#include "fastcs_cpp/hash_utils.hpp"
#include "fastcs_cpp/manuscript_signals.hpp"
#include "fastcs_cpp/study.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace fastcs_cpp;

namespace {
void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

Fischer2025Parameters small_params(Index n, std::size_t k) {
  Fischer2025Parameters params;
  params.n = n;
  params.k = k;
  params.epsilon = 1.0;
  params.d_hash = 3;
  params.coding_scheme = "structured-balanced";
  params.alpha_bucket = 3.0;
  params.structured_redundancy_factor = 1.1;
  params.structured_min_symbol_errors = 1;
  params.structured_min_inner_distance = 2;
  params.alpha_count_sketch = 3.0;
  params.count_sketch_depth = scheduled_count_sketch_depth(1.0, n);
  params.theta_accept = 1.5;
  params.beta_output = 3.0;
  params.alpha_sample = 8.0;
  params.c0 = 128;
  params.tail_estimation_model = "default";
  params.tail_repetitions = 16;
  params.decode_max_distance_fraction = 0.15;
  params.compute_code_distance_diagnostics = false;
  return params;
}
}  // namespace

int main() {
  require(splitmix64(0ULL) == 0xE220A8397B1DCDAFULL, "splitmix64 fixture mismatch");
  require(hash_to_sign(123ULL, 456ULL) == -1 || hash_to_sign(123ULL, 456ULL) == 1, "sign hash invalid");

  std::vector<std::pair<std::string, double>> families = {
      {POWER_LAW_TAIL_FAMILY, 0.2},
      {NEAR_THRESHOLD_DECOY_FAMILY, 0.4},
      {MULTISCALE_DYADIC_TAIL_FAMILY, 0.4},
      {HEAVY_TAIL_SHOULDER_FAMILY, 0.4},
      {EXPONENTIAL_PROFILE_FAMILY, 1.0},
      {POWER_LAW_PROFILE_FAMILY, 1.5},
      {CROWDED_SHOULDER_PROFILE_FAMILY, 3.0},
  };
  for (const auto& [family, parameter] : families) {
    std::mt19937_64 rng(7);
    auto signal = generate_clean_signal(family, 512, 16, rng, parameter);
    require(signal.size() == 512, "clean signal length mismatch");
    require(std::abs(l2_norm(signal) - 1.0) < 1e-10, "clean signal is not unit norm");
  }

  {
    require(std::abs(analytical_rms_calibration_scale(0.0) - 1.0) < 1e-15, "zero-rho calibration mismatch");
    require(std::abs(analytical_rms_calibration_scale(0.3) - 1.0 / std::sqrt(1.0 + 0.3 * 0.3)) < 1e-15, "analytical calibration mismatch");
    std::mt19937_64 rng(123);
    Signal raw = generate_full_support_signal(POWER_LAW_TAIL_FAMILY, 512, 16, rng, 0.2, DENSE_GAUSSIAN_NOISE, 0.1);
    const double raw_norm = signal_l2_norm(raw);
    const double scale = analytical_rms_calibration_scale(0.1);
    Signal calibrated = scale_signal(raw, scale);
    require(std::abs(signal_l2_norm(calibrated) - raw_norm * scale) < 1e-12, "analytical scale application mismatch");
  }

  {
    std::mt19937_64 rng(11);
    auto hidden = generate_dimensionally_hidden_signal(POWER_LAW_TAIL_FAMILY, Index{1} << 40U, 8, rng, 0.2, DENSE_GAUSSIAN_NOISE, 0.1);
    require(hidden.n == (Index{1} << 40U), "hidden n mismatch");
    require(hidden.nnz() <= DEFAULT_ACTIVE_SET_MULTIPLIER * 8U, "hidden support too large");
  }

  {
    auto design = structured_code_design(1ULL << 24U, 1.1, 1, 2);
    auto codebook = StructuredBalancedCodebook::build(1ULL << 24U, 0.15, 1.1, 1, 2);
    auto word = codebook.codeword(1234567);
    auto decoded = codebook.decode(word);
    require(decoded.index.has_value() && *decoded.index == 1234567ULL, "structured code decode failed");
    require(static_cast<int>(word.size()) == design.length(), "structured code length mismatch");
  }

  {
    std::mt19937_64 rng(31);
    auto signal = generate_clean_signal(HEAVY_TAIL_SHOULDER_FAMILY, 256, 8, rng, 0.4);
    GaussianMatrixOperator matrix(96, 256, 12345);
    auto measurements = matrix.multiply_dense(signal);
    GaussianCosampOptions options;
    options.max_iters = 2;
    auto result = gaussian_cosamp_recover(matrix, measurements, 24, options);
    require(result.support.size() <= 24, "CoSaMP output cap violated");
    require(std::isfinite(result.final_residual_norm), "CoSaMP residual must be finite");
  }

  {
    Fischer2025Parameters params = small_params(1ULL << 12U, 16);
    std::mt19937_64 rng(123);
    auto raw = generate_full_support_signal(POWER_LAW_TAIL_FAMILY, params.n, params.k, rng, 0.2, DENSE_GAUSSIAN_NOISE, 0.1);
    Signal signal = raw;
    auto plan = Fischer2025Plan::random(params, 9000);
    auto start = std::chrono::steady_clock::now();
    auto result = plan.measure_and_recover(signal);
    auto metrics = evaluate_recovery(signal, result, params.k);
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(std::isfinite(metrics.error_norm), "error norm must be finite");
    require(result.support.size() <= params.output_cap(), "output cap violated");
    require(elapsed >= 0.0, "elapsed time invalid");
  }

  std::cout << "fastcs_cpp_tests: ok\n";
  return 0;
}
