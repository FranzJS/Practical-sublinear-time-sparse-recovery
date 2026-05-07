#include "fastcs_cpp/fischer2025.hpp"
#include "fastcs_cpp/gaussian_cosamp.hpp"
#include "fastcs_cpp/manuscript_signals.hpp"
#include "fastcs_cpp/study.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace fastcs_cpp;

namespace {
struct Condition {
  std::string condition_id;
  std::string family;
  double family_parameter = 0.0;
  std::string noise_model;
  double perturbation_strength = 0.0;
  Index n = 0;
  std::size_t k = 0;
};

struct TrialRow {
  std::string condition_id;
  std::string method;
  std::string tier = "full-support";
  std::string family;
  double family_parameter = 0.0;
  std::string noise_model;
  double perturbation_strength = 0.0;
  Index n = 0;
  std::size_t k = 0;
  std::size_t measurement_count = 0;
  double c_constant_value = 0.0;
  int trial = 0;
  std::uint64_t signal_seed = 0;
  std::uint64_t matrix_seed = 0;
  std::uint64_t plan_seed = 0;
  std::size_t output_sparsity = 0;
  int iterations = 0;
  bool converged = false;
  double r_k = 0.0;
  double r_3k = 0.0;
  bool success_r_k_le_2 = false;
  bool success_r_3k_le_2 = false;
  double error_norm = 0.0;
  double tail_norm_k = 0.0;
  double tail_norm_3k = 0.0;
  double zero_r_k = 0.0;
  double zero_r_3k = 0.0;
  double signal_l2_norm_value = 0.0;
  double measure_time_seconds = 0.0;
  double recover_time_seconds = 0.0;
  double total_time_seconds = 0.0;
  std::size_t estimate_size = 0;
  std::size_t candidate_count = 0;
  double support_recall_k = 0.0;
  double support_precision_k = 0.0;
  double support_f1_k = 0.0;
  double support_recall_3k = 0.0;
  double support_precision_3k = 0.0;
  double support_f1_3k = 0.0;
  double final_residual_norm = 0.0;
};

struct SummaryRow {
  Condition condition;
  std::string method;
  int trials = 0;
  std::size_t measurement_count = 0;
  double c_constant_value = 0.0;
  double mean_r_k = 0.0;
  double median_r_k = 0.0;
  double max_r_k = 0.0;
  double mean_r_3k = 0.0;
  double median_r_3k = 0.0;
  double max_r_3k = 0.0;
  double success_rate_r_k_le_2 = 0.0;
  double success_rate_r_3k_le_2 = 0.0;
  double mean_measure_time = 0.0;
  double mean_recover_time = 0.0;
  double mean_total_time = 0.0;
  double mean_estimate_size = 0.0;
  double mean_iterations = 0.0;
  double convergence_rate = 0.0;
};

Index parse_u64_arg(int argc, char** argv, const std::string& name, Index fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return static_cast<Index>(std::stoull(argv[i + 1]));
    }
  }
  return fallback;
}

int parse_int_arg(int argc, char** argv, const std::string& name, int fallback) {
  return static_cast<int>(parse_u64_arg(argc, argv, name, static_cast<Index>(fallback)));
}

double parse_double_arg(int argc, char** argv, const std::string& name, double fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return std::stod(argv[i + 1]);
    }
  }
  return fallback;
}

std::string parse_string_arg(int argc, char** argv, const std::string& name, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return argv[i + 1];
    }
  }
  return fallback;
}

bool has_flag(int argc, char** argv, const std::string& name) {
  for (int i = 1; i < argc; ++i) {
    if (argv[i] == name) {
      return true;
    }
  }
  return false;
}

std::vector<Index> parse_u64_list_arg(int argc, char** argv, const std::string& name, std::vector<Index> fallback) {
  const std::string value = parse_string_arg(argc, argv, name, "");
  if (value.empty()) {
    return fallback;
  }
  std::vector<Index> output;
  std::stringstream stream(value);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      output.push_back(static_cast<Index>(std::stoull(item)));
    }
  }
  if (output.empty()) {
    throw std::invalid_argument("empty list for " + name);
  }
  return output;
}

std::string sanitize_double(double value) {
  std::ostringstream out;
  out << std::setprecision(12) << value;
  std::string text = out.str();
  for (char& ch : text) {
    if (ch == '.') {
      ch = 'p';
    } else if (ch == '-') {
      ch = 'm';
    }
  }
  return text;
}

std::string family_short_name(const std::string& family) {
  if (family == POWER_LAW_TAIL_FAMILY) return "c1";
  if (family == NEAR_THRESHOLD_DECOY_FAMILY) return "c2";
  if (family == MULTISCALE_DYADIC_TAIL_FAMILY) return "c3";
  if (family == HEAVY_TAIL_SHOULDER_FAMILY) return "h1";
  if (family == EXPONENTIAL_PROFILE_FAMILY) return "g1";
  if (family == POWER_LAW_PROFILE_FAMILY) return "g2";
  if (family == CROWDED_SHOULDER_PROFILE_FAMILY) return "g3";
  return family;
}

std::string noise_short_name(const std::string& noise) {
  if (noise == DENSE_GAUSSIAN_NOISE) return "gaussian";
  if (noise == DENSE_STUDENT_T_NOISE) return "student";
  if (noise == SPARSE_PARETO_IMPULSES_NOISE) return "pareto";
  return noise;
}

Fischer2025Parameters build_params(Index n, std::size_t k, int tail_repetitions, double count_sketch_depth_multiplier) {
  Fischer2025Parameters params;
  params.n = n;
  params.k = k;
  params.epsilon = 1.0;
  params.d_hash = 3;
  params.coding_scheme = "structured-balanced";
  params.alpha_bucket = 3.0;
  params.alpha_signature = 1.0;
  params.structured_redundancy_factor = 1.1;
  params.structured_min_symbol_errors = 1;
  params.structured_min_inner_distance = 2;
  params.alpha_count_sketch = 3.0;
  params.count_sketch_depth = scheduled_count_sketch_depth(count_sketch_depth_multiplier, n);
  params.theta_accept = 1.5;
  params.beta_output = 3.0;
  params.alpha_sample = 8.0;
  params.c0 = 128;
  params.tail_estimation_model = "default";
  params.tail_repetitions = tail_repetitions;
  params.decode_max_distance_fraction = 0.15;
  params.compute_code_distance_diagnostics = false;
  return params;
}

double normalized_ratio(double numerator, double denominator) {
  if (denominator == 0.0) {
    return numerator == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
  }
  return numerator / denominator;
}

std::vector<std::pair<std::string, double>> main_family_grid() {
  std::vector<std::pair<std::string, double>> families;
  for (double value : {0.1, 0.2, 0.3, 0.4}) families.push_back({MULTISCALE_DYADIC_TAIL_FAMILY, value});
  for (double value : {0.30, 0.35, 0.40, 0.45}) families.push_back({HEAVY_TAIL_SHOULDER_FAMILY, value});
  for (double value : {0.75, 1.0, 1.5, 2.0}) families.push_back({EXPONENTIAL_PROFILE_FAMILY, value});
  for (double value : {1.75, 2.0, 2.5, 3.0}) families.push_back({POWER_LAW_PROFILE_FAMILY, value});
  return families;
}

std::size_t full_support_main_k(Index n) {
  if (n == (1ULL << 14U)) {
    return 1ULL << 5U;
  }
  return static_cast<std::size_t>(std::max<Index>(1, n / 1024ULL));
}

std::vector<Condition> build_conditions(
    const std::string& mode,
    const std::vector<Index>& n_values,
    std::size_t fixed_k,
    const std::string& family,
    double family_parameter,
    const std::string& noise,
    double rho) {
  std::vector<Condition> conditions;
  if (mode == "single" || mode == "runtime-scaling") {
    for (Index n : n_values) {
      std::ostringstream id;
      id << "full-n" << n << "-k" << fixed_k << '-' << family_short_name(family) << '-' << sanitize_double(family_parameter) << '-' << noise_short_name(noise) << "-rho" << sanitize_double(rho);
      conditions.push_back({id.str(), family, family_parameter, noise, rho, n, fixed_k});
    }
    return conditions;
  }
  if (mode == "main-full-support") {
    const std::vector<std::string> noises = {DENSE_GAUSSIAN_NOISE, DENSE_STUDENT_T_NOISE, SPARSE_PARETO_IMPULSES_NOISE};
    const std::vector<double> rho_grid = {0.0, 0.03, 0.1, 0.3};
    const auto families = main_family_grid();
    for (Index n : n_values) {
      const std::size_t k = fixed_k == 0 ? full_support_main_k(n) : fixed_k;
      for (const auto& [family_name, parameter] : families) {
        for (const auto& noise_model : noises) {
          for (double strength : rho_grid) {
            std::ostringstream id;
            id << "full-n" << n << "-k" << k << '-' << family_short_name(family_name) << '-' << sanitize_double(parameter) << '-' << noise_short_name(noise_model) << "-rho" << sanitize_double(strength);
            conditions.push_back({id.str(), family_name, parameter, noise_model, strength, n, k});
          }
        }
      }
    }
    return conditions;
  }
  throw std::invalid_argument("unsupported --mode; expected single, runtime-scaling, or main-full-support");
}

RecoveryResult recovery_result_from_cosamp(Index n, const GaussianCosampResult& result) {
  RecoveryResult recovery;
  recovery.signal_length = n;
  recovery.support = result.support;
  recovery.values = result.values;
  recovery.candidate_support = result.support;
  recovery.candidate_values = result.values;
  return recovery;
}

TrialRow metrics_row_from_recovery(
    const Condition& condition,
    const Fischer2025Parameters& params,
    const std::vector<double>& signal,
    const RecoveryResult& recovery,
    const std::string& method,
    int trial,
    std::uint64_t signal_seed,
    std::uint64_t matrix_seed,
    std::uint64_t plan_seed,
    std::size_t output_sparsity,
    int iterations,
    bool converged,
    double final_residual_norm,
    double measure_time,
    double recover_time) {
  Signal signal_variant = signal;
  const auto metrics_k = evaluate_recovery(signal_variant, recovery, params.k);
  const auto metrics_3k = evaluate_recovery(signal_variant, recovery, 3 * params.k);
  const double signal_norm = signal_l2_norm(signal_variant);

  TrialRow row;
  row.condition_id = condition.condition_id;
  row.method = method;
  row.family = condition.family;
  row.family_parameter = condition.family_parameter;
  row.noise_model = condition.noise_model;
  row.perturbation_strength = condition.perturbation_strength;
  row.n = condition.n;
  row.k = condition.k;
  row.measurement_count = measurement_count(params);
  row.c_constant_value = c_constant(params);
  row.trial = trial;
  row.signal_seed = signal_seed;
  row.matrix_seed = matrix_seed;
  row.plan_seed = plan_seed;
  row.output_sparsity = output_sparsity;
  row.iterations = iterations;
  row.converged = converged;
  row.r_k = metrics_k.normalized_l2_over_tail;
  row.r_3k = metrics_3k.normalized_l2_over_tail;
  row.success_r_k_le_2 = row.r_k <= 2.0;
  row.success_r_3k_le_2 = row.r_3k <= 2.0;
  row.error_norm = metrics_k.error_norm;
  row.tail_norm_k = metrics_k.tail_norm;
  row.tail_norm_3k = metrics_3k.tail_norm;
  row.zero_r_k = normalized_ratio(signal_norm, metrics_k.tail_norm);
  row.zero_r_3k = normalized_ratio(signal_norm, metrics_3k.tail_norm);
  row.signal_l2_norm_value = signal_norm;
  row.measure_time_seconds = measure_time;
  row.recover_time_seconds = recover_time;
  row.total_time_seconds = measure_time + recover_time;
  row.estimate_size = metrics_k.estimate_size;
  row.candidate_count = metrics_k.candidate_count;
  row.support_recall_k = metrics_k.support_recall;
  row.support_precision_k = metrics_k.support_precision;
  row.support_f1_k = metrics_k.support_f1;
  row.support_recall_3k = metrics_3k.support_recall;
  row.support_precision_3k = metrics_3k.support_precision;
  row.support_f1_3k = metrics_3k.support_f1;
  row.final_residual_norm = final_residual_norm;
  return row;
}

TrialRow run_gaussian_trial(
    const Condition& condition,
    const Fischer2025Parameters& params,
    const std::vector<double>& signal,
    int trial,
    std::uint64_t signal_seed,
    std::uint64_t matrix_seed,
    int max_iters,
    double tolerance) {
  const std::size_t m = measurement_count(params);
  GaussianMatrixOperator matrix(m, condition.n, matrix_seed);
  const auto measure_start = std::chrono::steady_clock::now();
  auto measurements = matrix.multiply_dense(signal);
  const double measure_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - measure_start).count();

  GaussianCosampOptions options;
  options.max_iters = max_iters;
  options.relative_tolerance = tolerance;
  const auto recover_start = std::chrono::steady_clock::now();
  auto result = gaussian_cosamp_recover(matrix, measurements, 3 * condition.k, options);
  const double recover_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - recover_start).count();
  auto recovery = recovery_result_from_cosamp(condition.n, result);
  return metrics_row_from_recovery(
      condition,
      params,
      signal,
      recovery,
      "gaussian-cosamp",
      trial,
      signal_seed,
      matrix_seed,
      0,
      3 * condition.k,
      result.iterations,
      result.converged,
      result.final_residual_norm,
      measure_seconds,
      recover_seconds);
}

TrialRow run_fastcs_trial(
    const Condition& condition,
    const Fischer2025Parameters& params,
    const std::vector<double>& signal,
    int trial,
    std::uint64_t signal_seed,
    std::uint64_t plan_seed) {
  Signal signal_variant = signal;
  auto plan = Fischer2025Plan::random(params, plan_seed);
  const auto measure_start = std::chrono::steady_clock::now();
  auto measurement = plan.measure_signal(signal_variant);
  const double measure_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - measure_start).count();

  const auto recover_start = std::chrono::steady_clock::now();
  auto recovery = plan.recover(measurement);
  const double recover_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - recover_start).count();
  return metrics_row_from_recovery(
      condition,
      params,
      signal,
      recovery,
      "fischer2025",
      trial,
      signal_seed,
      0,
      plan_seed,
      params.output_cap(),
      0,
      true,
      0.0,
      measure_seconds,
      recover_seconds);
}

void write_trial_header(std::ofstream& csv) {
  csv << "condition_id,method,tier,signal_family,family_parameter,noise_model,perturbation_strength,n,k,measurement_count,c_constant,trial,signal_seed,matrix_seed,plan_seed,output_sparsity,iterations,converged,r_k,r_3k,success_r_k_le_2,success_r_3k_le_2,error_norm,tail_norm_k,tail_norm_3k,zero_r_k,zero_r_3k,signal_l2_norm,measure_time_seconds,recover_time_seconds,total_time_seconds,estimate_size,candidate_count,support_recall_k,support_precision_k,support_f1_k,support_recall_3k,support_precision_3k,support_f1_3k,final_residual_norm\n";
}

void write_trial_row(std::ofstream& csv, const TrialRow& row) {
  csv << row.condition_id << ',' << row.method << ',' << row.tier << ',' << row.family << ',' << row.family_parameter << ',' << row.noise_model << ',' << row.perturbation_strength << ','
      << row.n << ',' << row.k << ',' << row.measurement_count << ',' << row.c_constant_value << ',' << row.trial << ',' << row.signal_seed << ',' << row.matrix_seed << ',' << row.plan_seed << ','
      << row.output_sparsity << ',' << row.iterations << ',' << (row.converged ? 1 : 0) << ',' << row.r_k << ',' << row.r_3k << ',' << (row.success_r_k_le_2 ? 1 : 0) << ','
      << (row.success_r_3k_le_2 ? 1 : 0) << ',' << row.error_norm << ',' << row.tail_norm_k << ',' << row.tail_norm_3k << ',' << row.zero_r_k << ',' << row.zero_r_3k << ','
      << row.signal_l2_norm_value << ',' << row.measure_time_seconds << ',' << row.recover_time_seconds << ',' << row.total_time_seconds << ',' << row.estimate_size << ',' << row.candidate_count << ','
      << row.support_recall_k << ',' << row.support_precision_k << ',' << row.support_f1_k << ',' << row.support_recall_3k << ',' << row.support_precision_3k << ',' << row.support_f1_3k << ','
      << row.final_residual_norm << '\n';
}

void write_summary_header(std::ofstream& csv) {
  csv << "condition_id,method,tier,signal_family,family_parameter,noise_model,perturbation_strength,n,k,trials,measurement_count,c_constant,mean_r_k,median_r_k,max_r_k,mean_r_3k,median_r_3k,max_r_3k,success_rate_r_k_le_2,success_rate_r_3k_le_2,mean_measure_time_seconds,mean_recover_time_seconds,mean_total_time_seconds,mean_estimate_size,mean_iterations,convergence_rate\n";
}

double median(std::vector<double> values) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const std::size_t mid = values.size() / 2;
  return values.size() % 2 == 1 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

SummaryRow summarize_rows(const Condition& condition, const std::string& method, const std::vector<TrialRow>& rows) {
  SummaryRow summary;
  summary.condition = condition;
  summary.method = method;
  summary.trials = static_cast<int>(rows.size());
  if (rows.empty()) {
    return summary;
  }
  summary.measurement_count = rows.front().measurement_count;
  summary.c_constant_value = rows.front().c_constant_value;
  std::vector<double> r_k_values;
  std::vector<double> r_3k_values;
  r_k_values.reserve(rows.size());
  r_3k_values.reserve(rows.size());
  for (const auto& row : rows) {
    r_k_values.push_back(row.r_k);
    r_3k_values.push_back(row.r_3k);
    summary.mean_r_k += row.r_k;
    summary.max_r_k = std::max(summary.max_r_k, row.r_k);
    summary.mean_r_3k += row.r_3k;
    summary.max_r_3k = std::max(summary.max_r_3k, row.r_3k);
    summary.success_rate_r_k_le_2 += row.success_r_k_le_2 ? 1.0 : 0.0;
    summary.success_rate_r_3k_le_2 += row.success_r_3k_le_2 ? 1.0 : 0.0;
    summary.mean_measure_time += row.measure_time_seconds;
    summary.mean_recover_time += row.recover_time_seconds;
    summary.mean_total_time += row.total_time_seconds;
    summary.mean_estimate_size += static_cast<double>(row.estimate_size);
    summary.mean_iterations += static_cast<double>(row.iterations);
    summary.convergence_rate += row.converged ? 1.0 : 0.0;
  }
  const double denom = static_cast<double>(rows.size());
  summary.mean_r_k /= denom;
  summary.mean_r_3k /= denom;
  summary.success_rate_r_k_le_2 /= denom;
  summary.success_rate_r_3k_le_2 /= denom;
  summary.mean_measure_time /= denom;
  summary.mean_recover_time /= denom;
  summary.mean_total_time /= denom;
  summary.mean_estimate_size /= denom;
  summary.mean_iterations /= denom;
  summary.convergence_rate /= denom;
  summary.median_r_k = median(std::move(r_k_values));
  summary.median_r_3k = median(std::move(r_3k_values));
  return summary;
}

void write_summary_row(std::ofstream& csv, const SummaryRow& summary) {
  const auto& c = summary.condition;
  csv << c.condition_id << ',' << summary.method << ",full-support," << c.family << ',' << c.family_parameter << ',' << c.noise_model << ',' << c.perturbation_strength << ','
      << c.n << ',' << c.k << ',' << summary.trials << ',' << summary.measurement_count << ',' << summary.c_constant_value << ',' << summary.mean_r_k << ',' << summary.median_r_k << ','
      << summary.max_r_k << ',' << summary.mean_r_3k << ',' << summary.median_r_3k << ',' << summary.max_r_3k << ',' << summary.success_rate_r_k_le_2 << ','
      << summary.success_rate_r_3k_le_2 << ',' << summary.mean_measure_time << ',' << summary.mean_recover_time << ',' << summary.mean_total_time << ',' << summary.mean_estimate_size << ','
      << summary.mean_iterations << ',' << summary.convergence_rate << '\n';
}

void print_summary(const SummaryRow& summary) {
  const auto& c = summary.condition;
  std::cout << "[condition " << c.condition_id << "::" << summary.method << "]\n";
  std::cout << "signal_family: " << c.family << "\n";
  std::cout << "family_parameter: " << c.family_parameter << "\n";
  std::cout << "noise_model: " << c.noise_model << "\n";
  std::cout << "perturbation_strength: " << c.perturbation_strength << "\n";
  std::cout << "n: " << c.n << "\n";
  std::cout << "k: " << c.k << "\n";
  std::cout << "measurement_count: " << summary.measurement_count << "\n";
  std::cout << "c_constant: " << summary.c_constant_value << "\n";
  std::cout << "trials: " << summary.trials << "\n";
  std::cout << "mean_r_k: " << summary.mean_r_k << "\n";
  std::cout << "mean_r_3k: " << summary.mean_r_3k << "\n";
  std::cout << "success_rate_r_k_le_2: " << summary.success_rate_r_k_le_2 << "\n";
  std::cout << "mean_measure_time_seconds: " << summary.mean_measure_time << "\n";
  std::cout << "mean_recover_time_seconds: " << summary.mean_recover_time << "\n";
  std::cout << "mean_total_time_seconds: " << summary.mean_total_time << "\n\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = parse_string_arg(argc, argv, "--mode", "main-full-support");
    const std::string family = parse_string_arg(argc, argv, "--family", POWER_LAW_PROFILE_FAMILY);
    const double family_parameter = parse_double_arg(argc, argv, "--family-parameter", 2.0);
    const std::string noise = parse_string_arg(argc, argv, "--noise", DENSE_GAUSSIAN_NOISE);
    const double rho = parse_double_arg(argc, argv, "--rho", 0.0);
    const auto n_values = parse_u64_list_arg(argc, argv, "--n-values", {16384});
    const std::size_t k = static_cast<std::size_t>(parse_u64_arg(argc, argv, "--k", mode == "main-full-support" ? 0 : 16));
    const int trials = parse_int_arg(argc, argv, "--trials", 1);
    const int tail_repetitions = parse_int_arg(argc, argv, "--tail-repetitions", 100);
    const int requested_jobs = parse_int_arg(argc, argv, "--jobs", 1);
    const int jobs = requested_jobs <= 0 ? std::max(1U, std::thread::hardware_concurrency()) : requested_jobs;
    const double count_sketch_depth_multiplier = parse_double_arg(argc, argv, "--count-sketch-depth-multiplier", 1.0);
    const int max_iters = parse_int_arg(argc, argv, "--max-iters", 10);
    const double tolerance = parse_double_arg(argc, argv, "--early-stop-tol", 1e-4);
    const std::uint64_t base_seed = parse_u64_arg(argc, argv, "--base-seed", 830000);
    const std::size_t condition_offset = static_cast<std::size_t>(parse_u64_arg(argc, argv, "--condition-offset", 0));
    const std::size_t condition_limit = static_cast<std::size_t>(parse_u64_arg(argc, argv, "--condition-limit", std::numeric_limits<Index>::max()));
    const std::string csv_path = parse_string_arg(argc, argv, "--csv", "");
    const std::string summary_csv_path = parse_string_arg(argc, argv, "--summary-csv", "");
    const bool include_fastcs = has_flag(argc, argv, "--include-fastcs");
    const bool quiet = has_flag(argc, argv, "--quiet");

    if (trials < 1) {
      throw std::invalid_argument("trials must be positive");
    }
    const auto all_conditions = build_conditions(mode, n_values, k, family, family_parameter, noise, rho);
    if (condition_offset > all_conditions.size()) {
      throw std::invalid_argument("condition-offset exceeds condition count");
    }
    const std::size_t condition_end = std::min(all_conditions.size(), condition_offset + std::min(condition_limit, all_conditions.size() - condition_offset));
    std::vector<Condition> conditions(all_conditions.begin() + static_cast<std::ptrdiff_t>(condition_offset), all_conditions.begin() + static_cast<std::ptrdiff_t>(condition_end));

    std::ofstream csv;
    if (!csv_path.empty()) {
      csv.open(csv_path);
      csv << std::setprecision(12);
      write_trial_header(csv);
    }
    std::ofstream summary_csv;
    if (!summary_csv_path.empty()) {
      summary_csv.open(summary_csv_path);
      summary_csv << std::setprecision(12);
      write_summary_header(summary_csv);
    }

    std::cout << std::fixed << std::setprecision(6);
    const auto suite_start = std::chrono::steady_clock::now();
    int total_trials = 0;
    if (!quiet) {
      std::cout << "[setup]\n";
      std::cout << "mode: " << mode << "\n";
      std::cout << "conditions: " << conditions.size() << "\n";
      std::cout << "condition_offset: " << condition_offset << "\n";
      std::cout << "total_available_conditions: " << all_conditions.size() << "\n";
      std::cout << "trials_per_condition: " << trials << "\n";
      std::cout << "jobs: " << jobs << "\n";
      std::cout << "include_fastcs: " << (include_fastcs ? 1 : 0) << "\n";
      std::cout << "cosamp_max_iters: " << max_iters << "\n";
      std::cout << "cosamp_early_stop_tol: " << tolerance << "\n\n";
    }

    for (std::size_t condition_index = 0; condition_index < conditions.size(); ++condition_index) {
      const auto& condition = conditions[condition_index];
      auto params = build_params(condition.n, condition.k, tail_repetitions, count_sketch_depth_multiplier);
      std::vector<TrialRow> gaussian_rows(static_cast<std::size_t>(trials));
      std::vector<TrialRow> fastcs_rows(include_fastcs ? static_cast<std::size_t>(trials) : 0);
      if (include_fastcs) {
        (void)Fischer2025Plan::random(params, base_seed + 14000003ULL + 1000003ULL * static_cast<std::uint64_t>(condition_offset + condition_index));
      }

      std::atomic<int> next_trial{0};
      std::vector<std::future<void>> futures;
      const int worker_count = std::max(1, std::min(jobs, trials));
      futures.reserve(static_cast<std::size_t>(worker_count));
      for (int worker = 0; worker < worker_count; ++worker) {
        futures.push_back(std::async(std::launch::async, [&]() {
          while (true) {
            const int trial = next_trial.fetch_add(1);
            if (trial >= trials) {
              break;
            }
            const std::uint64_t global_condition_index = static_cast<std::uint64_t>(condition_offset + condition_index);
            const std::uint64_t signal_seed = base_seed + 1000003ULL * global_condition_index + static_cast<std::uint64_t>(trial);
            const std::uint64_t matrix_seed = base_seed + 7000001ULL + 1000003ULL * global_condition_index + static_cast<std::uint64_t>(trial);
            const std::uint64_t plan_seed = base_seed + 14000003ULL + 1000003ULL * global_condition_index + static_cast<std::uint64_t>(trial);
            std::mt19937_64 signal_rng(signal_seed);
            auto raw_signal = generate_full_support_signal(condition.family, condition.n, condition.k, signal_rng, condition.family_parameter, condition.noise_model, condition.perturbation_strength);
            Signal signal_variant = scale_signal(raw_signal, analytical_rms_calibration_scale(condition.perturbation_strength));
            auto signal = std::get<std::vector<double>>(signal_variant);

            gaussian_rows[static_cast<std::size_t>(trial)] = run_gaussian_trial(condition, params, signal, trial, signal_seed, matrix_seed, max_iters, tolerance);
            if (include_fastcs) {
              fastcs_rows[static_cast<std::size_t>(trial)] = run_fastcs_trial(condition, params, signal, trial, signal_seed, plan_seed);
            }
          }
        }));
      }
      for (auto& future : futures) {
        future.get();
      }

      for (int trial = 0; trial < trials; ++trial) {
        if (csv.is_open()) {
          write_trial_row(csv, gaussian_rows[static_cast<std::size_t>(trial)]);
          if (include_fastcs) {
            write_trial_row(csv, fastcs_rows[static_cast<std::size_t>(trial)]);
          }
        }
      }
      total_trials += trials;

      auto gaussian_summary = summarize_rows(condition, "gaussian-cosamp", gaussian_rows);
      if (summary_csv.is_open()) {
        write_summary_row(summary_csv, gaussian_summary);
      }
      if (!quiet) {
        print_summary(gaussian_summary);
      }
      if (include_fastcs) {
        auto fastcs_summary = summarize_rows(condition, "fischer2025", fastcs_rows);
        if (summary_csv.is_open()) {
          write_summary_row(summary_csv, fastcs_summary);
        }
        if (!quiet) {
          print_summary(fastcs_summary);
        }
      }
    }

    const double suite_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - suite_start).count();
    std::cout << "[overall]\n";
    std::cout << "conditions: " << conditions.size() << "\n";
    std::cout << "signal_trials: " << total_trials << "\n";
    std::cout << "method_trial_rows: " << total_trials * (include_fastcs ? 2 : 1) << "\n";
    std::cout << "suite_wall_time_seconds: " << suite_seconds << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "gaussian_cosamp_baseline_benchmark: " << error.what() << '\n';
    return 1;
  }
}
