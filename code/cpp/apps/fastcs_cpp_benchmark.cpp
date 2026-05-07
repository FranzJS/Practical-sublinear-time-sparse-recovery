#include "fastcs_cpp/fischer2025.hpp"
#include "fastcs_cpp/manuscript_signals.hpp"
#include "fastcs_cpp/study.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace fastcs_cpp;

namespace {
struct Condition {
  std::string condition_id;
  std::string tier;
  std::string family;
  double family_parameter = 0.0;
  std::string noise_model;
  double perturbation_strength = 0.0;
  std::uint64_t calibration_seed = 0;
  Index n = 0;
  std::size_t k = 0;
};

struct TrialRow {
  std::string condition_id;
  std::string tier;
  std::string family;
  double family_parameter = 0.0;
  std::string noise_model;
  double perturbation_strength = 0.0;
  Index n = 0;
  std::size_t k = 0;
  int trial = 0;
  std::uint64_t signal_seed = 0;
  std::uint64_t plan_seed = 0;
  double normalized_l2_over_tail = 0.0;
  double normalized_l2_over_tail_3k = 0.0;
  bool success_r_le_2 = false;
  bool success_r3k_le_2 = false;
  double error_norm = 0.0;
  double tail_norm = 0.0;
  double tail_norm_3k = 0.0;
  double zero_r_k = 0.0;
  double zero_r_3k = 0.0;
  double signal_l2_norm = 0.0;
  double measure_time_seconds = 0.0;
  double recover_time_seconds = 0.0;
  double total_time_seconds = 0.0;
  std::size_t estimate_size = 0;
  std::size_t candidate_count = 0;
  double support_recall = 0.0;
  double support_precision = 0.0;
  double support_f1 = 0.0;
  double support_recall_3k = 0.0;
  double support_precision_3k = 0.0;
  double support_f1_3k = 0.0;
};

struct ConditionSummary {
  Condition condition;
  int trials = 0;
  double calibration_scale = 0.0;
  double calibration_time_seconds = 0.0;
  std::string calibration_mode = "analytical-rms";
  std::size_t measurement_count = 0;
  double c_constant_value = 0.0;
  double mean_r = 0.0;
  double median_r = 0.0;
  double max_r = 0.0;
  double mean_r_3k = 0.0;
  double median_r_3k = 0.0;
  double max_r_3k = 0.0;
  double success_rate = 0.0;
  double success_rate_r3k = 0.0;
  double mean_signal_l2_norm = 0.0;
  double mean_measure_time = 0.0;
  double mean_recover_time = 0.0;
  double mean_total_time = 0.0;
  double mean_support_recall = 0.0;
  double mean_support_precision = 0.0;
  double mean_support_f1 = 0.0;
  double mean_support_recall_3k = 0.0;
  double mean_support_precision_3k = 0.0;
  double mean_support_f1_3k = 0.0;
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

Signal raw_signal_for_condition(const Condition& condition, std::mt19937_64& rng) {
  if (condition.tier == "full-support") {
    return generate_full_support_signal(condition.family, condition.n, condition.k, rng, condition.family_parameter, condition.noise_model, condition.perturbation_strength);
  }
  if (condition.tier == "dimensionally-hidden") {
    return generate_dimensionally_hidden_signal(condition.family, condition.n, condition.k, rng, condition.family_parameter, condition.noise_model, condition.perturbation_strength);
  }
  throw std::invalid_argument("unsupported benchmark tier");
}

std::vector<Condition> minimal_conditions(Index full_n, Index hidden_n, std::size_t k) {
  return {
      {"full-c1-gaussian", "full-support", POWER_LAW_TAIL_FAMILY, 0.2, DENSE_GAUSSIAN_NOISE, 0.1, 101, full_n, k},
      {"full-c2-student", "full-support", NEAR_THRESHOLD_DECOY_FAMILY, 0.4, DENSE_STUDENT_T_NOISE, 0.1, 102, full_n, k},
      {"full-c3-pareto", "full-support", MULTISCALE_DYADIC_TAIL_FAMILY, 0.4, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 103, full_n, k},
      {"full-g1-gaussian", "full-support", EXPONENTIAL_PROFILE_FAMILY, 1.0, DENSE_GAUSSIAN_NOISE, 0.1, 104, full_n, k},
      {"full-g2-student", "full-support", POWER_LAW_PROFILE_FAMILY, 1.5, DENSE_STUDENT_T_NOISE, 0.1, 105, full_n, k},
      {"full-g3-pareto", "full-support", CROWDED_SHOULDER_PROFILE_FAMILY, 3.0, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 106, full_n, k},
      {"hidden-c1-gaussian", "dimensionally-hidden", POWER_LAW_TAIL_FAMILY, 0.2, DENSE_GAUSSIAN_NOISE, 0.1, 201, hidden_n, k},
      {"hidden-c2-student", "dimensionally-hidden", NEAR_THRESHOLD_DECOY_FAMILY, 0.4, DENSE_STUDENT_T_NOISE, 0.1, 202, hidden_n, k},
      {"hidden-c3-pareto", "dimensionally-hidden", MULTISCALE_DYADIC_TAIL_FAMILY, 0.4, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 203, hidden_n, k},
      {"hidden-g1-gaussian", "dimensionally-hidden", EXPONENTIAL_PROFILE_FAMILY, 1.0, DENSE_GAUSSIAN_NOISE, 0.1, 204, hidden_n, k},
      {"hidden-g2-student", "dimensionally-hidden", POWER_LAW_PROFILE_FAMILY, 1.5, DENSE_STUDENT_T_NOISE, 0.1, 205, hidden_n, k},
      {"hidden-g3-pareto", "dimensionally-hidden", CROWDED_SHOULDER_PROFILE_FAMILY, 3.0, SPARSE_PARETO_IMPULSES_NOISE, 0.3, 206, hidden_n, k},
  };
}

std::vector<std::pair<std::string, double>> manuscript_family_grid() {
  std::vector<std::pair<std::string, double>> families;
  for (double value : {0.1, 0.2, 0.3, 0.4}) families.push_back({MULTISCALE_DYADIC_TAIL_FAMILY, value});
  for (double value : {0.30, 0.35, 0.40, 0.45}) families.push_back({HEAVY_TAIL_SHOULDER_FAMILY, value});
  for (double value : {0.75, 1.0, 1.5, 2.0}) families.push_back({EXPONENTIAL_PROFILE_FAMILY, value});
  for (double value : {1.75, 2.0, 2.5, 3.0}) families.push_back({POWER_LAW_PROFILE_FAMILY, value});
  return families;
}

std::vector<std::pair<std::string, double>> appendix_c1_family_grid() {
  std::vector<std::pair<std::string, double>> families;
  for (double value : {0.1, 0.2, 0.3, 0.4}) families.push_back({POWER_LAW_TAIL_FAMILY, value});
  return families;
}

std::size_t full_support_main_k(Index n) {
  if (n == (1ULL << 14U)) {
    return 1ULL << 5U;
  }
  return static_cast<std::size_t>(std::max<Index>(1, n / 1024ULL));
}

std::size_t hidden_main_k(Index n) {
  return static_cast<std::size_t>(
      std::max<Index>(1, (n == (1ULL << 32U) ? (1ULL << 8U) : (n == (1ULL << 40U) ? (1ULL << 10U) : (1ULL << 12U)))));
}

std::vector<Condition> family_grid_conditions(const std::vector<Index>& full_n_values, const std::vector<Index>& hidden_n_values, const std::string& tier_filter, const std::vector<std::pair<std::string, double>>& families) {
  const std::vector<double> rho_grid = {0.0, 0.03, 0.1, 0.3};
  const std::vector<std::string> noises = {DENSE_GAUSSIAN_NOISE, DENSE_STUDENT_T_NOISE, SPARSE_PARETO_IMPULSES_NOISE};

  std::vector<Condition> conditions;
  std::uint64_t calibration_seed = 1000;
  auto add_tier = [&](const std::string& tier, const std::vector<Index>& n_values) {
    for (Index n : n_values) {
      const std::size_t k = tier == "full-support" ? full_support_main_k(n) : hidden_main_k(n);
      for (const auto& [family, family_parameter] : families) {
        for (const auto& noise : noises) {
          for (double rho : rho_grid) {
            std::ostringstream id;
            id << (tier == "full-support" ? "full" : "hidden")
               << "-n" << n
               << "-k" << k
               << '-' << family_short_name(family)
               << '-' << sanitize_double(family_parameter)
               << '-' << noise_short_name(noise)
               << "-rho" << sanitize_double(rho);
            conditions.push_back({id.str(), tier, family, family_parameter, noise, rho, calibration_seed++, n, k});
          }
        }
      }
    }
  };

  if (tier_filter == "all" || tier_filter == "full-support") {
    add_tier("full-support", full_n_values);
  }
  if (tier_filter == "all" || tier_filter == "dimensionally-hidden") {
    add_tier("dimensionally-hidden", hidden_n_values);
  }
  return conditions;
}

std::vector<Condition> manuscript_main_conditions(const std::vector<Index>& full_n_values, const std::vector<Index>& hidden_n_values, const std::string& tier_filter) {
  return family_grid_conditions(full_n_values, hidden_n_values, tier_filter, manuscript_family_grid());
}

std::vector<Condition> appendix_c1_conditions(const std::vector<Index>& full_n_values, const std::vector<Index>& hidden_n_values, const std::string& tier_filter) {
  return family_grid_conditions(full_n_values, hidden_n_values, tier_filter, appendix_c1_family_grid());
}

std::vector<Condition> single_condition(const std::string& condition_id, Index n, std::size_t k, const std::string& tier, const std::string& family, double family_parameter, const std::string& noise, double rho) {
  return {{condition_id, tier, family, family_parameter, noise, rho, 101, n, k}};
}

void apply_condition_window(std::vector<Condition>& conditions, std::size_t offset, std::size_t limit) {
  if (offset >= conditions.size()) {
    conditions.clear();
    return;
  }
  const std::size_t end = limit == 0 ? conditions.size() : std::min(conditions.size(), offset + limit);
  conditions = std::vector<Condition>(conditions.begin() + static_cast<std::ptrdiff_t>(offset), conditions.begin() + static_cast<std::ptrdiff_t>(end));
}

double normalized_ratio(double numerator, double denominator) {
  if (denominator == 0.0) {
    return numerator == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
  }
  return numerator / denominator;
}

void write_trial_header(std::ofstream& csv) {
  csv << "condition_id,tier,signal_family,family_parameter,noise_model,perturbation_strength,n,k,trial,signal_seed,plan_seed,normalized_l2_over_tail,normalized_l2_over_tail_3k,success_r_le_2,success_r3k_le_2,error_norm,tail_norm,tail_norm_3k,zero_r_k,zero_r_3k,signal_l2_norm,measure_time_seconds,recover_time_seconds,total_time_seconds,estimate_size,candidate_count,support_recall,support_precision,support_f1,support_recall_3k,support_precision_3k,support_f1_3k\n";
}

void write_trial_row(std::ofstream& csv, const TrialRow& row) {
  csv << row.condition_id << ',' << row.tier << ',' << row.family << ',' << row.family_parameter << ',' << row.noise_model << ',' << row.perturbation_strength << ','
      << row.n << ',' << row.k << ',' << row.trial << ',' << row.signal_seed << ',' << row.plan_seed << ',' << row.normalized_l2_over_tail << ',' << row.normalized_l2_over_tail_3k << ','
      << (row.success_r_le_2 ? 1 : 0) << ',' << (row.success_r3k_le_2 ? 1 : 0) << ',' << row.error_norm << ',' << row.tail_norm << ',' << row.tail_norm_3k << ','
      << row.zero_r_k << ',' << row.zero_r_3k << ',' << row.signal_l2_norm << ',' << row.measure_time_seconds << ','
      << row.recover_time_seconds << ',' << row.total_time_seconds << ',' << row.estimate_size << ',' << row.candidate_count << ',' << row.support_recall << ','
      << row.support_precision << ',' << row.support_f1 << ',' << row.support_recall_3k << ',' << row.support_precision_3k << ',' << row.support_f1_3k << '\n';
}

void write_summary_header(std::ofstream& csv) {
  csv << "condition_id,tier,signal_family,family_parameter,noise_model,perturbation_strength,n,k,trials,calibration_seed,calibration_mode,calibration_scale,calibration_time_seconds,measurement_count,c_constant,mean_r,median_r,max_r,mean_r_3k,median_r_3k,max_r_3k,success_rate_r_le_2,success_rate_r3k_le_2,mean_signal_l2_norm,mean_measure_time_seconds,mean_recover_time_seconds,mean_total_time_seconds,mean_support_recall,mean_support_precision,mean_support_f1,mean_support_recall_3k,mean_support_precision_3k,mean_support_f1_3k\n";
}

void write_summary_row(std::ofstream& csv, const ConditionSummary& summary) {
  const auto& c = summary.condition;
  csv << c.condition_id << ',' << c.tier << ',' << c.family << ',' << c.family_parameter << ',' << c.noise_model << ',' << c.perturbation_strength << ','
      << c.n << ',' << c.k << ',' << summary.trials << ',' << c.calibration_seed << ',' << summary.calibration_mode << ',' << summary.calibration_scale << ',' << summary.calibration_time_seconds << ','
      << summary.measurement_count << ',' << summary.c_constant_value << ',' << summary.mean_r << ',' << summary.median_r << ',' << summary.max_r << ','
      << summary.mean_r_3k << ',' << summary.median_r_3k << ',' << summary.max_r_3k << ',' << summary.success_rate << ',' << summary.success_rate_r3k << ',' << summary.mean_signal_l2_norm << ',' << summary.mean_measure_time << ',' << summary.mean_recover_time << ','
      << summary.mean_total_time << ',' << summary.mean_support_recall << ',' << summary.mean_support_precision << ',' << summary.mean_support_f1 << ','
      << summary.mean_support_recall_3k << ',' << summary.mean_support_precision_3k << ',' << summary.mean_support_f1_3k << '\n';
}

TrialRow run_one_trial(const Condition& condition, const Fischer2025Parameters& params, double calibration_scale, int trial, std::uint64_t base_plan_seed, std::size_t global_condition_index) {
  const std::uint64_t signal_seed = 11ULL + static_cast<std::uint64_t>(trial);
  const std::uint64_t plan_seed = base_plan_seed + 1000003ULL * static_cast<std::uint64_t>(global_condition_index) + static_cast<std::uint64_t>(trial);

  std::mt19937_64 signal_rng(signal_seed);
  Signal signal = scale_signal(raw_signal_for_condition(condition, signal_rng), calibration_scale);
  auto plan = Fischer2025Plan::random(params, plan_seed);

  const auto measure_start = std::chrono::steady_clock::now();
  auto measurement = plan.measure_signal(signal);
  const double measure_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - measure_start).count();

  const auto recover_start = std::chrono::steady_clock::now();
  auto result = plan.recover(measurement);
  const double recover_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - recover_start).count();

  const auto metrics = evaluate_recovery(signal, result, params.k);
  const auto metrics_3k = evaluate_recovery(signal, result, 3 * params.k);
  const double norm = signal_l2_norm(signal);

  TrialRow row;
  row.condition_id = condition.condition_id;
  row.tier = condition.tier;
  row.family = condition.family;
  row.family_parameter = condition.family_parameter;
  row.noise_model = condition.noise_model;
  row.perturbation_strength = condition.perturbation_strength;
  row.n = condition.n;
  row.k = condition.k;
  row.trial = trial;
  row.signal_seed = signal_seed;
  row.plan_seed = plan_seed;
  row.normalized_l2_over_tail = metrics.normalized_l2_over_tail;
  row.normalized_l2_over_tail_3k = metrics_3k.normalized_l2_over_tail;
  row.success_r_le_2 = metrics.normalized_l2_over_tail <= 2.0;
  row.success_r3k_le_2 = metrics_3k.normalized_l2_over_tail <= 2.0;
  row.error_norm = metrics.error_norm;
  row.tail_norm = metrics.tail_norm;
  row.tail_norm_3k = metrics_3k.tail_norm;
  row.zero_r_k = normalized_ratio(norm, metrics.tail_norm);
  row.zero_r_3k = normalized_ratio(norm, metrics_3k.tail_norm);
  row.signal_l2_norm = norm;
  row.measure_time_seconds = measure_seconds;
  row.recover_time_seconds = recover_seconds;
  row.total_time_seconds = measure_seconds + recover_seconds;
  row.estimate_size = metrics.estimate_size;
  row.candidate_count = metrics.candidate_count;
  row.support_recall = metrics.support_recall;
  row.support_precision = metrics.support_precision;
  row.support_f1 = metrics.support_f1;
  row.support_recall_3k = metrics_3k.support_recall;
  row.support_precision_3k = metrics_3k.support_precision;
  row.support_f1_3k = metrics_3k.support_f1;
  return row;
}

ConditionSummary summarize_condition(const Condition& condition, const std::vector<TrialRow>& rows, double calibration_scale, double calibration_time_seconds, const Fischer2025Parameters& params) {
  ConditionSummary summary;
  summary.condition = condition;
  summary.trials = static_cast<int>(rows.size());
  summary.calibration_scale = calibration_scale;
  summary.calibration_time_seconds = calibration_time_seconds;
  summary.measurement_count = measurement_count(params);
  summary.c_constant_value = c_constant(params);
  if (rows.empty()) {
    return summary;
  }

  std::vector<double> r_values;
  std::vector<double> r3k_values;
  r_values.reserve(rows.size());
  r3k_values.reserve(rows.size());
  for (const auto& row : rows) {
    r_values.push_back(row.normalized_l2_over_tail);
    r3k_values.push_back(row.normalized_l2_over_tail_3k);
    summary.mean_r += row.normalized_l2_over_tail;
    summary.max_r = std::max(summary.max_r, row.normalized_l2_over_tail);
    summary.mean_r_3k += row.normalized_l2_over_tail_3k;
    summary.max_r_3k = std::max(summary.max_r_3k, row.normalized_l2_over_tail_3k);
    summary.success_rate += row.success_r_le_2 ? 1.0 : 0.0;
    summary.success_rate_r3k += row.success_r3k_le_2 ? 1.0 : 0.0;
    summary.mean_signal_l2_norm += row.signal_l2_norm;
    summary.mean_measure_time += row.measure_time_seconds;
    summary.mean_recover_time += row.recover_time_seconds;
    summary.mean_total_time += row.total_time_seconds;
    summary.mean_support_recall += row.support_recall;
    summary.mean_support_precision += row.support_precision;
    summary.mean_support_f1 += row.support_f1;
    summary.mean_support_recall_3k += row.support_recall_3k;
    summary.mean_support_precision_3k += row.support_precision_3k;
    summary.mean_support_f1_3k += row.support_f1_3k;
  }

  const double denom = static_cast<double>(rows.size());
  summary.mean_r /= denom;
  summary.mean_r_3k /= denom;
  summary.success_rate /= denom;
  summary.success_rate_r3k /= denom;
  summary.mean_signal_l2_norm /= denom;
  summary.mean_measure_time /= denom;
  summary.mean_recover_time /= denom;
  summary.mean_total_time /= denom;
  summary.mean_support_recall /= denom;
  summary.mean_support_precision /= denom;
  summary.mean_support_f1 /= denom;
  summary.mean_support_recall_3k /= denom;
  summary.mean_support_precision_3k /= denom;
  summary.mean_support_f1_3k /= denom;

  std::sort(r_values.begin(), r_values.end());
  const std::size_t mid = r_values.size() / 2;
  summary.median_r = r_values.size() % 2 == 1 ? r_values[mid] : 0.5 * (r_values[mid - 1] + r_values[mid]);
  std::sort(r3k_values.begin(), r3k_values.end());
  summary.median_r_3k = r3k_values.size() % 2 == 1 ? r3k_values[mid] : 0.5 * (r3k_values[mid - 1] + r3k_values[mid]);
  return summary;
}

std::vector<TrialRow> run_trials_parallel(const Condition& condition, const Fischer2025Parameters& params, double calibration_scale, int trials, int jobs, std::uint64_t base_plan_seed, std::size_t global_condition_index) {
  if (trials < 1) {
    throw std::invalid_argument("trials must be positive");
  }
  jobs = std::max(1, std::min(jobs, trials));
  std::vector<TrialRow> rows(static_cast<std::size_t>(trials));
  std::atomic<int> next_trial{0};
  std::vector<std::future<void>> futures;
  futures.reserve(static_cast<std::size_t>(jobs));

  for (int worker = 0; worker < jobs; ++worker) {
    futures.push_back(std::async(std::launch::async, [&]() {
      while (true) {
        const int trial = next_trial.fetch_add(1);
        if (trial >= trials) {
          break;
        }
        rows[static_cast<std::size_t>(trial)] = run_one_trial(condition, params, calibration_scale, trial, base_plan_seed, global_condition_index);
      }
    }));
  }
  for (auto& future : futures) {
    future.get();
  }
  return rows;
}

void print_summary(const ConditionSummary& summary) {
  const auto& c = summary.condition;
  std::cout << "[condition " << c.condition_id << "]\n";
  std::cout << "tier: " << c.tier << "\n";
  std::cout << "signal_family: " << c.family << "\n";
  std::cout << "family_parameter: " << c.family_parameter << "\n";
  std::cout << "noise_model: " << c.noise_model << "\n";
  std::cout << "perturbation_strength: " << c.perturbation_strength << "\n";
  std::cout << "n: " << c.n << "\n";
  std::cout << "k: " << c.k << "\n";
  std::cout << "trials: " << summary.trials << "\n";
  std::cout << "calibration_mode: " << summary.calibration_mode << "\n";
  std::cout << "calibration_scale: " << summary.calibration_scale << "\n";
  std::cout << "calibration_time_seconds: " << summary.calibration_time_seconds << "\n";
  std::cout << "measurement_count: " << summary.measurement_count << "\n";
  std::cout << "c_constant: " << summary.c_constant_value << "\n";
  std::cout << "mean_r: " << summary.mean_r << "\n";
  std::cout << "median_r: " << summary.median_r << "\n";
  std::cout << "max_r: " << summary.max_r << "\n";
  std::cout << "mean_r_3k: " << summary.mean_r_3k << "\n";
  std::cout << "median_r_3k: " << summary.median_r_3k << "\n";
  std::cout << "max_r_3k: " << summary.max_r_3k << "\n";
  std::cout << "success_rate_r_le_2: " << summary.success_rate << "\n";
  std::cout << "success_rate_r3k_le_2: " << summary.success_rate_r3k << "\n";
  std::cout << "mean_support_recall: " << summary.mean_support_recall << "\n";
  std::cout << "mean_support_precision: " << summary.mean_support_precision << "\n";
  std::cout << "mean_support_f1: " << summary.mean_support_f1 << "\n";
  std::cout << "mean_support_recall_3k: " << summary.mean_support_recall_3k << "\n";
  std::cout << "mean_support_precision_3k: " << summary.mean_support_precision_3k << "\n";
  std::cout << "mean_support_f1_3k: " << summary.mean_support_f1_3k << "\n";
  std::cout << "mean_measure_time_seconds: " << summary.mean_measure_time << "\n";
  std::cout << "mean_recover_time_seconds: " << summary.mean_recover_time << "\n";
  std::cout << "mean_total_time_seconds: " << summary.mean_total_time << "\n\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = parse_string_arg(argc, argv, "--mode", "single");
    const std::string tier = parse_string_arg(argc, argv, "--tier", "full-support");
    const std::string tier_filter = parse_string_arg(argc, argv, "--tiers", "all");
    const std::string condition_id = parse_string_arg(argc, argv, "--condition-id", "single");
    const std::string family = parse_string_arg(argc, argv, "--family", POWER_LAW_TAIL_FAMILY);
    const std::string noise = parse_string_arg(argc, argv, "--noise", DENSE_GAUSSIAN_NOISE);
    const double family_parameter = parse_double_arg(argc, argv, "--family-parameter", 0.2);
    const double rho = parse_double_arg(argc, argv, "--rho", 0.1);
    const Index n = parse_u64_arg(argc, argv, "--n", tier == "full-support" ? (1ULL << 14U) : (1ULL << 24U));
    const Index hidden_n = parse_u64_arg(argc, argv, "--hidden-n", std::max<Index>(n, 1ULL << 24U));
    const std::size_t k = static_cast<std::size_t>(parse_u64_arg(argc, argv, "--k", 32));
    const int trials = parse_int_arg(argc, argv, "--trials", 2);
    const int tail_repetitions = parse_int_arg(argc, argv, "--tail-repetitions", 100);
    const int requested_jobs = parse_int_arg(argc, argv, "--jobs", 1);
    const int jobs = requested_jobs <= 0 ? std::max(1U, std::thread::hardware_concurrency()) : requested_jobs;
    const int max_conditions = parse_int_arg(argc, argv, "--max-conditions", 0);
    const auto condition_offset = static_cast<std::size_t>(parse_u64_arg(argc, argv, "--condition-offset", 0));
    const auto condition_limit = static_cast<std::size_t>(parse_u64_arg(argc, argv, "--condition-limit", 0));
    const double count_sketch_depth_multiplier = parse_double_arg(argc, argv, "--count-sketch-depth-multiplier", 1.0);
    const std::uint64_t base_plan_seed = parse_u64_arg(argc, argv, "--base-plan-seed", 880000);
    const std::string csv_path = parse_string_arg(argc, argv, "--csv", "");
    const std::string summary_csv_path = parse_string_arg(argc, argv, "--summary-csv", "");
    if (has_flag(argc, argv, "--calibration-samples")) {
      throw std::invalid_argument("--calibration-samples is deprecated; benchmark calibration is analytical-rms");
    }
    const bool quiet = has_flag(argc, argv, "--quiet");

    std::vector<Condition> conditions;
    if (mode == "single") {
      conditions = single_condition(condition_id, n, k, tier, family, family_parameter, noise, rho);
    } else if (mode == "minimal") {
      conditions = minimal_conditions(n, hidden_n, k);
    } else if (mode == "manuscript-main") {
      const auto full_n_values = parse_u64_list_arg(argc, argv, "--full-n-values", {1ULL << 14U, 1ULL << 16U, 1ULL << 18U, 1ULL << 20U, 1ULL << 22U});
      const auto hidden_n_values = parse_u64_list_arg(argc, argv, "--hidden-n-values", {1ULL << 32U, 1ULL << 40U, 1ULL << 48U});
      conditions = manuscript_main_conditions(full_n_values, hidden_n_values, tier_filter);
    } else if (mode == "appendix-c1") {
      const auto full_n_values = parse_u64_list_arg(argc, argv, "--full-n-values", {1ULL << 14U, 1ULL << 16U, 1ULL << 18U, 1ULL << 20U, 1ULL << 22U});
      const auto hidden_n_values = parse_u64_list_arg(argc, argv, "--hidden-n-values", {1ULL << 32U, 1ULL << 40U, 1ULL << 48U});
      conditions = appendix_c1_conditions(full_n_values, hidden_n_values, tier_filter);
    } else {
      throw std::invalid_argument("unsupported --mode; expected single, minimal, manuscript-main, or appendix-c1");
    }

    apply_condition_window(conditions, condition_offset, condition_limit);
    if (max_conditions > 0 && static_cast<std::size_t>(max_conditions) < conditions.size()) {
      conditions.resize(static_cast<std::size_t>(max_conditions));
    }
    if (conditions.empty()) {
      throw std::invalid_argument("no benchmark conditions selected");
    }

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
    int successful_trials = 0;

    if (!quiet) {
      std::cout << "[setup]\n";
      std::cout << "mode: " << mode << "\n";
      std::cout << "conditions: " << conditions.size() << "\n";
      std::cout << "trials_per_condition: " << trials << "\n";
      std::cout << "jobs: " << jobs << "\n";
      std::cout << "calibration_mode: analytical-rms\n\n";
    }

    for (std::size_t condition_index = 0; condition_index < conditions.size(); ++condition_index) {
      const auto& condition = conditions[condition_index];
      auto params = build_params(condition.n, condition.k, tail_repetitions, count_sketch_depth_multiplier);
      const double scale = analytical_rms_calibration_scale(condition.perturbation_strength);
      const double calibration_time = 0.0;

      const auto global_condition_index = condition_offset + condition_index;
      auto rows = run_trials_parallel(condition, params, scale, trials, jobs, base_plan_seed, global_condition_index);
      auto summary = summarize_condition(condition, rows, scale, calibration_time, params);
      total_trials += static_cast<int>(rows.size());
      for (const auto& row : rows) {
        successful_trials += row.success_r_le_2 ? 1 : 0;
        if (csv.is_open()) {
          write_trial_row(csv, row);
        }
      }
      if (summary_csv.is_open()) {
        write_summary_row(summary_csv, summary);
      }
      if (!quiet) {
        print_summary(summary);
      }
    }

    const double suite_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - suite_start).count();
    std::cout << "[overall]\n";
    std::cout << "conditions: " << conditions.size() << "\n";
    std::cout << "trials: " << total_trials << "\n";
    std::cout << "overall_success_rate_r_le_2: " << (total_trials == 0 ? 0.0 : static_cast<double>(successful_trials) / static_cast<double>(total_trials)) << "\n";
    std::cout << "suite_wall_time_seconds: " << suite_seconds << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "fastcs_cpp_benchmark: " << error.what() << '\n';
    return 1;
  }
}
