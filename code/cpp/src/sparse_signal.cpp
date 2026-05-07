#include "fastcs_cpp/sparse_signal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace fastcs_cpp {
namespace {
void validate_index(Index index, Index n) {
  if (index >= n) {
    throw std::invalid_argument("support index out of range");
  }
}
}  // namespace

SparseSignal::SparseSignal(Index n_value, std::vector<Index> support_value, std::vector<double> values_value)
    : n(n_value), support(std::move(support_value)), values(std::move(values_value)) {
  if (n < 1) {
    throw std::invalid_argument("n must be positive");
  }
  if (support.size() != values.size()) {
    throw std::invalid_argument("support and values must have matching sizes");
  }

  std::vector<std::pair<Index, double>> entries;
  entries.reserve(support.size());
  for (std::size_t i = 0; i < support.size(); ++i) {
    validate_index(support[i], n);
    if (values[i] != 0.0) {
      entries.emplace_back(support[i], values[i]);
    }
  }
  std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

  support.clear();
  values.clear();
  for (const auto& [index, value] : entries) {
    if (!support.empty() && support.back() == index) {
      values.back() += value;
      if (values.back() == 0.0) {
        support.pop_back();
        values.pop_back();
      }
    } else {
      support.push_back(index);
      values.push_back(value);
    }
  }
}

double SparseSignal::l2_norm() const { return fastcs_cpp::l2_norm(values); }

void SparseSignal::scale_in_place(double scale) {
  for (double& value : values) {
    value *= scale;
  }
}

SparseSignal SparseSignal::scaled(double scale) const {
  auto scaled_values = values;
  for (double& value : scaled_values) {
    value *= scale;
  }
  return SparseSignal(n, support, std::move(scaled_values));
}

std::vector<double> SparseSignal::to_dense() const {
  if (n > static_cast<Index>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("dense materialization exceeds platform size");
  }
  std::vector<double> dense(static_cast<std::size_t>(n), 0.0);
  for (std::size_t i = 0; i < support.size(); ++i) {
    dense[static_cast<std::size_t>(support[i])] = values[i];
  }
  return dense;
}

std::vector<Index> SparseSignal::top_k_support(std::size_t k) const {
  if (k == 0 || support.empty()) {
    return {};
  }
  k = std::min(k, support.size());
  std::vector<std::size_t> order(support.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return std::abs(values[a]) < std::abs(values[b]);
  });
  std::vector<Index> selected;
  selected.reserve(k);
  for (std::size_t i = order.size() - k; i < order.size(); ++i) {
    selected.push_back(support[order[i]]);
  }
  std::sort(selected.begin(), selected.end());
  return selected;
}

double SparseSignal::best_k_tail_norm(std::size_t k) const {
  if (k == 0) {
    return l2_norm();
  }
  if (k >= values.size()) {
    return 0.0;
  }
  std::vector<double> magnitudes(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    magnitudes[i] = std::abs(values[i]);
  }
  std::nth_element(magnitudes.begin(), magnitudes.end() - static_cast<std::ptrdiff_t>(k), magnitudes.end());
  const double cutoff = *(magnitudes.end() - static_cast<std::ptrdiff_t>(k));
  std::size_t above = 0;
  std::size_t equal_kept = 0;
  for (double magnitude : magnitudes) {
    if (magnitude > cutoff) {
      ++above;
    }
  }
  const std::size_t equal_to_keep = k - above;
  double sumsq = 0.0;
  for (double value : values) {
    const double magnitude = std::abs(value);
    if (magnitude > cutoff) {
      continue;
    }
    if (magnitude == cutoff && equal_kept < equal_to_keep) {
      ++equal_kept;
      continue;
    }
    sumsq += value * value;
  }
  return std::sqrt(sumsq);
}

double SparseSignal::error_norm_against(const std::vector<Index>& estimate_support, const std::vector<double>& estimate_values) const {
  if (estimate_support.size() != estimate_values.size()) {
    throw std::invalid_argument("estimate support and values must match");
  }
  std::unordered_map<Index, double> residual;
  residual.reserve(support.size() + estimate_support.size());
  for (std::size_t i = 0; i < support.size(); ++i) {
    residual[support[i]] += values[i];
  }
  for (std::size_t i = 0; i < estimate_support.size(); ++i) {
    residual[estimate_support[i]] -= estimate_values[i];
  }
  double sumsq = 0.0;
  for (const auto& [_, value] : residual) {
    sumsq += value * value;
  }
  return std::sqrt(sumsq);
}

double l2_norm(const std::vector<double>& values) {
  double sumsq = 0.0;
  for (double value : values) {
    sumsq += value * value;
  }
  return std::sqrt(sumsq);
}

std::vector<Index> top_k_support_dense(const std::vector<double>& values, std::size_t k) {
  if (k == 0 || values.empty()) {
    return {};
  }
  k = std::min(k, values.size());
  std::vector<std::size_t> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return std::abs(values[a]) < std::abs(values[b]);
  });
  std::vector<Index> selected;
  selected.reserve(k);
  for (std::size_t i = order.size() - k; i < order.size(); ++i) {
    selected.push_back(static_cast<Index>(order[i]));
  }
  std::sort(selected.begin(), selected.end());
  return selected;
}

double best_k_tail_norm_dense(const std::vector<double>& values, std::size_t k) {
  if (k == 0) {
    return l2_norm(values);
  }
  if (k >= values.size()) {
    return 0.0;
  }
  std::vector<double> magnitudes(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    magnitudes[i] = std::abs(values[i]);
  }
  std::nth_element(magnitudes.begin(), magnitudes.end() - static_cast<std::ptrdiff_t>(k), magnitudes.end());
  const double cutoff = *(magnitudes.end() - static_cast<std::ptrdiff_t>(k));
  std::size_t above = 0;
  std::size_t equal_kept = 0;
  for (double magnitude : magnitudes) {
    if (magnitude > cutoff) {
      ++above;
    }
  }
  const std::size_t equal_to_keep = k - above;
  double sumsq = 0.0;
  for (double value : values) {
    const double magnitude = std::abs(value);
    if (magnitude > cutoff) {
      continue;
    }
    if (magnitude == cutoff && equal_kept < equal_to_keep) {
      ++equal_kept;
      continue;
    }
    sumsq += value * value;
  }
  return std::sqrt(sumsq);
}

double error_norm_dense(const std::vector<double>& truth, const std::vector<Index>& support, const std::vector<double>& values) {
  if (support.size() != values.size()) {
    throw std::invalid_argument("estimate support and values must match");
  }
  std::vector<double> residual = truth;
  for (std::size_t i = 0; i < support.size(); ++i) {
    if (support[i] >= residual.size()) {
      throw std::invalid_argument("estimate index out of range");
    }
    residual[static_cast<std::size_t>(support[i])] -= values[i];
  }
  return l2_norm(residual);
}

std::vector<Index> sample_support(Index n, std::size_t count, std::mt19937_64& rng) {
  if (count > n) {
    throw std::invalid_argument("support size must lie in [0, n]");
  }
  if (count == 0) {
    return {};
  }

  if (n <= static_cast<Index>(count) * 8 && n <= 20'000'000ULL) {
    std::vector<Index> values(static_cast<std::size_t>(n));
    std::iota(values.begin(), values.end(), Index{0});
    std::shuffle(values.begin(), values.end(), rng);
    values.resize(count);
    return values;
  }

  std::unordered_set<Index> seen;
  seen.reserve(count * 2);
  std::vector<Index> selected;
  selected.reserve(count);
  std::uniform_int_distribution<Index> dist(0, n - 1);
  while (selected.size() < count) {
    const Index candidate = dist(rng);
    if (seen.insert(candidate).second) {
      selected.push_back(candidate);
    }
  }
  return selected;
}

int random_sign(std::mt19937_64& rng) {
  return (rng() & 1ULL) == 0ULL ? -1 : 1;
}

std::vector<double> random_signs(std::size_t count, std::mt19937_64& rng) {
  std::vector<double> signs(count);
  for (double& sign : signs) {
    sign = static_cast<double>(random_sign(rng));
  }
  return signs;
}

}  // namespace fastcs_cpp
