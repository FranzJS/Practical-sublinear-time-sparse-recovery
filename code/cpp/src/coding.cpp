#include "fastcs_cpp/coding.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace fastcs_cpp {
namespace {
const int PRIME_TABLE[] = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};

std::uint64_t binom(int n, int k) {
  if (k < 0 || k > n) {
    return 0;
  }
  k = std::min(k, n - k);
  long double result = 1.0L;
  for (int i = 1; i <= k; ++i) {
    result *= static_cast<long double>(n - k + i);
    result /= static_cast<long double>(i);
  }
  return static_cast<std::uint64_t>(std::llround(result));
}

int hamming_distance_mask(std::uint32_t a, std::uint32_t b) {
  return __builtin_popcount(a ^ b);
}

std::vector<std::uint32_t> balanced_word_masks(int length) {
  length = ensure_even_length(length);
  std::vector<std::uint32_t> masks;
  const std::uint32_t limit = 1U << length;
  for (std::uint32_t mask = 0; mask < limit; ++mask) {
    if (__builtin_popcount(mask) == length / 2) {
      masks.push_back(mask);
    }
  }
  return masks;
}

std::vector<std::uint32_t> balanced_farthest_sequence(int length) {
  auto words = balanced_word_masks(length);
  std::vector<std::uint8_t> chosen(words.size(), 0);
  std::vector<std::uint32_t> sequence;
  std::vector<int> current_min(words.size(), length + 1);
  std::size_t next_index = 0;
  while (sequence.size() < words.size()) {
    chosen[next_index] = 1;
    const std::uint32_t chosen_word = words[next_index];
    sequence.push_back(chosen_word);
    for (std::size_t i = 0; i < words.size(); ++i) {
      current_min[i] = std::min(current_min[i], hamming_distance_mask(words[i], chosen_word));
      if (chosen[i] != 0) {
        current_min[i] = -1;
      }
    }
    if (sequence.size() == words.size()) {
      break;
    }
    next_index = static_cast<std::size_t>(std::max_element(current_min.begin(), current_min.end()) - current_min.begin());
  }
  return sequence;
}

const std::vector<std::vector<std::uint8_t>>& balanced_inner_code(int length, int alphabet_size) {
  static std::map<std::pair<int, int>, std::vector<std::vector<std::uint8_t>>> cache;
  const auto key = std::make_pair(length, alphabet_size);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  if (balanced_codeword_capacity(length) < static_cast<std::uint64_t>(alphabet_size)) {
    throw std::invalid_argument("balanced block length cannot represent alphabet size");
  }
  auto sequence = balanced_farthest_sequence(length);
  std::vector<std::vector<std::uint8_t>> codewords(alphabet_size, std::vector<std::uint8_t>(length, 0));
  for (int row = 0; row < alphabet_size; ++row) {
    const auto word = sequence[static_cast<std::size_t>(row)];
    for (int bit = 0; bit < length; ++bit) {
      codewords[static_cast<std::size_t>(row)][static_cast<std::size_t>(bit)] = static_cast<std::uint8_t>((word >> bit) & 1U);
    }
  }
  auto [inserted, _] = cache.emplace(key, std::move(codewords));
  return inserted->second;
}

int minimum_pairwise_distance(const std::vector<std::vector<std::uint8_t>>& codewords) {
  if (codewords.size() < 2) {
    return -1;
  }
  int best = static_cast<int>(codewords.front().size());
  for (std::size_t i = 0; i + 1 < codewords.size(); ++i) {
    for (std::size_t j = i + 1; j < codewords.size(); ++j) {
      int distance = 0;
      for (std::size_t b = 0; b < codewords[i].size(); ++b) {
        distance += codewords[i][b] != codewords[j][b] ? 1 : 0;
      }
      best = std::min(best, distance);
    }
  }
  return best;
}

std::vector<int> base_digits(Index value, int base, int length) {
  std::vector<int> digits(static_cast<std::size_t>(length), 0);
  for (int offset = 0; offset < length; ++offset) {
    digits[static_cast<std::size_t>(offset)] = static_cast<int>(value % static_cast<Index>(base));
    value /= static_cast<Index>(base);
  }
  return digits;
}

Index digits_to_int(const std::vector<int>& digits, int base) {
  Index value = 0;
  Index place = 1;
  for (int digit : digits) {
    value += static_cast<Index>(digit) * place;
    place *= static_cast<Index>(base);
  }
  return value;
}

std::vector<int> poly_strip(std::vector<int> coeffs) {
  while (coeffs.size() > 1 && coeffs.back() == 0) {
    coeffs.pop_back();
  }
  return coeffs;
}

int mod_pow(int base, int exponent, int modulus) {
  long long result = 1;
  long long current = base % modulus;
  while (exponent > 0) {
    if ((exponent & 1) != 0) {
      result = (result * current) % modulus;
    }
    current = (current * current) % modulus;
    exponent >>= 1;
  }
  return static_cast<int>(result);
}

int mod_inverse(int value, int modulus) {
  return mod_pow((value % modulus + modulus) % modulus, modulus - 2, modulus);
}

int poly_eval(const std::vector<int>& coeffs, int x, int modulus) {
  int value = 0;
  for (auto it = coeffs.rbegin(); it != coeffs.rend(); ++it) {
    value = (static_cast<long long>(value) * x + *it) % modulus;
  }
  return value;
}

std::pair<std::vector<int>, std::vector<int>> poly_divmod(const std::vector<int>& dividend, const std::vector<int>& divisor, int modulus) {
  std::vector<int> numerator = dividend;
  for (int& value : numerator) {
    value = (value % modulus + modulus) % modulus;
  }
  std::vector<int> denominator = poly_strip(divisor);
  for (int& value : denominator) {
    value = (value % modulus + modulus) % modulus;
  }
  if (denominator.size() == 1 && denominator[0] == 0) {
    throw std::runtime_error("polynomial division by zero");
  }
  std::vector<int> quotient(std::max<std::size_t>(1, numerator.size() >= denominator.size() ? numerator.size() - denominator.size() + 1 : 1), 0);
  const int inverse_lead = mod_inverse(denominator.back(), modulus);
  while (numerator.size() >= denominator.size() && !(numerator.size() == 1 && numerator[0] == 0)) {
    const std::size_t degree_gap = numerator.size() - denominator.size();
    const int scale = static_cast<int>(static_cast<long long>(numerator.back()) * inverse_lead % modulus);
    quotient[degree_gap] = scale;
    for (std::size_t offset = 0; offset < denominator.size(); ++offset) {
      auto& target = numerator[degree_gap + offset];
      target = (target - static_cast<int>(static_cast<long long>(scale) * denominator[offset] % modulus) + modulus) % modulus;
    }
    numerator = poly_strip(numerator);
  }
  return {poly_strip(quotient), poly_strip(numerator)};
}

std::optional<std::vector<int>> solve_linear_system_mod(std::vector<std::vector<int>> matrix, std::vector<int> rhs, int modulus) {
  const std::size_t row_count = matrix.size();
  if (row_count == 0) {
    return std::vector<int>{};
  }
  const std::size_t col_count = matrix.front().size();
  std::vector<std::vector<int>> augmented(row_count, std::vector<int>(col_count + 1, 0));
  for (std::size_t row = 0; row < row_count; ++row) {
    for (std::size_t col = 0; col < col_count; ++col) {
      augmented[row][col] = (matrix[row][col] % modulus + modulus) % modulus;
    }
    augmented[row][col_count] = (rhs[row] % modulus + modulus) % modulus;
  }

  std::vector<std::size_t> pivot_columns;
  std::size_t pivot_row = 0;
  for (std::size_t column = 0; column < col_count; ++column) {
    std::optional<std::size_t> pivot;
    for (std::size_t row = pivot_row; row < row_count; ++row) {
      if (augmented[row][column] % modulus != 0) {
        pivot = row;
        break;
      }
    }
    if (!pivot.has_value()) {
      continue;
    }
    std::swap(augmented[pivot_row], augmented[*pivot]);
    const int inverse = mod_inverse(augmented[pivot_row][column], modulus);
    for (std::size_t entry = column; entry <= col_count; ++entry) {
      augmented[pivot_row][entry] = static_cast<int>(static_cast<long long>(augmented[pivot_row][entry]) * inverse % modulus);
    }
    for (std::size_t row = 0; row < row_count; ++row) {
      if (row == pivot_row) {
        continue;
      }
      const int factor = augmented[row][column] % modulus;
      if (factor == 0) {
        continue;
      }
      for (std::size_t entry = column; entry <= col_count; ++entry) {
        augmented[row][entry] = (augmented[row][entry] - static_cast<int>(static_cast<long long>(factor) * augmented[pivot_row][entry] % modulus) + modulus) % modulus;
      }
    }
    pivot_columns.push_back(column);
    ++pivot_row;
    if (pivot_row == row_count) {
      break;
    }
  }

  for (std::size_t row = 0; row < row_count; ++row) {
    bool all_zero = true;
    for (std::size_t column = 0; column < col_count; ++column) {
      if (augmented[row][column] % modulus != 0) {
        all_zero = false;
        break;
      }
    }
    if (all_zero && augmented[row][col_count] % modulus != 0) {
      return std::nullopt;
    }
  }

  std::vector<int> solution(col_count, 0);
  for (std::size_t row = 0; row < pivot_columns.size(); ++row) {
    solution[pivot_columns[row]] = augmented[row][col_count] % modulus;
  }
  return solution;
}
}  // namespace

int ensure_even_length(int length) {
  if (length < 2) {
    return 2;
  }
  return length % 2 == 0 ? length : length + 1;
}

std::uint64_t balanced_codeword_capacity(int length) {
  length = ensure_even_length(length);
  return binom(length, length / 2);
}

std::vector<std::uint8_t> top_half_indicator(const std::vector<double>& values) {
  const std::size_t length = values.size();
  if (length % 2 != 0) {
    throw std::invalid_argument("top_half_indicator requires even length");
  }
  std::vector<std::size_t> order(length);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return std::abs(values[a]) < std::abs(values[b]);
  });
  std::vector<std::uint8_t> bits(length, 0);
  for (std::size_t i = length / 2; i < length; ++i) {
    bits[order[i]] = 1;
  }
  return bits;
}

StructuredCodeDesign structured_code_design(Index size, double redundancy_factor, int min_symbol_errors, int min_inner_distance) {
  static std::map<std::tuple<Index, long long, int, int>, StructuredCodeDesign> cache;
  const auto key = std::make_tuple(size, static_cast<long long>(std::llround(redundancy_factor * 1'000'000.0)), min_symbol_errors, min_inner_distance);
  auto cached = cache.find(key);
  if (cached != cache.end()) {
    return cached->second;
  }

  if (size < 1 || redundancy_factor <= 1.0 || min_symbol_errors < 1 || min_inner_distance < 2) {
    throw std::invalid_argument("invalid structured code parameters");
  }

  std::optional<StructuredCodeDesign> best_design;
  std::optional<std::tuple<int, int, int, int>> best_score;
  for (int prime : PRIME_TABLE) {
    int message_symbols = 1;
    long double capacity = prime;
    while (capacity < static_cast<long double>(size)) {
      capacity *= prime;
      ++message_symbols;
    }
    const int outer_symbols = std::max(static_cast<int>(std::ceil(redundancy_factor * message_symbols)), message_symbols + 2 * min_symbol_errors);
    if (prime <= outer_symbols) {
      continue;
    }
    for (int block_length = 8; block_length < 18; block_length += 2) {
      if (balanced_codeword_capacity(block_length) < static_cast<std::uint64_t>(prime)) {
        continue;
      }
      const auto& inner = balanced_inner_code(block_length, prime);
      const int inner_distance = minimum_pairwise_distance(inner);
      if (inner_distance < min_inner_distance) {
        continue;
      }
      StructuredCodeDesign design{prime, message_symbols, outer_symbols, block_length, inner_distance};
      auto score = std::make_tuple(design.length(), -design.inner_min_distance, design.outer_symbols, design.prime);
      if (!best_score.has_value() || score < *best_score) {
        best_score = score;
        best_design = design;
      }
    }
  }
  if (!best_design.has_value()) {
    throw std::invalid_argument("could not construct structured balanced code");
  }
  cache.emplace(key, *best_design);
  return *best_design;
}

int structured_signature_length(Index size, double redundancy_factor, int min_symbol_errors, int min_inner_distance) {
  return structured_code_design(size, redundancy_factor, min_symbol_errors, min_inner_distance).length();
}

StructuredBalancedCodebook::StructuredBalancedCodebook(Index size, StructuredCodeDesign design, double max_decode_fraction)
    : size_(size), design_(design), max_decode_fraction_(max_decode_fraction), inner_codewords_(balanced_inner_code(design.block_length, design.prime)) {
  inner_pm1_codewords_.resize(inner_codewords_.size(), std::vector<int>(static_cast<std::size_t>(design.block_length), -1));
  for (std::size_t row = 0; row < inner_codewords_.size(); ++row) {
    for (int bit = 0; bit < design.block_length; ++bit) {
      inner_pm1_codewords_[row][static_cast<std::size_t>(bit)] = inner_codewords_[row][static_cast<std::size_t>(bit)] != 0 ? 1 : -1;
    }
  }
  evaluation_points_.resize(static_cast<std::size_t>(design.outer_symbols));
  std::iota(evaluation_points_.begin(), evaluation_points_.end(), 1);
  evaluation_powers_.assign(static_cast<std::size_t>(design.message_symbols), std::vector<int>(static_cast<std::size_t>(design.outer_symbols), 1));
  for (int degree = 1; degree < design.message_symbols; ++degree) {
    for (int j = 0; j < design.outer_symbols; ++j) {
      evaluation_powers_[static_cast<std::size_t>(degree)][static_cast<std::size_t>(j)] =
          evaluation_powers_[static_cast<std::size_t>(degree - 1)][static_cast<std::size_t>(j)] * evaluation_points_[static_cast<std::size_t>(j)] % design.prime;
    }
  }
}

StructuredBalancedCodebook StructuredBalancedCodebook::build(Index size, double max_decode_fraction, double redundancy_factor, int min_symbol_errors, int min_inner_distance) {
  return StructuredBalancedCodebook(size, structured_code_design(size, redundancy_factor, min_symbol_errors, min_inner_distance), max_decode_fraction);
}

std::vector<std::uint8_t> StructuredBalancedCodebook::codeword(Index index) const {
  if (index >= size_) {
    throw std::out_of_range("codeword index out of range");
  }
  auto digits = base_digits(index, design_.prime, design_.message_symbols);
  std::vector<std::uint8_t> output(static_cast<std::size_t>(design_.length()), 0);
  for (int outer = 0; outer < design_.outer_symbols; ++outer) {
    int symbol = 0;
    for (int degree = 0; degree < design_.message_symbols; ++degree) {
      symbol = (symbol + digits[static_cast<std::size_t>(degree)] * evaluation_powers_[static_cast<std::size_t>(degree)][static_cast<std::size_t>(outer)]) % design_.prime;
    }
    const auto& block = inner_codewords_[static_cast<std::size_t>(symbol)];
    std::copy(block.begin(), block.end(), output.begin() + outer * design_.block_length);
  }
  return output;
}

std::optional<int> StructuredBalancedCodebook::decode_block(const std::vector<std::uint8_t>& bits, std::size_t start) const {
  int best_index = -1;
  int best_distance = design_.block_length + 1;
  int best_count = 0;
  for (int symbol = 0; symbol < design_.prime; ++symbol) {
    int distance = 0;
    for (int bit = 0; bit < design_.block_length; ++bit) {
      distance += bits[start + static_cast<std::size_t>(bit)] != inner_codewords_[static_cast<std::size_t>(symbol)][static_cast<std::size_t>(bit)] ? 1 : 0;
    }
    if (distance < best_distance) {
      best_distance = distance;
      best_index = symbol;
      best_count = 1;
    } else if (distance == best_distance) {
      ++best_count;
    }
  }
  if (best_count > 1) {
    return std::nullopt;
  }
  const int unique_radius = std::max(0, (design_.inner_min_distance - 1) / 2);
  if (best_distance > unique_radius) {
    return std::nullopt;
  }
  return best_index;
}

std::optional<std::vector<int>> StructuredBalancedCodebook::decode_outer_symbols(const std::vector<std::optional<int>>& symbols) const {
  const int modulus = design_.prime;
  std::vector<std::pair<int, int>> known_positions;
  for (std::size_t position = 0; position < symbols.size(); ++position) {
    if (symbols[position].has_value()) {
      known_positions.emplace_back(static_cast<int>(position + 1), *symbols[position]);
    }
  }
  if (known_positions.size() < static_cast<std::size_t>(design_.message_symbols)) {
    return std::nullopt;
  }
  const int max_errors = std::min(design_.max_symbol_errors(), static_cast<int>((known_positions.size() - design_.message_symbols) / 2));
  for (int error_count = max_errors; error_count >= 0; --error_count) {
    const int unknowns = design_.message_symbols + 2 * error_count;
    if (known_positions.size() < static_cast<std::size_t>(unknowns)) {
      continue;
    }
    std::vector<std::vector<int>> matrix;
    std::vector<int> rhs;
    matrix.reserve(known_positions.size());
    rhs.reserve(known_positions.size());
    for (const auto& [x_value, y_value] : known_positions) {
      std::vector<int> row(static_cast<std::size_t>(unknowns), 0);
      int power = 1;
      for (int degree = 0; degree < error_count; ++degree) {
        row[static_cast<std::size_t>(degree)] = y_value * power % modulus;
        power = power * x_value % modulus;
      }
      power = 1;
      for (int degree = 0; degree < design_.message_symbols + error_count; ++degree) {
        row[static_cast<std::size_t>(error_count + degree)] = (modulus - power) % modulus;
        power = power * x_value % modulus;
      }
      rhs.push_back((modulus - (y_value * mod_pow(x_value, error_count, modulus)) % modulus) % modulus);
      matrix.push_back(std::move(row));
    }
    auto solution = solve_linear_system_mod(std::move(matrix), std::move(rhs), modulus);
    if (!solution.has_value()) {
      continue;
    }
    std::vector<int> error_locator(solution->begin(), solution->begin() + error_count);
    error_locator.push_back(1);
    std::vector<int> numerator(solution->begin() + error_count, solution->end());
    auto [quotient, remainder] = poly_divmod(numerator, error_locator, modulus);
    if (std::any_of(remainder.begin(), remainder.end(), [](int value) { return value != 0; })) {
      continue;
    }
    if (quotient.size() > static_cast<std::size_t>(design_.message_symbols)) {
      continue;
    }
    std::vector<int> message(static_cast<std::size_t>(design_.message_symbols), 0);
    for (std::size_t degree = 0; degree < quotient.size(); ++degree) {
      message[degree] = quotient[degree] % modulus;
    }
    int mismatches = 0;
    for (const auto& [x_value, y_value] : known_positions) {
      if (poly_eval(message, x_value, modulus) != y_value) {
        ++mismatches;
      }
    }
    const int erasures = design_.outer_symbols - static_cast<int>(known_positions.size());
    if (2 * mismatches + erasures > design_.outer_symbols - design_.message_symbols) {
      continue;
    }
    return message;
  }
  return std::nullopt;
}

DecodeResult StructuredBalancedCodebook::decode(const std::vector<std::uint8_t>& bits, std::optional<double> max_distance_fraction) const {
  if (bits.size() != static_cast<std::size_t>(design_.length())) {
    throw std::invalid_argument("invalid bitstring length");
  }
  std::vector<std::optional<int>> decoded_symbols;
  decoded_symbols.reserve(static_cast<std::size_t>(design_.outer_symbols));
  for (int block = 0; block < design_.outer_symbols; ++block) {
    decoded_symbols.push_back(decode_block(bits, static_cast<std::size_t>(block * design_.block_length)));
  }
  auto message = decode_outer_symbols(decoded_symbols);
  if (!message.has_value()) {
    return DecodeResult{std::nullopt, design_.length(), 1.0};
  }
  const Index best_index = digits_to_int(*message, design_.prime);
  if (best_index >= size_) {
    return DecodeResult{std::nullopt, design_.length(), 1.0};
  }
  auto encoded = codeword(best_index);
  int distance = 0;
  for (std::size_t i = 0; i < bits.size(); ++i) {
    distance += bits[i] != encoded[i] ? 1 : 0;
  }
  const double fraction = static_cast<double>(distance) / static_cast<double>(design_.length());
  const double limit_fraction = max_distance_fraction.value_or(max_decode_fraction_);
  const int limit_distance = static_cast<int>(std::floor(limit_fraction * design_.length()));
  if (distance > limit_distance) {
    return DecodeResult{std::nullopt, distance, fraction};
  }
  return DecodeResult{best_index, distance, fraction};
}

}  // namespace fastcs_cpp
