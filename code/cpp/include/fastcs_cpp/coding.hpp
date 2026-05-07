#pragma once

#include "fastcs_cpp/sparse_signal.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace fastcs_cpp {

struct DecodeResult {
  std::optional<Index> index;
  int distance = 0;
  double distance_fraction = 0.0;
};

int ensure_even_length(int length);
std::uint64_t balanced_codeword_capacity(int length);
std::vector<std::uint8_t> top_half_indicator(const std::vector<double>& values);

struct StructuredCodeDesign {
  int prime = 0;
  int message_symbols = 0;
  int outer_symbols = 0;
  int block_length = 0;
  int inner_min_distance = 0;

  int length() const { return outer_symbols * block_length; }
  int outer_distance() const { return outer_symbols - message_symbols + 1; }
  int max_symbol_errors() const { return std::max(0, (outer_symbols - message_symbols) / 2); }
};

StructuredCodeDesign structured_code_design(Index size, double redundancy_factor = 2.5, int min_symbol_errors = 2, int min_inner_distance = 4);
int structured_signature_length(Index size, double redundancy_factor = 2.5, int min_symbol_errors = 2, int min_inner_distance = 4);

class StructuredBalancedCodebook {
 public:
  StructuredBalancedCodebook(Index size, StructuredCodeDesign design, double max_decode_fraction);

  static StructuredBalancedCodebook build(Index size, double max_decode_fraction, double redundancy_factor, int min_symbol_errors, int min_inner_distance);

  int length() const { return design_.length(); }
  Index size() const { return size_; }
  const StructuredCodeDesign& design() const { return design_; }
  std::vector<std::uint8_t> codeword(Index index) const;
  DecodeResult decode(const std::vector<std::uint8_t>& bits, std::optional<double> max_distance_fraction = std::nullopt) const;

 private:
  Index size_;
  StructuredCodeDesign design_;
  double max_decode_fraction_;
  std::vector<std::vector<std::uint8_t>> inner_codewords_;
  std::vector<std::vector<int>> inner_pm1_codewords_;
  std::vector<int> evaluation_points_;
  std::vector<std::vector<int>> evaluation_powers_;

  std::optional<int> decode_block(const std::vector<std::uint8_t>& bits, std::size_t start) const;
  std::optional<std::vector<int>> decode_outer_symbols(const std::vector<std::optional<int>>& symbols) const;
};

}  // namespace fastcs_cpp
