#include "fastcs_cpp/hash_utils.hpp"

#include <cmath>
#include <limits>

namespace fastcs_cpp {
namespace {
constexpr std::uint64_t SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t SPLITMIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9ULL;
constexpr std::uint64_t SPLITMIX_MULTIPLIER_2 = 0x94D049BB133111EBULL;
constexpr std::uint64_t STREAM_INCREMENT = 0xD6E8FEB86659FD93ULL;
constexpr long double UINT64_DENOMINATOR = 18446744073709551616.0L;
constexpr double PI = 3.141592653589793238462643383279502884;
}  // namespace

std::uint64_t splitmix64(std::uint64_t value) {
  std::uint64_t mixed = value + SPLITMIX_INCREMENT;
  mixed = (mixed ^ (mixed >> 30U)) * SPLITMIX_MULTIPLIER_1;
  mixed = (mixed ^ (mixed >> 27U)) * SPLITMIX_MULTIPLIER_2;
  return mixed ^ (mixed >> 31U);
}

std::uint64_t hash_uint64(std::uint64_t seed, std::uint64_t index, std::uint64_t stream) {
  return splitmix64(seed ^ index ^ (stream * STREAM_INCREMENT));
}

std::uint64_t hash_big_index(std::uint64_t seed, unsigned __int128 index, std::uint64_t stream) {
  std::uint64_t mixed = seed ^ (stream * STREAM_INCREMENT);
  while (true) {
    mixed = splitmix64(mixed ^ static_cast<std::uint64_t>(index));
    index >>= 64U;
    if (index == 0) {
      break;
    }
  }
  return mixed;
}

std::uint64_t hash_to_bucket(std::uint64_t seed, std::uint64_t index, std::uint64_t modulo, std::uint64_t stream) {
  return hash_uint64(seed, index, stream) % modulo;
}

int hash_to_sign(std::uint64_t seed, std::uint64_t index, std::uint64_t stream) {
  return (hash_uint64(seed, index, stream) & 1ULL) == 0ULL ? -1 : 1;
}

double hash_to_uniform(std::uint64_t seed, std::uint64_t index, std::uint64_t stream) {
  const auto hashed = hash_uint64(seed, index, stream);
  return static_cast<double>((static_cast<long double>(hashed) + 0.5L) / UINT64_DENOMINATOR);
}

double hash_to_normal(std::uint64_t seed_a, std::uint64_t seed_b, std::uint64_t index, std::uint64_t stream) {
  const double u1 = hash_to_uniform(seed_a, index, 2ULL * stream);
  const double u2 = hash_to_uniform(seed_b, index, 2ULL * stream + 1ULL);
  const double radius = std::sqrt(-2.0 * std::log(u1));
  const double theta = 2.0 * PI * u2;
  return radius * std::cos(theta);
}

}  // namespace fastcs_cpp
