#pragma once

#include <cstdint>

namespace fastcs_cpp {

constexpr std::uint64_t UINT64_MASK = ~std::uint64_t{0};

std::uint64_t splitmix64(std::uint64_t value);
std::uint64_t hash_uint64(std::uint64_t seed, std::uint64_t index, std::uint64_t stream = 0);
std::uint64_t hash_big_index(std::uint64_t seed, unsigned __int128 index, std::uint64_t stream = 0);
std::uint64_t hash_to_bucket(std::uint64_t seed, std::uint64_t index, std::uint64_t modulo, std::uint64_t stream = 0);
int hash_to_sign(std::uint64_t seed, std::uint64_t index, std::uint64_t stream = 0);
double hash_to_uniform(std::uint64_t seed, std::uint64_t index, std::uint64_t stream = 0);
double hash_to_normal(std::uint64_t seed_a, std::uint64_t seed_b, std::uint64_t index, std::uint64_t stream = 0);

}  // namespace fastcs_cpp
