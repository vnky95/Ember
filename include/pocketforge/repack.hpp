#pragma once

#include "pocketforge/gguf.hpp"
#include "pocketforge/mapped_file.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>

namespace pocketforge {

inline constexpr std::size_t q4k_r8_block_bytes = 1216;
inline constexpr std::size_t q5k_r8_block_bytes = 1472;
inline constexpr std::size_t q6k_r8_block_bytes = 1696;

enum class RepackedEncoding : std::uint32_t {
    none = 0,
    q4_k_r8 = 1,
    q5_k_r8 = 2,
    q6_k_r8 = 3,
};

struct RepackedTensor {
    RepackedEncoding encoding = RepackedEncoding::none;
    std::uint64_t cols = 0;
    std::uint64_t rows = 0;
    std::uint64_t padded_rows = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

struct RepackedDirectory {
    std::uint64_t model_file_size = 0;
    std::shared_ptr<const MappedFile> mapped_file;
    std::map<std::string, RepackedTensor> tensors;

    std::span<const std::uint8_t> span(const std::string& name, RepackedTensor& out_info) const;
};

// Repacks all rank-2 Q4_K/Q5_K/Q6_K tensors from `model_path` into an R8 `.pforge` sidecar file.
void repack_model_r8(const std::filesystem::path& model_path, const std::filesystem::path& output_path);

// Opens and validates a `.pforge` R8 sidecar via read-only mmap against `model_directory`.
RepackedDirectory open_repacked_r8(const std::filesystem::path& repacked_path,
                                   const Directory& model_directory);

} // namespace pocketforge
