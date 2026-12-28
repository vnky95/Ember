#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <cstddef>
#include <string>
#include <vector>

namespace pocketforge {

class MappedFile;
struct RepackedDirectory;

enum class Encoding : std::uint32_t {
    f32 = 0,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14
};

struct Tensor {
    Encoding encoding;
    std::vector<std::uint64_t> shape; // GGUF order, contiguous dimension first
    std::uint64_t file_offset;
    std::uint64_t bytes;
};

struct ArrayInfo {
    std::uint32_t element_type;
    std::uint64_t count;
    std::vector<std::int32_t> small_i32; // Retain short arrays such as RoPE sections.
};

struct Directory {
    std::uint64_t file_size = 0;
    std::uint64_t data_start = 0;
    std::uint32_t alignment = 32;
    std::uint32_t metadata_count = 0;
    std::map<std::string, std::uint32_t> integers;
    std::map<std::string, float> floats;
    std::map<std::string, std::string> strings;
    std::map<std::string, ArrayInfo> arrays;
    std::map<std::string, Tensor> tensors;
    std::shared_ptr<const MappedFile> mapped_file;
    std::shared_ptr<const RepackedDirectory> repacked_directory;
    bool layout_validated = false;
};

struct F32ReadProfileEntry {
    std::uint64_t calls = 0, bytes_read = 0;
    std::uint64_t buffer_nanoseconds = 0, open_seek_nanoseconds = 0, read_nanoseconds = 0;
};
using F32ReadProfile = std::map<std::string, F32ReadProfileEntry>;
void start_f32_read_profile() noexcept;
F32ReadProfile stop_f32_read_profile() noexcept;

// Reads the directory and checks stored tensor spans. No weight data is decoded.
Directory read_gguf(const std::filesystem::path& file);

struct GgufVocabulary {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<std::int32_t> types;
};

// Loads only the tokenizer arrays in addition to the normal directory metadata.
Directory read_gguf(const std::filesystem::path& file, GgufVocabulary& vocabulary);
std::vector<float> read_f32_tensor(const std::filesystem::path& path, const Directory& directory,
    const std::string& name, const std::vector<std::uint64_t>& expected_shape);
std::vector<float> read_f32_vector(const std::filesystem::path& path, const Directory& directory,
                                   const std::string& name, std::size_t expected_width);
// Returns a zero-copy span when mapped and 4-byte aligned, or copies into `scratch`.
std::span<const float> read_f32_span(const std::filesystem::path& path, const Directory& directory,
    const std::string& name, const std::vector<std::uint64_t>& expected_shape,
    std::vector<float>& scratch);
const char* encoding_name(Encoding type);

} // namespace pocketforge
