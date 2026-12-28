#include "pocketforge/gguf.hpp"
#include "pocketforge/mapped_file.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace pocketforge {
namespace {
thread_local bool f32_profile_enabled = false;
thread_local F32ReadProfile f32_read_profile{};
}

void start_f32_read_profile() noexcept {
    f32_read_profile.clear();
    f32_profile_enabled = true;
}

F32ReadProfile stop_f32_read_profile() noexcept {
    f32_profile_enabled = false;
    return f32_read_profile;
}

std::vector<float> read_f32_tensor(const std::filesystem::path& path, const Directory& directory,
    const std::string& name, const std::vector<std::uint64_t>& expected_shape) {
    const auto found = directory.tensors.find(name);
    if (found == directory.tensors.end()) throw std::runtime_error("missing tensor " + name);
    const Tensor& tensor = found->second;
    if (tensor.encoding != Encoding::f32 || tensor.shape != expected_shape || expected_shape.empty())
        throw std::runtime_error("unexpected F32 tensor shape or encoding: " + name);
    std::size_t count = 1;
    for (const auto dimension : expected_shape) {
        if (dimension == 0 || dimension > std::vector<float>().max_size() / count)
            throw std::runtime_error("F32 tensor size overflows: " + name);
        count *= static_cast<std::size_t>(dimension);
    }
    const auto bytes = static_cast<std::uint64_t>(count) * sizeof(float);
    if (tensor.bytes != bytes || tensor.file_offset > directory.file_size ||
        bytes > directory.file_size - tensor.file_offset ||
        tensor.file_offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("F32 tensor exceeds its validated file span: " + name);

    const auto buffer_start = f32_profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<float> values(count);
    if (directory.mapped_file) {
        const auto mapped = directory.mapped_file->span(tensor.file_offset, bytes);
        std::memcpy(values.data(), mapped.data(), static_cast<std::size_t>(bytes));
        return values;
    }
    const auto open_start = f32_profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open model to read F32 tensor " + name);
    file.seekg(static_cast<std::streamoff>(tensor.file_offset));
    const auto read_start = f32_profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!file || !file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("cannot read F32 tensor " + name);
    if (f32_profile_enabled) {
        const auto read_end = std::chrono::steady_clock::now();
        const auto elapsed = [](auto start, auto end) {
            return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
        };
        auto& entry = f32_read_profile[name];
        ++entry.calls;
        entry.bytes_read += bytes;
        entry.buffer_nanoseconds += elapsed(buffer_start, open_start);
        entry.open_seek_nanoseconds += elapsed(open_start, read_start);
        entry.read_nanoseconds += elapsed(read_start, read_end);
    }
    return values;
}

std::vector<float> read_f32_vector(const std::filesystem::path& path, const Directory& directory,
    const std::string& name, std::size_t width) {
    return read_f32_tensor(path, directory, name, {width});
}

std::span<const float> read_f32_span(const std::filesystem::path& path, const Directory& directory,
    const std::string& name, const std::vector<std::uint64_t>& expected_shape,
    std::vector<float>& scratch) {
    if (directory.mapped_file) {
        const auto found = directory.tensors.find(name);
        if (found == directory.tensors.end()) throw std::runtime_error("missing tensor " + name);
        const Tensor& tensor = found->second;
        if (tensor.encoding != Encoding::f32 || tensor.shape != expected_shape || expected_shape.empty())
            throw std::runtime_error("unexpected F32 tensor shape or encoding: " + name);
        std::size_t count = 1;
        for (const auto dimension : expected_shape) {
            if (dimension == 0 || dimension > std::vector<float>().max_size() / count)
                throw std::runtime_error("F32 tensor size overflows: " + name);
            count *= static_cast<std::size_t>(dimension);
        }
        const auto bytes = static_cast<std::uint64_t>(count) * sizeof(float);
        if (tensor.bytes != bytes)
            throw std::runtime_error("F32 tensor exceeds its validated file span: " + name);
        const auto mapped = directory.mapped_file->span(tensor.file_offset, bytes);
        if ((reinterpret_cast<std::uintptr_t>(mapped.data()) % alignof(float)) == 0) {
            return {reinterpret_cast<const float*>(mapped.data()), count};
        }
        scratch.resize(count);
        std::memcpy(scratch.data(), mapped.data(), static_cast<std::size_t>(bytes));
        return scratch;
    }
    scratch = read_f32_tensor(path, directory, name, expected_shape);
    return scratch;
}

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
static_assert(std::endian::native == std::endian::little);

constexpr u64 header_limit = 128ULL << 20;
constexpr u64 max_entries = 65536;
constexpr u64 max_array = 4ULL << 20;
constexpr u32 string_type = 8;
constexpr u32 array_type = 9;
constexpr u32 int32_type = 5;

u64 product(u64 a, u64 b) {
    if (b && a > std::numeric_limits<u64>::max() / b)
        throw std::runtime_error("GGUF size overflow");
    return a * b;
}

struct Format {
    const char* name;
    u32 block_size;
    u32 bytes;
};

Format format(Encoding type) {
    switch (type) {
    case Encoding::f32:  return {"F32", 1, 4};
    case Encoding::q5_0: return {"Q5_0", 32, 22};
    case Encoding::q5_1: return {"Q5_1", 32, 24};
    case Encoding::q8_0: return {"Q8_0", 32, 34};
    case Encoding::q4_k: return {"Q4_K", 256, 144};
    case Encoding::q5_k: return {"Q5_K", 256, 176};
    case Encoding::q6_k: return {"Q6_K", 256, 210};
    }
    throw std::runtime_error("unsupported GGML type " + std::to_string(static_cast<u32>(type)));
}

class Header {
    std::ifstream stream;
    u64 length = 0;
    u64 cursor = 0;

    void check(u64 n) const {
        if (n > length - cursor) throw std::runtime_error("truncated GGUF header");
        if (n > header_limit - cursor) throw std::runtime_error("GGUF header exceeds 128 MiB");
    }
    void read(char* out, u64 n) {
        check(n);
        if (!stream.read(out, static_cast<std::streamsize>(n)))
            throw std::runtime_error("cannot read GGUF header");
        cursor += n;
    }

public:
    explicit Header(const std::filesystem::path& path)
        : stream(path, std::ios::binary | std::ios::ate) {
        if (!stream) throw std::runtime_error("cannot open model file");
        const std::streamoff end = stream.tellg();
        if (end < 0 || !stream.seekg(0)) throw std::runtime_error("cannot seek model file");
        length = static_cast<u64>(end);
    }
    u64 size() const { return length; }
    u64 position() const { return cursor; }

    template<class T> T number() {
        T value{};
        read(reinterpret_cast<char*>(&value), sizeof(value));
        return value;
    }
    void skip(u64 n) {
        check(n);
        stream.ignore(static_cast<std::streamsize>(n));
        if (static_cast<u64>(stream.gcount()) != n)
            throw std::runtime_error("truncated GGUF value");
        cursor += n;
    }
    std::string text(u64 limit) {
        const auto n = number<u64>();
        if (n > limit) throw std::runtime_error("GGUF string exceeds size limit");
        check(n);
        std::string value(static_cast<std::size_t>(n), '\0');
        read(value.data(), n);
        return value;
    }
    std::string identifier(u64 limit) {
        auto name = text(limit);
        if (name.empty() || name.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string::npos)
            throw std::runtime_error("invalid or unsupported GGUF identifier");
        return name;
    }
};

u64 width(u32 type) {
    // GGUF scalar IDs 0..12. Strings and arrays have variable length.
    constexpr std::array<unsigned, 13> widths{1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type >= widths.size() || widths[type] == 0)
        throw std::runtime_error("unsupported metadata element type " + std::to_string(type));
    return widths[type];
}

void metadata(Header& h, Directory& d, GgufVocabulary* vocabulary) {
    std::set<std::string> keys;
    for (u32 i = 0; i < d.metadata_count; ++i) {
        const auto key = h.identifier(1024);
        if (!keys.insert(key).second) throw std::runtime_error("duplicate key " + key);
        const auto type = h.number<u32>();
        if (key == "general.alignment" && type != 4)
            throw std::runtime_error("expected uint32 alignment");
        switch (type) {
        case 4: d.integers.emplace(key, h.number<u32>()); break;
        case 6: d.floats.emplace(key, h.number<float>()); break;
        case string_type: d.strings.emplace(key, h.text(1ULL << 20)); break;
        case array_type: {
            ArrayInfo array{h.number<u32>(), h.number<u64>(), {}};
            if (array.count > max_array) throw std::runtime_error("array too large " + key);
            if (vocabulary && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")) {
                if (array.element_type != string_type) throw std::runtime_error("expected strings in " + key);
                auto& items = key == "tokenizer.ggml.tokens" ? vocabulary->tokens : vocabulary->merges;
                if (array.count > 1'000'000) throw std::runtime_error("tokenizer string count exceeds limit");
                items.reserve(static_cast<std::size_t>(array.count));
                for (u64 j = 0; j < array.count; ++j) items.push_back(h.text(1ULL << 16));
            } else if (vocabulary && key == "tokenizer.ggml.token_type") {
                if (array.element_type != int32_type || array.count > 1'000'000)
                    throw std::runtime_error("invalid tokenizer token types");
                vocabulary->types.reserve(static_cast<std::size_t>(array.count));
                for (u64 j = 0; j < array.count; ++j)
                    vocabulary->types.push_back(h.number<std::int32_t>());
            } else if (array.element_type == string_type) {
                // Walk strings without materializing the vocabulary or merge list.
                for (u64 j = 0; j < array.count; ++j) h.skip(h.number<u64>());
            } else if (array.element_type == int32_type && array.count <= 16) {
                for (u64 j = 0; j < array.count; ++j)
                    array.small_i32.push_back(h.number<std::int32_t>());
            } else {
                h.skip(product(width(array.element_type), array.count));
            }
            d.arrays.emplace(key, std::move(array));
            break;
        }
        default: h.skip(width(type));
        }
    }
    if (auto it = d.integers.find("general.alignment"); it != d.integers.end())
        d.alignment = it->second;
    if (!std::has_single_bit(d.alignment) || d.alignment < 8 || d.alignment > 65536)
        throw std::runtime_error("unsupported GGUF alignment");
}

Tensor tensor(Header& h, const std::string& name) {
    const auto rank = h.number<u32>();
    if (!rank || rank > 4) throw std::runtime_error("invalid tensor rank for " + name);
    Tensor t{};
    u64 elements = 1;
    for (u32 j = 0; j < rank; ++j) {
        const auto dim = h.number<u64>();
        if (!dim) throw std::runtime_error("zero dimension in " + name);
        elements = product(elements, dim);
        t.shape.push_back(dim);
    }
    t.encoding = static_cast<Encoding>(h.number<u32>());
    const auto fmt = format(t.encoding);
    if (t.shape.front() % fmt.block_size)
        throw std::runtime_error("incomplete quantization block in " + name);
    t.bytes = product(elements / fmt.block_size, fmt.bytes);
    t.file_offset = h.number<u64>(); // data-relative until the directory ends
    return t;
}
} // namespace

const char* encoding_name(Encoding type) { return format(type).name; }

namespace {
Directory read_directory(const std::filesystem::path& file, GgufVocabulary* vocabulary) {
    Header h(file);
    if (h.number<u32>() != 0x46554747) throw std::runtime_error("invalid GGUF magic");
    if (h.number<u32>() != 3) throw std::runtime_error("expected little-endian GGUF v3");
    const auto tensors = h.number<u64>();
    const auto metadata_count = h.number<u64>();
    if (!tensors || tensors > max_entries || metadata_count > max_entries)
        throw std::runtime_error("unsupported GGUF directory counts");
    Directory d;
    d.file_size = h.size();
    d.metadata_count = static_cast<u32>(metadata_count);
    metadata(h, d, vocabulary);
    for (u64 i = 0; i < tensors; ++i) {
        const auto name = h.identifier(64);
        if (!d.tensors.emplace(name, tensor(h, name)).second)
            throw std::runtime_error("duplicate tensor " + name);
    }

    const u64 alignment = d.alignment;
    d.data_start = (h.position() + alignment - 1) & ~(alignment - 1);
    if (d.data_start > d.file_size) throw std::runtime_error("missing tensor data");
    const u64 capacity = d.file_size - d.data_start;
    std::vector<std::pair<u64,u64>> spans;
    for (auto& [name, t] : d.tensors) {
        if (t.file_offset % alignment) throw std::runtime_error("misaligned tensor " + name);
        if (t.file_offset > capacity || t.bytes > capacity - t.file_offset)
            throw std::runtime_error("out-of-file tensor " + name);
        t.file_offset += d.data_start;
        spans.emplace_back(t.file_offset, t.file_offset + t.bytes);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i-1].second) throw std::runtime_error("overlapping tensor data");
    return d;
}
} // namespace

Directory read_gguf(const std::filesystem::path& file) {
    return read_directory(file, nullptr);
}

Directory read_gguf(const std::filesystem::path& file, GgufVocabulary& vocabulary) {
    GgufVocabulary parsed;
    auto directory = read_directory(file, &parsed);
    vocabulary = std::move(parsed);
    return directory;
}
} // namespace pocketforge
