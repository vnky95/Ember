#include "pocketforge/repack.hpp"

#include "pocketforge/q6k.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pocketforge {
namespace {

constexpr std::array<char, 8> pforge_magic{'P', 'F', 'O', 'R', 'G', 'E', '0', '1'};
constexpr std::uint64_t align_bytes = 64;

inline float half_to_float_repack(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    std::uint32_t exponent = (bits >> 10) & 0x1fu;
    std::uint32_t mantissa = bits & 0x03ffu;
    std::uint32_t result;
    if (exponent == 0) {
        if (mantissa == 0) return std::bit_cast<float>(sign);
        int e = -14;
        while ((mantissa & 0x0400u) == 0) {
            mantissa <<= 1;
            --e;
        }
        mantissa &= 0x03ffu;
        result = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (mantissa << 13);
    } else if (exponent == 0x1fu) {
        result = sign | 0x7f800000u | (mantissa << 13);
    } else {
        result = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    return std::bit_cast<float>(result);
}

inline void get_scale_min_k4_repack(int index, const std::uint8_t* packed,
                                    std::uint8_t& scale, std::uint8_t& minimum) {
    if (index < 4) {
        scale = packed[index] & 0x3f;
        minimum = packed[index + 4] & 0x3f;
    } else {
        scale = (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4);
        minimum = (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4);
    }
}

RepackedEncoding to_repacked_encoding(Encoding enc) {
    switch (enc) {
    case Encoding::q4_k: return RepackedEncoding::q4_k_r8;
    case Encoding::q5_k: return RepackedEncoding::q5_k_r8;
    case Encoding::q6_k: return RepackedEncoding::q6_k_r8;
    default: return RepackedEncoding::none;
    }
}

std::size_t r8_block_bytes(RepackedEncoding enc) {
    switch (enc) {
    case RepackedEncoding::q4_k_r8: return q4k_r8_block_bytes;
    case RepackedEncoding::q5_k_r8: return q5k_r8_block_bytes;
    case RepackedEncoding::q6_k_r8: return q6k_r8_block_bytes;
    default: throw std::invalid_argument("unsupported repacked encoding");
    }
}

std::size_t src_block_bytes(Encoding enc) {
    switch (enc) {
    case Encoding::q4_k: return q4k_block_bytes;
    case Encoding::q5_k: return q5k_block_bytes;
    case Encoding::q6_k: return q6k_block_bytes;
    default: throw std::invalid_argument("unsupported source encoding");
    }
}

// Packs 8 source Q4_K/Q5_K blocks (1 per row) into one contiguous R8 block.
template<bool Q4>
void repack_q45_group(const std::uint8_t* src_rows[8], std::size_t valid_rows,
                      std::size_t blk, std::size_t blocks_per_row, std::uint8_t* dst) {
    constexpr std::size_t SrcBytes = Q4 ? q4k_block_bytes : q5k_block_bytes;
    constexpr std::size_t DstBytes = Q4 ? q4k_r8_block_bytes : q5k_r8_block_bytes;
    constexpr std::size_t NibbleOff = Q4 ? 16 : 48;
    std::memset(dst, 0, DstBytes);
    auto* d_out = reinterpret_cast<float*>(dst);
    auto* dm_out = reinterpret_cast<float*>(dst + 32);
    auto* sc_out = dst + 64;  // [8 groups][8 rows]
    auto* mn_out = dst + 128; // [8 groups][8 rows]
    auto* qs_out = dst + 192; // [4 pairs][8 c][8 rows * 4 B]
    auto* qh_out = dst + 1216; // Q5_K only: [8 c][8 rows * 4 B]

    const std::uint8_t* b[8]{};
    for (std::size_t r = 0; r < valid_rows; ++r)
        b[r] = src_rows[r] + blk * SrcBytes;

    for (std::size_t r = 0; r < valid_rows; ++r) {
        d_out[r] = half_to_float_repack(static_cast<std::uint16_t>(b[r][0] | (b[r][1] << 8)));
        dm_out[r] = -half_to_float_repack(static_cast<std::uint16_t>(b[r][2] | (b[r][3] << 8)));
        for (int g = 0; g < 8; ++g) {
            std::uint8_t s, m;
            get_scale_min_k4_repack(g, b[r] + 4, s, m);
            sc_out[g * 8 + r] = s;
            mn_out[g * 8 + r] = m;
        }
        for (int pair = 0; pair < 4; ++pair) {
            const auto* src_qs = b[r] + NibbleOff + pair * 32;
            for (int c = 0; c < 8; ++c) {
                std::memcpy(qs_out + (pair * 8 + c) * 32 + r * 4, src_qs + c * 4, 4);
            }
        }
        if constexpr (!Q4) {
            const auto* src_qh = b[r] + 16;
            for (int c = 0; c < 8; ++c) {
                std::memcpy(qh_out + c * 32 + r * 4, src_qh + c * 4, 4);
            }
        }
    }
    (void)blocks_per_row;
}

// Packs 8 source Q6_K blocks (1 per row) into one contiguous 1696-byte R8 block.
void repack_q6_group(const std::uint8_t* src_rows[8], std::size_t valid_rows,
                     std::size_t blk, std::uint8_t* dst) {
    std::memset(dst, 0, q6k_r8_block_bytes);
    auto* d_out = reinterpret_cast<float*>(dst);
    auto* sc_out = reinterpret_cast<std::int8_t*>(dst + 32); // [16 groups][8 rows]
    auto* ql_out = dst + 160;                                // [2 halves][2 parts][2 ql_half][4 c][8 rows * 4 B] = 1024 B
    auto* qh_out = dst + 1184;                               // [2 halves][2 parts][4 c][8 rows * 4 B] = 512 B

    for (std::size_t r = 0; r < valid_rows; ++r) {
        const auto* b = src_rows[r] + blk * q6k_block_bytes;
        d_out[r] = half_to_float_repack(static_cast<std::uint16_t>(b[208] | (b[209] << 8)));
        for (int g = 0; g < 16; ++g) {
            sc_out[g * 8 + r] = static_cast<std::int8_t>(b[192 + g]);
        }
        for (int half = 0; half < 2; ++half) {
            const auto* ql_base = b + half * 64;
            const auto* qh_base = b + 128 + half * 32;
            for (int part = 0; part < 2; ++part) {
                for (int c = 0; c < 4; ++c) {
                    const int col = part * 16 + c * 4;
                    const std::size_t qh_idx = ((half * 2 + part) * 4 + c) * 32 + r * 4;
                    std::memcpy(qh_out + qh_idx, qh_base + col, 4);
                    for (int ql_h = 0; ql_h < 2; ++ql_h) {
                        const std::size_t ql_idx = (((half * 2 + part) * 2 + ql_h) * 4 + c) * 32 + r * 4;
                        std::memcpy(ql_out + ql_idx, ql_base + ql_h * 32 + col, 4);
                    }
                }
            }
        }
    }
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) {
    return (v + a - 1) / a * a;
}

} // namespace

std::span<const std::uint8_t> RepackedDirectory::span(const std::string& name, RepackedTensor& out_info) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        out_info = {};
        return {};
    }
    out_info = it->second;
    if (!mapped_file) return {};
    return mapped_file->span(out_info.offset, out_info.bytes);
}

void repack_model_r8(const std::filesystem::path& model_path, const std::filesystem::path& output_path) {
    auto dir = read_gguf(model_path);
    dir.mapped_file = MappedFile::open(model_path);
    if (!dir.mapped_file) throw std::runtime_error("repack_model_r8 requires MappedFile support");

    struct Entry {
        std::string name;
        const Tensor* src;
        RepackedTensor dst;
    };
    std::vector<Entry> entries;
    for (const auto& [name, tensor] : dir.tensors) {
        if (tensor.shape.size() != 2 || (tensor.shape[0] % q6k_block_values) != 0) continue;
        const auto renc = to_repacked_encoding(tensor.encoding);
        if (renc == RepackedEncoding::none) continue;
        RepackedTensor rt{};
        rt.encoding = renc;
        rt.cols = tensor.shape[0];
        rt.rows = tensor.shape[1];
        rt.padded_rows = align_up(rt.rows, 8);
        const std::uint64_t blocks_per_row = rt.cols / q6k_block_values;
        rt.bytes = (rt.padded_rows / 8) * blocks_per_row * r8_block_bytes(renc);
        entries.push_back({name, &tensor, rt});
    }

    std::uint64_t header_bytes = 8 + 8 + 4 + 4;
    for (const auto& e : entries) {
        header_bytes += 4 + e.name.size() + 4 + 8 * 5;
    }
    std::uint64_t cursor = align_up(header_bytes, align_bytes);
    for (auto& e : entries) {
        e.dst.offset = cursor;
        cursor = align_up(cursor + e.dst.bytes, align_bytes);
    }

    std::filesystem::create_directories(output_path.parent_path());
    const auto temp_path = std::filesystem::path(output_path).concat(".tmp");
    std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open repacked output file");

    const auto write_u32 = [&](std::uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    const auto write_u64 = [&](std::uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };

    out.write(pforge_magic.data(), pforge_magic.size());
    write_u64(dir.file_size);
    write_u32(static_cast<std::uint32_t>(entries.size()));
    write_u32(0);
    for (const auto& e : entries) {
        write_u32(static_cast<std::uint32_t>(e.name.size()));
        out.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
        write_u32(static_cast<std::uint32_t>(e.dst.encoding));
        write_u64(e.dst.cols);
        write_u64(e.dst.rows);
        write_u64(e.dst.padded_rows);
        write_u64(e.dst.offset);
        write_u64(e.dst.bytes);
    }

    std::vector<char> pad(align_bytes, '\0');
    std::uint64_t written = header_bytes;
    std::vector<std::uint8_t> block_buf;
    for (const auto& e : entries) {
        if (e.dst.offset > written) {
            out.write(pad.data(), static_cast<std::streamsize>(e.dst.offset - written));
            written = e.dst.offset;
        }
        const auto src_span = dir.mapped_file->span(e.src->file_offset, e.src->bytes);
        const std::size_t blocks_per_row = static_cast<std::size_t>(e.dst.cols / q6k_block_values);
        const std::size_t row_bytes = blocks_per_row * src_block_bytes(e.src->encoding);
        const std::size_t dst_blk_bytes = r8_block_bytes(e.dst.encoding);
        block_buf.resize(blocks_per_row * dst_blk_bytes);
        for (std::uint64_t r0 = 0; r0 < e.dst.rows; r0 += 8) {
            const std::size_t valid = static_cast<std::size_t>(std::min<std::uint64_t>(8, e.dst.rows - r0));
            const std::uint8_t* src_rows[8]{};
            for (std::size_t r = 0; r < valid; ++r)
                src_rows[r] = src_span.data() + (r0 + r) * row_bytes;
            for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
                auto* dst = block_buf.data() + blk * dst_blk_bytes;
                if (e.dst.encoding == RepackedEncoding::q4_k_r8)
                    repack_q45_group<true>(src_rows, valid, blk, blocks_per_row, dst);
                else if (e.dst.encoding == RepackedEncoding::q5_k_r8)
                    repack_q45_group<false>(src_rows, valid, blk, blocks_per_row, dst);
                else
                    repack_q6_group(src_rows, valid, blk, dst);
            }
            out.write(reinterpret_cast<const char*>(block_buf.data()), static_cast<std::streamsize>(block_buf.size()));
            written += block_buf.size();
        }
    }
    if (!out) throw std::runtime_error("failed while writing repacked file");
    out.close();
    std::filesystem::rename(temp_path, output_path);
}

RepackedDirectory open_repacked_r8(const std::filesystem::path& repacked_path,
                                   const Directory& model_directory) {
    RepackedDirectory result;
    result.mapped_file = MappedFile::open(repacked_path);
    if (!result.mapped_file) throw std::runtime_error("cannot map repacked file");
    const auto size = result.mapped_file->size();
    if (size < 24) throw std::runtime_error("truncated repacked file");
    const auto header = result.mapped_file->span(0, size);
    const std::uint8_t* p = header.data();
    const std::uint8_t* end = p + size;
    if (std::memcmp(p, pforge_magic.data(), pforge_magic.size()) != 0)
        throw std::runtime_error("invalid .pforge repacked file magic");
    p += 8;
    const auto read_u32 = [&]() -> std::uint32_t {
        if (end - p < 4) throw std::runtime_error("truncated repacked header");
        std::uint32_t v;
        std::memcpy(&v, p, 4);
        p += 4;
        return v;
    };
    const auto read_u64 = [&]() -> std::uint64_t {
        if (end - p < 8) throw std::runtime_error("truncated repacked header");
        std::uint64_t v;
        std::memcpy(&v, p, 8);
        p += 8;
        return v;
    };
    result.model_file_size = read_u64();
    if (result.model_file_size != model_directory.file_size)
        throw std::runtime_error("repacked file does not match model file size");
    const auto count = read_u32();
    (void)read_u32();
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto name_len = read_u32();
        if (name_len == 0 || name_len > 1024 || static_cast<std::size_t>(end - p) < name_len)
            throw std::runtime_error("invalid tensor name in repacked file");
        std::string name(reinterpret_cast<const char*>(p), name_len);
        p += name_len;
        RepackedTensor rt{};
        rt.encoding = static_cast<RepackedEncoding>(read_u32());
        rt.cols = read_u64();
        rt.rows = read_u64();
        rt.padded_rows = read_u64();
        rt.offset = read_u64();
        rt.bytes = read_u64();
        if (rt.offset > size || rt.bytes > size - rt.offset)
            throw std::runtime_error("repacked tensor exceeds file bounds: " + name);
        const auto it = model_directory.tensors.find(name);
        if (it == model_directory.tensors.end() || it->second.shape.size() != 2 ||
            it->second.shape[0] != rt.cols || it->second.shape[1] != rt.rows ||
            to_repacked_encoding(it->second.encoding) != rt.encoding)
            throw std::runtime_error("repacked tensor mismatches GGUF model: " + name);
        result.tensors.emplace(std::move(name), rt);
    }
    return result;
}

} // namespace pocketforge
