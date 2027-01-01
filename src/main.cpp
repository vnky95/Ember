#include "pocketforge/version.hpp"
#include "pocketforge/cpu_features.hpp"
#include "pocketforge/dense.hpp"
#include "pocketforge/q6k.hpp"
#include "pocketforge/repack.hpp"
#include "pocketforge/qwen35.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "pocketforge/qwen35_ffn.hpp"
#include "pocketforge/qwen35_attention.hpp"
#include "pocketforge/qwen35_deltanet.hpp"
#include "pocketforge/qwen35_decoder.hpp"
#include "pocketforge/decoder_engine.hpp"
#include "pocketforge/qwen35_tokenizer.hpp"
#include "pocketforge/generation.hpp"
#include "pocketforge/chat_cli.hpp"

namespace {
using namespace pocketforge;

static_assert(std::atomic_bool::is_always_lock_free);
std::atomic_bool cancel_requested{false};

#ifndef _WIN32
void request_cancel(int) { cancel_requested = 1; }
#endif

#ifdef _WIN32
BOOL WINAPI handle_console_control(DWORD signal) {
    if (signal == CTRL_C_EVENT || signal == CTRL_BREAK_EVENT) {
        cancel_requested = 1;
        return TRUE;
    }
    return FALSE;
}

int uninstall_installed_copy() {
    const auto local = _wgetenv(L"LOCALAPPDATA");
    if (!local || !*local) {
        std::cerr << "Cannot locate the per-user Ember installation.\n";
        return 1;
    }
    const auto directory = std::filesystem::path(local) / L"Programs" / L"Ember";
    wchar_t executable[32768];
    const auto executable_size = GetModuleFileNameW(nullptr, executable, 32768);
    std::error_code error;
    if (!executable_size || executable_size >= 32768 ||
        !std::filesystem::equivalent(executable, directory / L"ember.exe", error) ||
        !std::filesystem::is_regular_file(directory / L"Uninstall-Ember.ps1", error)) {
        std::cerr << "This Ember copy is not installed in your user Programs folder.\n"
                     "Install Ember with the PowerShell installer before using ember uninstall.\n";
        return 1;
    }

    wchar_t system[MAX_PATH];
    const auto system_size = GetSystemDirectoryW(system, MAX_PATH);
    if (!system_size || system_size >= MAX_PATH) {
        std::cerr << "Cannot locate Windows PowerShell.\n";
        return 1;
    }
    const auto shell = std::filesystem::path(system) / L"WindowsPowerShell" / L"v1.0" / L"powershell.exe";
    wchar_t temporary_directory[MAX_PATH];
    const auto temporary_size = GetTempPathW(MAX_PATH, temporary_directory);
    if (!temporary_size || temporary_size >= MAX_PATH) {
        std::cerr << "Cannot locate the Windows temporary directory.\n";
        return 1;
    }
    auto command = L"\"" + shell.wstring() + L"\" -NoLogo -NoProfile -ExecutionPolicy Bypass -File \"" +
        (directory / L"Uninstall-Ember.ps1").wstring() + L"\" -WaitForEmber " +
        std::to_wstring(GetCurrentProcessId());
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(shell.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_NEW_CONSOLE, nullptr, temporary_directory, &startup, &child)) {
        std::cerr << "Could not start the Ember uninstaller. Windows error " << GetLastError() << ".\n";
        return 1;
    }
    CloseHandle(child.hThread);
    CloseHandle(child.hProcess);
    std::cout << "The Ember uninstaller will finish after this command exits.\n";
    return 0;
}
#endif

class Utf8Output {
public:
    void append(std::string_view bytes) {
        pending_.append(bytes);
        std::string ready;
        std::size_t i = 0;
        while (i < pending_.size()) {
            const auto lead = static_cast<unsigned char>(pending_[i]);
            unsigned count = 0;
            if (lead <= 0x7f) count = 1;
            else if (lead >= 0xc2 && lead <= 0xdf) count = 2;
            else if (lead >= 0xe0 && lead <= 0xef) count = 3;
            else if (lead >= 0xf0 && lead <= 0xf4) count = 4;
            else { ready += "\xef\xbf\xbd"; ++i; continue; }
            if (pending_.size() - i < count) break;
            bool valid = true;
            for (unsigned j = 1; j < count; ++j)
                if ((static_cast<unsigned char>(pending_[i + j]) & 0xc0) != 0x80) valid = false;
            if (count >= 3) {
                const auto second = static_cast<unsigned char>(pending_[i + 1]);
                if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
                    (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) valid = false;
            }
            if (!valid) { ready += "\xef\xbf\xbd"; ++i; continue; }
            ready.append(pending_, i, count);
            i += count;
        }
        pending_.erase(0, i);
        if (!ready.empty()) {
            std::cout.write(ready.data(), static_cast<std::streamsize>(ready.size()));
            std::cout.flush();
        }
    }

    void finish() {
        if (!pending_.empty()) {
            std::cout << "\xef\xbf\xbd";
            pending_.clear();
        }
        std::cout << '\n';
        std::cout.flush();
    }

private:
    std::string pending_;
};

void inspect(const std::filesystem::path& path, bool list) {
    const auto d = read_gguf(path);
    std::map<Encoding, std::size_t> counts;
    std::uint64_t bytes = 0, elements = 0;
    for (const auto& [name, t] : d.tensors) {
        ++counts[t.encoding];
        bytes += t.bytes;
        std::uint64_t size = 1;
        for (auto dim : t.shape) size *= dim;
        elements += size;
    }
    std::cout << "GGUF v3 | file " << d.file_size << " bytes | alignment " << d.alignment
              << " | data at " << d.data_start << '\n'
              << d.metadata_count << " metadata entries | " << d.tensors.size()
              << " tensors | " << elements << " elements | " << bytes << " tensor bytes\n";
    for (auto [type, count] : counts)
        std::cout << encoding_name(type) << ": " << count << '\n';
    if (list) {
        std::cout << "name\ttype\tshape (GGUF order)\tabsolute offset\tbytes\n";
        for (const auto& [name, t] : d.tensors) {
            std::cout << name << '\t' << encoding_name(t.encoding) << '\t';
            for (std::size_t i = 0; i < t.shape.size(); ++i)
                std::cout << (i ? "x" : "") << t.shape[i];
            std::cout << '\t' << t.file_offset << '\t' << t.bytes << '\n';
        }
    }

    const auto arch_it = d.strings.find("general.architecture");
    const std::string arch = (arch_it == d.strings.end()) ? std::string{} : arch_it->second;
    if (arch == "qwen2") {
        const auto cfg = Qwen2Layout::parse_and_validate(d);
        std::cout << "Qwen2 layout matched | " << cfg.layers << " attention layers"
                  << " | heads " << cfg.n_head << " (kv " << cfg.n_head_kv << ", head_dim " << cfg.head_dim << ")\n"
                  << "Hidden " << cfg.hidden << " | FFN " << cfg.intermediate
                  << " | declared context " << cfg.context_length << '\n'
                  << "Qwen2 byte BPE | " << cfg.vocabulary << " tokens | "
                  << d.arrays.at("tokenizer.ggml.merges").count << " merges | EOS "
                  << d.integers.at("tokenizer.ggml.eos_token_id") << " | chat template "
                  << (d.strings.contains("tokenizer.chat_template") ? "present" : "absent") << '\n'
                  << (cfg.tied_embeddings ? "Tied token embedding and output head" : "Separate output head")
                  << " | inspection only\n";
        return;
    }

    const auto cfg = Qwen35Config::from_directory(d);
    const auto full = cfg.layers / cfg.interval;
    std::cout << "Qwen3.5 text layout matched | " << cfg.layers - full
              << " recurrent + " << full << " full attention layers\n"
              << "Hidden " << cfg.hidden << " | FFN " << cfg.intermediate
              << " | declared context " << cfg.context_length << '\n'
              << "Qwen35 byte BPE | " << cfg.vocabulary << " tokens | "
              << d.arrays.at("tokenizer.ggml.merges").count << " merges | EOS "
              << d.integers.at("tokenizer.ggml.eos_token_id") << " | chat template "
              << (d.strings.contains("tokenizer.chat_template") ? "present" : "absent") << '\n'
              << (cfg.has_output_weight ? "Separate token embedding and output head"
                                        : "Shared token embedding and output head")
              << " | inspection only\n";
}

void embedding(const std::filesystem::path& path, std::string_view id_text, bool show_values) {
    std::uint32_t token_id{};
    const auto [end, error] = std::from_chars(id_text.data(), id_text.data() + id_text.size(), token_id);
    if (error != std::errc{} || end != id_text.data() + id_text.size())
        throw std::runtime_error("token ID must be an unsigned decimal integer");
    const auto directory = read_gguf(path);
    Qwen35Layout::validate(directory);
    const auto values = read_qwen35_embedding(path, directory, token_id);
    double squared_norm = 0.0;
    float max_abs = 0.0f;
    for (float value : values) {
        if (!std::isfinite(value)) throw std::runtime_error("decoded embedding contains a non-finite value");
        squared_norm += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(value));
    }
    const auto emb_enc = directory.tensors.at("token_embd.weight").encoding;
    std::cout << "Qwen3.5 " << encoding_name(emb_enc) << " embedding | token " << token_id << " | " << values.size()
              << " values | L2 " << std::sqrt(squared_norm) << " | max abs " << max_abs << '\n';
    if (show_values) {
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < values.size(); ++i)
            std::cout << (i ? " " : "") << values[i] << (i + 1 == values.size() ? '\n' : ' ');
    } else {
        std::cout << "First 8:";
        for (std::size_t i = 0; i < 8; ++i) std::cout << ' ' << values[i];
        std::cout << "\nLast 8:";
        for (std::size_t i = values.size() - 8; i < values.size(); ++i) std::cout << ' ' << values[i];
        std::cout << '\n';
    }
}

void tensor_row(const std::filesystem::path& path, const std::string& tensor_name,
                std::string_view row_text, bool show_values) {
    std::uint64_t row_id{};
    const auto [end, error] = std::from_chars(row_text.data(), row_text.data() + row_text.size(), row_id);
    if (error != std::errc{} || end != row_text.data() + row_text.size())
        throw std::runtime_error("row index must be an unsigned decimal integer");
    const auto directory = read_gguf(path);
    Qwen35Layout::validate(directory);
    const auto values = read_quantized_tensor_row(path, directory, tensor_name, row_id);
    double squared_norm = 0.0;
    float max_abs = 0.0f;
    for (float value : values) {
        if (!std::isfinite(value)) throw std::runtime_error("decoded tensor row contains a non-finite value");
        squared_norm += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(value));
    }
    std::cout << encoding_name(directory.tensors.at(tensor_name).encoding) << " row | "
              << tensor_name << " | row " << row_id << " | " << values.size()
              << " values | L2 " << std::sqrt(squared_norm) << " | max abs " << max_abs << '\n';
    if (show_values) {
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < values.size(); ++i)
            std::cout << values[i] << (i + 1 == values.size() ? '\n' : ' ');
    } else {
        std::cout << "First 8:";
        for (std::size_t i = 0; i < std::min<std::size_t>(8, values.size()); ++i) std::cout << ' ' << values[i];
        std::cout << "\nLast 8:";
        for (std::size_t i = values.size() - std::min<std::size_t>(8, values.size()); i < values.size(); ++i)
            std::cout << ' ' << values[i];
        std::cout << '\n';
    }
}

std::vector<float> projection_input(std::size_t width) {
    std::vector<float> input(width);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = (static_cast<int>(i % 23) - 11) * (0.125f / 11.0f);
    return input;
}

void benchmark_matvec(const std::filesystem::path& path, const std::string& name, Encoding format) {
    if (!matvec_avx2_available())
        throw std::runtime_error("AVX2 comparison unavailable on this build or CPU");
    const auto directory = read_gguf(path);
    Qwen35Layout::validate(directory);
    const auto it = directory.tensors.find(name);
    if (it == directory.tensors.end() || it->second.encoding != format ||
        it->second.shape.size() != 2)
        throw std::invalid_argument(std::string("expected a matrix of type ") + encoding_name(format));
    const auto project = format == Encoding::q4_k ? q4k_matvec :
                         format == Encoding::q5_k ? q5k_matvec : q6k_matvec;
    // The validated layout bounds the matrix dimensions and read length.
    const auto& t = it->second;
    std::vector<std::uint8_t> weights(t.bytes);
    std::ifstream file(path, std::ios::binary);
    if (!file.seekg(static_cast<std::streamoff>(t.file_offset)) ||
        !file.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(weights.size())))
        throw std::runtime_error("cannot read benchmark tensor");
    const auto input = projection_input(t.shape[0]);
    std::vector<float> reference(t.shape[1]), candidate(t.shape[1]);
    const auto measure = [&](MatvecKernel kernel, std::vector<float>& output) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto used = project(weights, input, output, kernel);
        const auto elapsed = Clock::now() - start;
        if (used != kernel) throw std::runtime_error("benchmark kernel unavailable");
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };
    const auto check = [&] {
        for (std::size_t i = 0; i < reference.size(); ++i) {
            if (!std::isfinite(reference[i]) ||
                std::bit_cast<std::uint32_t>(reference[i]) != std::bit_cast<std::uint32_t>(candidate[i]))
                throw std::runtime_error("non-finite or different matvec result at row " + std::to_string(i));
        }
    };
    std::cout << name << " | " << input.size() << " columns | " << reference.size()
              << " rows | single thread, OS placement\n";
    measure(MatvecKernel::scalar, reference);
    measure(MatvecKernel::avx2, candidate);
    check();
    std::array<double, 6> scalar{}, avx2{};
    for (std::size_t i = 0; i < scalar.size(); ++i) {
        if (cancel_requested) throw std::runtime_error("benchmark cancelled");
        if (i % 2 == 0) {
            scalar[i] = measure(MatvecKernel::scalar, reference);
            avx2[i] = measure(MatvecKernel::avx2, candidate);
        } else {
            avx2[i] = measure(MatvecKernel::avx2, candidate);
            scalar[i] = measure(MatvecKernel::scalar, reference);
        }
        check();
        std::cout << (i % 2 ? "BA" : "AB") << " | scalar_ms " << scalar[i]
                  << " | avx2_ms " << avx2[i] << '\n';
    }
    const auto median = [](auto samples) {
        std::ranges::sort(samples);
        const auto mid = samples.size() / 2;
        return (samples[mid - 1] + samples[mid]) / 2;
    };
    const double a = median(scalar), b = median(avx2);
    std::cout << "All rows bitwise equal | median scalar_ms " << a
              << " | median avx2_ms " << b << " | ratio " << a / b << "x\n";
}

struct ProcessorSet { BYTE efficiency = 0; std::vector<DWORD_PTR> masks; };

#ifdef _WIN32
std::vector<ProcessorSet> discover_processor_sets() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0)
        throw std::runtime_error("cannot query Windows processor topology");
    std::vector<std::byte> storage(bytes);
    auto* first = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(storage.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &bytes))
        throw std::runtime_error("cannot read Windows processor topology");
    std::vector<ProcessorSet> sets;
    for (DWORD offset = 0; offset < bytes;) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(storage.data() + offset);
        const DWORD minimum = static_cast<DWORD>(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) +
                                                   offsetof(PROCESSOR_RELATIONSHIP, GroupMask));
        if (info->Size < minimum || offset + info->Size > bytes)
            throw std::runtime_error("invalid Windows processor topology record size " +
                std::to_string(info->Size) + " at " + std::to_string(offset) + " of " + std::to_string(bytes));
        if (info->Relationship == RelationProcessorCore) {
            const auto& core = info->Processor;
            for (WORD g = 0; g < core.GroupCount; ++g) {
                auto it = std::ranges::find_if(sets, [&](const auto& set) { return set.efficiency == core.EfficiencyClass; });
                if (it == sets.end()) { sets.push_back({core.EfficiencyClass, {}}); it = std::prev(sets.end()); }
                it->masks.push_back(core.GroupMask[g].Mask);
            }
        }
        offset += info->Size;
    }
    if (sets.size() < 2) throw std::runtime_error("Windows did not report heterogeneous processor classes");
    std::ranges::sort(sets, {}, &ProcessorSet::efficiency);
    return sets;
}
#endif

void benchmark_parallel_matvec(const std::filesystem::path& path, const std::string& name, Encoding format, char placement = 'o') {
    const auto directory = read_gguf(path);
    Qwen35Layout::validate(directory);
    const auto it = directory.tensors.find(name);
    if (it == directory.tensors.end() || it->second.encoding != format || it->second.shape.size() != 2)
        throw std::invalid_argument(std::string("expected a rank-2 ") + encoding_name(format) + " tensor");
    const auto& tensor = it->second;
    std::vector<std::uint8_t> weights(static_cast<std::size_t>(tensor.bytes));
    std::ifstream file(path, std::ios::binary);
    if (!file || !file.seekg(static_cast<std::streamoff>(tensor.file_offset)) ||
        !file.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(weights.size())))
        throw std::runtime_error("cannot read Q5_K benchmark tensor");
    const auto input = projection_input(static_cast<std::size_t>(tensor.shape[0]));
    std::vector<float> reference(static_cast<std::size_t>(tensor.shape[1]));
    const auto project = [&](std::span<const std::uint8_t> matrix, std::span<float> output) {
        if (format == Encoding::q4_k) return q4k_matvec(matrix, input, output, MatvecKernel::avx2);
        if (format == Encoding::q5_k) return q5k_matvec(matrix, input, output, MatvecKernel::avx2);
        return q6k_matvec(matrix, input, output, MatvecKernel::avx2);
    };
    if (format == Encoding::q4_k) q4k_matvec(weights, input, reference, MatvecKernel::scalar);
    else if (format == Encoding::q5_k) q5k_matvec(weights, input, reference, MatvecKernel::scalar);
    else q6k_matvec(weights, input, reference, MatvecKernel::scalar);
    std::vector<ProcessorSet> processor_sets;
#ifdef _WIN32
    if (placement != 'o') processor_sets = discover_processor_sets();
#else
    if (placement != 'o') throw std::runtime_error("core-class placement benchmark requires Windows");
#endif
    const auto parallel = [&](std::size_t workers, std::vector<float>& output) {
        std::vector<std::thread> threads;
        std::atomic_bool affinity_ok = true;
        const std::size_t rows_per_worker = (output.size() + workers - 1) / workers;
        for (std::size_t worker = 0; worker < workers; ++worker) {
            const std::size_t first = worker * rows_per_worker;
            const std::size_t count = std::min(rows_per_worker, output.size() - std::min(first, output.size()));
            if (count == 0) break;
            const std::size_t block_bytes = format == Encoding::q4_k ? q4k_block_bytes :
                format == Encoding::q5_k ? q5k_block_bytes : q6k_block_bytes;
            const std::size_t row_bytes = input.size() / q6k_block_values * block_bytes;
#ifdef _WIN32
            DWORD_PTR affinity = 0;
            if (placement != 'o') {
                const auto& selected = processor_sets[placement == 'p' ? processor_sets.size() - 1 : 0];
                affinity = selected.masks[worker % selected.masks.size()];
            }
#endif
            threads.emplace_back([&, first, count, row_bytes
#ifdef _WIN32
                                  , affinity
#endif
                                  ] {
#ifdef _WIN32
                if (placement != 'o' && SetThreadAffinityMask(GetCurrentThread(), affinity) == 0)
                    affinity_ok = false;
#endif
                project(std::span<const std::uint8_t>(weights).subspan(first * row_bytes, count * row_bytes),
                        std::span<float>(output).subspan(first, count));
            });
        }
        for (auto& thread : threads) thread.join();
        if (!affinity_ok) throw std::runtime_error("SetThreadAffinityMask failed");
    };
    const auto equal = [&](const std::vector<float>& candidate) {
        for (std::size_t i = 0; i < reference.size(); ++i)
            if (!std::isfinite(candidate[i]) || std::bit_cast<std::uint32_t>(candidate[i]) !=
                std::bit_cast<std::uint32_t>(reference[i])) return false;
        return true;
    };
    const auto measure = [&](std::size_t workers) {
        std::vector<float> output(reference.size());
        const auto start = std::chrono::steady_clock::now();
        parallel(workers, output);
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (!equal(output)) throw std::runtime_error("parallel Q5_K output differs from scalar");
        return elapsed;
    };
    const auto measure_launch = [&](std::size_t workers) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::future<void>> jobs;
        for (std::size_t i = 0; i < workers; ++i)
            jobs.push_back(std::async(std::launch::async, [] {}));
        for (auto& job : jobs) job.get();
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    };
    const std::array<std::size_t, 5> counts{1, 2, 4, 8, 12};
    std::cout << name << " | " << encoding_name(format) << " AVX2 rows | placement " << placement
              << " | all outputs bitwise checked against scalar\n";
    for (const auto workers : counts) {
        measure(workers);
        std::array<double, 5> samples{};
        for (std::size_t run = 0; run < samples.size(); ++run) samples[run] = measure(workers);
        std::ranges::sort(samples);
        std::array<double, 5> launch_samples{};
        for (auto& sample : launch_samples) sample = measure_launch(workers);
        std::ranges::sort(launch_samples);
        std::cout << workers << " workers | median_ms " << samples[2] << " | launch_join_ms " << launch_samples[2]
                  << " | min_ms " << samples[0] << " | max_ms " << samples[4] << '\n';
    }
}

#ifdef _WIN32
void benchmark_mapped_q5k(const std::filesystem::path& path, const std::string& name) {
    if (!matvec_avx2_available())
        throw std::runtime_error("AVX2 comparison unavailable on this build or CPU");
    const auto directory = read_gguf(path);
    Qwen35Layout::validate(directory);
    const auto it = directory.tensors.find(name);
    if (it == directory.tensors.end() || it->second.encoding != Encoding::q5_k || it->second.shape.size() != 2)
        throw std::invalid_argument("expected a rank-2 Q5_K tensor");
    const auto& tensor = it->second;
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open model for mapping");
    HANDLE mapping = nullptr;
    void* view = nullptr;
    try {
        LARGE_INTEGER file_size{};
        if (!GetFileSizeEx(file, &file_size) || file_size.QuadPart < 0 ||
            tensor.file_offset > static_cast<std::uint64_t>(file_size.QuadPart) ||
            tensor.bytes > static_cast<std::uint64_t>(file_size.QuadPart) - tensor.file_offset)
            throw std::runtime_error("mapped tensor exceeds the model file");
        SYSTEM_INFO system_info{};
        GetSystemInfo(&system_info);
        const auto granularity = static_cast<std::uint64_t>(system_info.dwAllocationGranularity);
        const auto aligned_offset = tensor.file_offset / granularity * granularity;
        const auto delta = tensor.file_offset - aligned_offset;
        if (delta > std::numeric_limits<std::uint64_t>::max() - tensor.bytes)
            throw std::runtime_error("mapped tensor span overflows");
        const auto mapped_bytes = delta + tensor.bytes;
        using Clock = std::chrono::steady_clock;
        const auto map_start = Clock::now();
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) throw std::runtime_error("CreateFileMappingW failed");
        view = MapViewOfFile(mapping, FILE_MAP_READ,
            static_cast<DWORD>(aligned_offset >> 32), static_cast<DWORD>(aligned_offset),
            static_cast<SIZE_T>(mapped_bytes));
        if (!view) throw std::runtime_error("MapViewOfFile failed");
        const auto map_ms = std::chrono::duration<double, std::milli>(Clock::now() - map_start).count();
        const auto* mapped = static_cast<const std::uint8_t*>(view) + static_cast<std::size_t>(delta);

        std::vector<std::uint8_t> buffered(static_cast<std::size_t>(tensor.bytes));
        std::ifstream stream(path, std::ios::binary);
        if (!stream.seekg(static_cast<std::streamoff>(tensor.file_offset)) ||
            !stream.read(reinterpret_cast<char*>(buffered.data()), static_cast<std::streamsize>(buffered.size())))
            throw std::runtime_error("cannot read benchmark tensor");
        const auto input = projection_input(static_cast<std::size_t>(tensor.shape[0]));
        std::vector<float> mapped_output(static_cast<std::size_t>(tensor.shape[1]));
        std::vector<float> buffered_output(mapped_output.size());
        const auto project = [&](const std::uint8_t* weights, std::vector<float>& output) {
            return q5k_matvec({weights, static_cast<std::size_t>(tensor.bytes)}, input, output, MatvecKernel::avx2);
        };
        const auto first_start = Clock::now();
        project(mapped, mapped_output);
        const auto first_ms = std::chrono::duration<double, std::milli>(Clock::now() - first_start).count();
        project(buffered.data(), buffered_output);
        for (std::size_t i = 0; i < mapped_output.size(); ++i)
            if (!std::isfinite(mapped_output[i]) || std::bit_cast<std::uint32_t>(mapped_output[i]) !=
                std::bit_cast<std::uint32_t>(buffered_output[i]))
                throw std::runtime_error("mapped and buffered Q5_K outputs differ at row " + std::to_string(i));

        std::array<double, 6> map_times{}, buffer_times{};
        for (std::size_t i = 0; i < map_times.size(); ++i) {
            const auto measure = [&](const std::uint8_t* weights, std::vector<float>& output) {
                const auto start = Clock::now();
                project(weights, output);
                return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            };
            if (i % 2 == 0) {
                map_times[i] = measure(mapped, mapped_output);
                buffer_times[i] = measure(buffered.data(), buffered_output);
            } else {
                buffer_times[i] = measure(buffered.data(), buffered_output);
                map_times[i] = measure(mapped, mapped_output);
            }
        }
        const auto median = [](auto values) {
            std::ranges::sort(values);
            return (values[2] + values[3]) / 2;
        };
        std::cout << name << " | mapped_bytes " << tensor.bytes << " | map_setup_ms " << map_ms
                  << " | first_mapped_projection_ms " << first_ms << "\n"
                  << "mapped_repeated_median_ms " << median(map_times)
                  << " | buffered_repeated_median_ms " << median(buffer_times)
                  << " | speed_ratio " << median(buffer_times) / median(map_times) << "x"
                  << " | all_rows_bitwise_equal\n";
        UnmapViewOfFile(view);
        CloseHandle(mapping);
        CloseHandle(file);
    } catch (...) {
        if (view) UnmapViewOfFile(view);
        if (mapping) CloseHandle(mapping);
        CloseHandle(file);
        throw;
    }
}
#endif

void projection(const std::filesystem::path& path, const std::string& tensor_name,
                bool show_values) {
    const auto directory = read_gguf(path);
    Qwen35Layout::validate(directory);
    const auto found = directory.tensors.find(tensor_name);
    if (found == directory.tensors.end()) throw std::runtime_error("missing tensor " + tensor_name);
    const auto& tensor = found->second;
    if (tensor.shape.size() != 2 || tensor.shape[0] > std::numeric_limits<std::size_t>::max() ||
        tensor.shape[1] > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("projection tensor dimensions are unsupported");
    const auto input = projection_input(static_cast<std::size_t>(tensor.shape[0]));
    std::vector<float> output(static_cast<std::size_t>(tensor.shape[1]));
    quantized_matvec(path, directory, tensor_name, input, output);

    double squared_norm = 0.0;
    float max_abs = 0.0f;
    for (float value : output) {
        if (!std::isfinite(value)) throw std::runtime_error("projection produced a non-finite value");
        squared_norm += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(value));
    }
    std::cout << encoding_name(tensor.encoding) << " scalar matrix-vector product | "
              << tensor_name << " | input " << input.size() << " | output " << output.size()
              << " | L2 " << std::sqrt(squared_norm) << " | max abs " << max_abs << '\n';
    if (show_values) {
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < output.size(); ++i)
            std::cout << output[i] << (i + 1 == output.size() ? '\n' : ' ');
    } else {
        std::cout << "First 8:";
        for (std::size_t i = 0; i < std::min<std::size_t>(8, output.size()); ++i) std::cout << ' ' << output[i];
        std::cout << "\nLast 8:";
        for (std::size_t i = output.size() - std::min<std::size_t>(8, output.size()); i < output.size(); ++i)
            std::cout << ' ' << output[i];
        std::cout << '\n';
    }
}

void rmsnorm(std::size_t width, bool show_values) {
    if (width == 0 || width > (1u << 20))
        throw std::invalid_argument("RMSNorm width must be between 1 and 1048576");
    std::vector<float> input(width), output(width);
    for (std::size_t i = 0; i < width; ++i)
        input[i] = (static_cast<int>((i * 37) % 257) - 128) * (1.0f / 256.0f);
    constexpr float epsilon = 1e-6f;
    rms_norm_f32(input, output, epsilon);

    double squared_norm = 0.0;
    float max_abs = 0.0f;
    for (float value : output) {
        squared_norm += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(value));
    }
    std::cout << "Scalar RMSNorm | width " << width << " | epsilon " << epsilon
              << " | output L2 " << std::sqrt(squared_norm) << " | max abs " << max_abs << '\n';
    if (show_values) {
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < output.size(); ++i)
            std::cout << output[i] << (i + 1 == output.size() ? '\n' : ' ');
    } else {
        std::cout << "First 8:";
        for (std::size_t i = 0; i < std::min<std::size_t>(8, output.size()); ++i) std::cout << ' ' << output[i];
        std::cout << "\nLast 8:";
        for (std::size_t i = output.size() - std::min<std::size_t>(8, output.size()); i < output.size(); ++i)
            std::cout << ' ' << output[i];
        std::cout << '\n';
    }
}

void vector_operation(std::string_view operation, std::size_t width, bool show_values) {
    if (width == 0 || width > (1u << 20))
        throw std::invalid_argument("vector width must be between 1 and 1048576");
    std::vector<float> left(width), right(width), output(width);
    for (std::size_t i = 0; i < width; ++i) {
        left[i] = (static_cast<int>((i * 37) % 257) - 128) * (1.0f / 32.0f);
        right[i] = (static_cast<int>((i * 13 + 71) % 251) - 125) * (1.0f / 64.0f);
    }
    if (operation == "multiply") multiply_f32(left, right, output);
    else if (operation == "silu") silu_f32(left, output);
    else if (operation == "swiglu") swiglu_f32(left, right, output);
    else throw std::invalid_argument("operation must be multiply, silu or swiglu");

    double squared_norm = 0.0;
    float max_abs = 0.0f;
    for (float value : output) {
        squared_norm += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(value));
    }
    std::cout << "Scalar " << operation << " | width " << width << " | output L2 "
              << std::sqrt(squared_norm) << " | max abs " << max_abs << '\n';
    if (show_values) {
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < output.size(); ++i)
            std::cout << output[i] << (i + 1 == output.size() ? '\n' : ' ');
    } else {
        std::cout << "First 8:";
        for (std::size_t i = 0; i < std::min<std::size_t>(8, output.size()); ++i) std::cout << ' ' << output[i];
        std::cout << "\nLast 8:";
        for (std::size_t i = output.size() - std::min<std::size_t>(8, output.size()); i < output.size(); ++i)
            std::cout << ' ' << output[i];
        std::cout << '\n';
    }
}

void print_stage(std::string_view name, const std::vector<float>& values, bool trace_output) {
    if (trace_output) {
        std::cout << name << ' ' << values.size();
        std::cout.precision(std::numeric_limits<float>::max_digits10);
        for (float value : values) std::cout << ' ' << value;
        std::cout << '\n';
        return;
    }
    double norm2 = 0.0;
    float max_abs = 0.0f;
    for (float value : values) {
        if (!std::isfinite(value)) throw std::runtime_error("trace contains a non-finite value");
        norm2 += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(value));
    }
    std::cout << name << " | width " << values.size() << " | L2 " << std::sqrt(norm2)
              << " | max abs " << max_abs << '\n';
}

void ffn(const std::filesystem::path& model_path, std::uint32_t layer, bool trace_output) {
    const auto directory = read_gguf(model_path);
    const auto cfg = Qwen35Config::from_directory(directory);
    std::vector<float> residual(cfg.hidden);
    for (std::size_t i = 0; i < residual.size(); ++i)
        residual[i] = (static_cast<int>((i * 37) % 257) - 128) * (1.0f / 256.0f);
    const auto result = qwen35_ffn(model_path, directory, layer, residual);
    std::cout << "Qwen3.5 dense FFN layer " << layer << " | deterministic residual input\n";
    print_stage("norm", result.normalized, trace_output);
    print_stage("gate", result.gate, trace_output);
    print_stage("up", result.up, trace_output);
    print_stage("swiglu", result.activated, trace_output);
    print_stage("down", result.down, trace_output);
    print_stage("post_ffn", result.output, trace_output);
}

void attention(const std::filesystem::path& model_path, std::uint32_t layer, bool trace_output) {
    const auto directory = read_gguf(model_path);
    const auto cfg = Qwen35Config::from_directory(directory);
    Qwen35Attention cache(layer, 2);
    std::vector<float> residual(cfg.hidden);
    for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t i = 0; i < residual.size(); ++i)
            residual[i] = (static_cast<int>((i * (37 + 16 * p) + 19 * p) % 257) - 128) / 256.0f;
        const auto result = cache.evaluate(model_path, directory, p, residual);
        std::cout << "Qwen3.5 full attention layer " << layer << " | position " << p << '\n';
        const auto print = [&](std::string_view stage, const std::vector<float>& values) {
            print_stage(std::to_string(p) + "." + std::string(stage), values, trace_output);
        };
        print("norm", result.normalized);
        print("packed", result.packed_qg);
        print("query", result.query);
        print("gate", result.gate);
        print("key", result.key);
        print("value", result.value);
        print("query_norm", result.query_norm);
        print("key_norm", result.key_norm);
        print("query_rot", result.query_rot);
        print("key_rot", result.key_rot);
        print("scores", result.scores);
        print("probabilities", result.probabilities);
        print("context", result.context);
        print("gate_sigmoid", result.gate_sigmoid);
        print("gated", result.gated);
        print("projected", result.projected);
        print("output", result.output);
        cache.commit();
    }
}
void deltanet(const std::filesystem::path& model_path, std::uint32_t layer, bool trace_output) {
    const auto directory = read_gguf(model_path);
    const auto cfg = Qwen35Config::from_directory(directory);
    Qwen35DeltaNet state(layer, 5);
    std::vector<float> residual(cfg.hidden);
    for (std::size_t p = 0; p < 5; ++p) {
        for (std::size_t i = 0; i < residual.size(); ++i)
            residual[i] = (static_cast<int>((i * (37 + 16 * p) + 19 * p) % 257) - 128) / 256.0f;
        const auto result = state.evaluate(model_path, directory, p, residual);
        std::cout << "Qwen3.5 Gated DeltaNet layer " << layer << " | position " << p << '\n';
        const auto print = [&](std::string_view stage, const std::vector<float>& values) {
            print_stage(std::to_string(p) + "." + std::string(stage), values, trace_output);
        };
        print("norm", result.normalized);
        print("raw_qkv", result.raw_qkv);
        print("z", result.z);
        print("alpha", result.alpha);
        print("beta_logits", result.beta_logits);
        print("beta", result.beta);
        print("log_decay", result.log_decay);
        print("decay", result.decay);
        print("convolution", result.convolution);
        print("activated", result.activated);
        print("query", result.query);
        print("key", result.key);
        print("prediction", result.prediction);
        print("delta", result.delta);
        print("core", result.core);
        print("output_norm", result.output_norm);
        print("gated", result.gated);
        print("projected", result.projected);
        print("output", result.output);
        state.commit();
    }
}
MatvecKernels select_kernels(bool q4, bool q5, bool q6) {
    MatvecKernels kernels;
    if (!q4 && !q5 && !q6) return kernels;
    if (!matvec_avx2_available()) {
        std::cerr << "AVX2 unavailable, using scalar\n";
        return kernels;
    }
    if (q4) {
        kernels.q4 = MatvecKernel::avx2;
        std::cerr << "Q4_K matvec uses AVX2\n";
    }
    if (q5) {
        kernels.q5 = MatvecKernel::avx2;
        std::cerr << "Q5_K matvec uses AVX2\n";
    }
    if (q6) {
        kernels.q6 = MatvecKernel::avx2;
        std::cerr << "Q6_K matvec uses AVX2\n";
    }
    return kernels;
}

bool parse_chunk(std::string_view option, std::size_t& size) {
    constexpr std::string_view prefix = "--chunk=";
    if (size || !option.starts_with(prefix)) return false;
    option.remove_prefix(prefix.size());
    const auto [end, ec] = std::from_chars(option.data(), option.data() + option.size(), size);
    return ec == std::errc{} && end == option.data() + option.size() &&
           size > 0 && size <= Qwen35Decoder::max_chunk;
}

void print_logits(const std::vector<float>& logits, bool show_logits) {
    if (show_logits) {
        print_stage("logits", logits, true);
        return;
    }
    std::vector<std::uint32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0U);
    const auto better = [&](auto a, auto b) {
        if (logits[a] == logits[b]) return a < b;
        return logits[a] > logits[b];
    };
    std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), better);
    for (std::size_t rank = 0; rank < 5; ++rank)
        std::cout << "  " << ids[rank] << ' ' << logits[ids[rank]] << '\n';
}

void decode(const std::filesystem::path& model, std::span<const std::uint32_t> tokens,
            bool show_logits, MatvecKernels kernels) {
    Qwen35Decoder decoder(model, tokens.size(), kernels);
    std::cout.precision(std::numeric_limits<float>::max_digits10);
    for (const auto token : tokens) {
        const auto position = decoder.committed_length();
        const auto logits = decoder.step(token);
        std::cout << "Position " << position << " | token " << token
                  << " | committed " << decoder.committed_length() << '\n';
        print_logits(logits, show_logits);
    }
}

void prompt_file(const std::filesystem::path& model, const std::filesystem::path& input,
                 std::size_t capacity, bool show_logits, std::size_t chunk_size) {
    std::ifstream file(input, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open UTF-8 input file");
    const auto length = file.tellg();
    if (length < 0 || length > (1 << 20)) throw std::runtime_error("invalid input file size");
    std::string text(static_cast<std::size_t>(length), '\0');
    file.seekg(0);
    if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
        throw std::runtime_error("cannot read UTF-8 input file");
    Qwen35Tokenizer tokenizer(model);
    const auto tokens = tokenizer.encode(text);
    if (tokens.empty()) throw std::invalid_argument("UTF-8 text produced no tokens");
    if (tokens.size() > capacity) throw std::out_of_range("prompt exceeds decoder context capacity");
    Qwen35Decoder decoder(model, capacity);
    std::cout << "Encoded " << tokens.size() << " tokens\n";
    const auto logits = decoder.prefill(tokens, chunk_size, &cancel_requested);
    if (logits.empty()) {
        std::cerr << "Prompt evaluation cancelled\n";
        return;
    }
    std::cout << "Prompt processed | committed " << decoder.committed_length() << '\n';
    print_logits(logits, show_logits);
}
void tokenize_file(const std::filesystem::path& model, const std::filesystem::path& input) {
    std::ifstream file(input, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open UTF-8 input file");
    const auto length = file.tellg();
    if (length < 0 || length > (1 << 20)) throw std::runtime_error("invalid input file size");
    std::string text(static_cast<std::size_t>(length), '\0');
    file.seekg(0);
    if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
        throw std::runtime_error("cannot read UTF-8 input file");
    const auto tokens = Qwen35Tokenizer(model).encode(text);
    for (std::size_t i = 0; i < tokens.size(); ++i)
        std::cout << (i == 0 ? "" : " ") << tokens[i];
    std::cout << '\n';
}

enum class GateUpCacheMode { off, forced, automatic };

std::optional<std::uint64_t> available_cache_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory))
        return std::min(memory.ullAvailPhys, memory.ullAvailPageFile);
#endif
    return std::nullopt;
}

void generate_file(const std::filesystem::path& model, const std::filesystem::path& input,
                   std::size_t capacity, std::size_t max_new_tokens, bool trace, bool timing,
                   MatvecKernels kernels, std::size_t chunk_size, bool cache_prefill_ffn_down,
                   bool cache_deltanet_f32, bool cache_deltanet_alpha_beta,
                   GateUpCacheMode gate_up_cache, bool cache_deltanet_quantized,
                   std::filesystem::path repacked_path = {}) {
    std::ifstream file(input, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open UTF-8 input file");
    const auto length = file.tellg();
    if (length < 0 || length > (1 << 20)) throw std::runtime_error("invalid input file size");
    std::string text(static_cast<std::size_t>(length), '\0');
    file.seekg(0);
    if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
        throw std::runtime_error("cannot read UTF-8 input file");

    using Clock = std::chrono::steady_clock;
    const auto setup_start = Clock::now();
    Qwen35Tokenizer tokenizer(model);
    const auto tokenization_start = Clock::now();
    const auto prompt = tokenizer.encode(text);
    const auto tokenization_end = Clock::now();
    if (prompt.empty()) throw std::invalid_argument("UTF-8 text produced no tokens");
    if (prompt.size() > capacity) throw std::out_of_range("prompt exceeds decoder context capacity");
    if (max_new_tokens == 0) throw std::invalid_argument("maximum new tokens must be greater than zero");

    Qwen35Decoder::GateUpCachePolicy cache_policy = gate_up_cache == GateUpCacheMode::forced;
    const auto available_bytes = gate_up_cache == GateUpCacheMode::automatic && chunk_size >= 2
        ? available_cache_memory() : std::nullopt;
    if (available_bytes) cache_policy = Qwen35Decoder::GateUpCacheBudget{*available_bytes};
    DecoderEngineOptions eng_opts;
    eng_opts.cache_prefill_ffn_down = cache_prefill_ffn_down;
    eng_opts.cache_deltanet_f32 = cache_deltanet_f32;
    eng_opts.cache_deltanet_alpha_beta = cache_deltanet_alpha_beta;
    eng_opts.cache_deltanet_quantized = cache_deltanet_quantized;
    eng_opts.gate_up_cache = cache_policy;
    eng_opts.repacked_path = std::move(repacked_path);
    auto decoder_ptr = DecoderEngine::open(model, capacity, kernels, eng_opts);
    DecoderEngine& decoder = *decoder_ptr;
    if (kernels.workers > 1 || kernels.placement != WorkerPlacement::os) {
        const auto* pool = decoder.thread_pool();
        std::cerr << "Workers: " << kernels.workers << " | placement requested="
                  << placement_name(kernels.placement) << " affinity="
                  << (pool && pool->affinity_applied() ? "applied" : "os-default") << '\n';
    }
    if (const auto* q35 = decoder.as_qwen35()) {
        if (cache_deltanet_quantized)
            std::cerr << "DeltaNet quantized cache: on | weight_bytes "
                      << q35->deltanet_quantized_cache_bytes() << '\n';
        if (gate_up_cache == GateUpCacheMode::automatic) {
            if (chunk_size < 2) {
                std::cerr << "FFN gate/up cache auto: off (requires --chunk=2 or higher)\n";
            } else if (const auto admission = q35->gate_up_cache_admission()) {
                std::cerr << "FFN gate/up cache auto: " << (admission->enabled ? "on" : "off")
                          << " | available_bytes " << *available_bytes
                          << " | required_bytes " << admission->required_bytes
                          << " | state_bytes " << admission->state_bytes << '\n';
            } else {
                std::cerr << "FFN gate/up cache auto: off (memory telemetry unavailable)\n";
            }
        }
    }
    const auto setup_end = Clock::now();
    if (timing) {
        start_matvec_profile();
        start_f32_read_profile();
        start_decoder_stage_profile();
    }
    const auto prefill_start = Clock::now();
    auto logits = decoder.prefill(prompt, chunk_size, &cancel_requested);
    const auto prefill_end = Clock::now();
    const auto prefill_matvec = timing ? stop_matvec_profile() : MatvecProfile{};
    const auto prefill_f32 = timing ? stop_f32_read_profile() : F32ReadProfile{};
    const auto prefill_stages = timing ? stop_decoder_stage_profile() : DecoderStageProfile{};
    if (logits.empty()) {
        std::cerr << "Generation cancelled during prompt evaluation\n";
        return;
    }
    Clock::time_point first_token;

    std::vector<std::uint32_t> generated;
    generated.reserve(std::min(max_new_tokens, capacity - prompt.size()));
    Utf8Output output;
    std::string stop = "output limit";
    std::chrono::nanoseconds decode_time{};
    std::size_t decode_steps = 0;
    if (timing) {
        start_matvec_profile();
        start_f32_read_profile();
        start_decoder_stage_profile();
    }
    for (std::size_t i = 0; i < max_new_tokens; ++i) {
        if (cancel_requested) {
            stop = "cancellation request";
            break;
        }
        if (i != 0) {
            if (decoder.committed_length() == capacity) {
                stop = "context limit";
                break;
            }
            const auto step_start = Clock::now();
            logits = decoder.step(generated.back());
            decode_time += Clock::now() - step_start;
            ++decode_steps;
            if (cancel_requested) {
                stop = "cancellation request";
                break;
            }
        }
        const auto choice = choose_greedy_token(logits, tokenizer);
        if (choice.ends_generation) {
            stop = "end-of-turn token";
            break;
        }
        const auto best = choice.token_id;
        if (timing && generated.empty()) first_token = Clock::now();
        generated.push_back(best);
        const std::array token{best};
        output.append(tokenizer.decode(token, true));
        if (trace) std::cerr << "generated token " << generated.size() << ": " << best << '\n';
    }
    const auto decode_matvec = timing ? stop_matvec_profile() : MatvecProfile{};
    const auto decode_f32 = timing ? stop_f32_read_profile() : F32ReadProfile{};
    const auto decode_stages = timing ? stop_decoder_stage_profile() : DecoderStageProfile{};
    output.finish();
    std::cerr << "Prompt tokens: " << prompt.size() << " | generated tokens: " << generated.size()
              << " | committed positions: " << decoder.committed_length() << " | stopped by " << stop << '\n';
    if (timing) {
        const auto ms = [](auto duration) {
            return std::chrono::duration<double, std::milli>(duration).count();
        };
        const auto prefill_ms = ms(prefill_end - prefill_start);
        const auto decode_ms = ms(decode_time);
        std::cerr << "Timing | setup_ms " << ms(setup_end - setup_start)
                  << " | tokenize_ms " << ms(tokenization_end - tokenization_start)
                  << " | prefill_tokens " << prompt.size() << " | prefill_ms " << prefill_ms
                  << " | prefill_tok_s " << (prefill_ms > 0 ? prompt.size() * 1000.0 / prefill_ms : 0.0)
                  << " | decode_steps " << decode_steps << " | decode_ms " << decode_ms
                  << " | decode_tok_s " << (decode_ms > 0 ? decode_steps * 1000.0 / decode_ms : 0.0)
                  << " | chunk_size " << chunk_size;
        if (!generated.empty()) std::cerr << " | first_token_ms " << ms(first_token - setup_start);
        std::cerr << '\n';
        const auto print_profile = [&](std::string_view phase, const MatvecProfile& profile,
                                       const F32ReadProfile& f32_profile) {
            std::cerr << "Matvec " << phase << " | calls " << profile.calls << " | bytes " << profile.bytes_read
                      << " | reads " << profile.reads
                      << " | paired_calls " << profile.paired_calls
                      << " | buffer_ms " << profile.buffer_nanoseconds / 1e6
                      << " | open_seek_ms " << profile.open_seek_nanoseconds / 1e6
                      << " | read_ms " << profile.read_nanoseconds / 1e6
                      << " | compute_ms " << profile.compute_nanoseconds / 1e6 << '\n';
            constexpr std::array formats{"Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q5_1", "Q8_0"};
            for (std::size_t i = 0; i < formats.size(); ++i) {
                const auto& entry = profile.by_encoding[i];
                std::cerr << "  " << formats[i] << " | calls " << entry.calls << " | bytes " << entry.bytes_read
                          << " | reads " << entry.reads
                          << " | buffer_ms " << entry.buffer_nanoseconds / 1e6
                          << " | open_seek_ms " << entry.open_seek_nanoseconds / 1e6
                          << " | read_ms " << entry.read_nanoseconds / 1e6
                          << " | compute_ms " << entry.compute_nanoseconds / 1e6 << '\n';
            }
            for (const auto& [name, entry] : profile.by_tensor) {
                std::cerr << "  tensor " << name << " | calls " << entry.calls << " | bytes " << entry.bytes_read
                          << " | reads " << entry.reads
                          << " | read_ms " << entry.read_nanoseconds / 1e6
                          << " | compute_ms " << entry.compute_nanoseconds / 1e6 << '\n';
            }
            for (const auto& [name, entry] : f32_profile) {
                std::cerr << "  F32 tensor " << name << " | calls " << entry.calls << " | bytes " << entry.bytes_read
                          << " | buffer_ms " << entry.buffer_nanoseconds / 1e6
                          << " | open_seek_ms " << entry.open_seek_nanoseconds / 1e6
                          << " | read_ms " << entry.read_nanoseconds / 1e6 << '\n';
            }
        };
        print_profile("prefill", prefill_matvec, prefill_f32);
        print_profile("decode", decode_matvec, decode_f32);
        const auto print_stages = [&](std::string_view phase, const DecoderStageProfile& stages) {
            std::cerr << "Decoder stages " << phase << " | embedding_ms " << stages.embedding_ns / 1e6
                      << " | deltanet_ms " << stages.deltanet_ns / 1e6
                      << " | deltanet_recurrence_ms " << stages.deltanet_recurrence_ns / 1e6
                      << " | attention_ms " << stages.attention_ns / 1e6 << " | ffn_ms " << stages.ffn_ns / 1e6
                      << " | logits_ms " << stages.logits_ns / 1e6 << " | publish_ms " << stages.publish_ns / 1e6 << '\n';
        };
        print_stages("prefill", prefill_stages);
        print_stages("decode", decode_stages);
    }
}

struct RunOptions {
    bool trace = false;
    bool timing = false;
    bool fast = false;
    bool raw = false;
    bool think = false;
    bool no_think = false;
    bool no_timing = false;
    bool q4 = false;
    bool q5 = false;
    bool q6 = false;
    bool q4_q8k = false;
    bool q5_q8k = false;
    bool q6_q8k = false;
    bool cache_prefill_ffn_down = false;
    bool cache_deltanet_f32 = false;
    bool cache_deltanet_alpha_beta = true;
    bool cache_deltanet_quantized = false;
    GateUpCacheMode gate_up_cache = GateUpCacheMode::off;
    bool pair_prefill_ffn_q4 = false;
    bool pair_prefill_ffn_q6 = false;
    bool pair_prefill_ffn_q4_down = false;
    bool pair_prefill_qkv_q5 = false;
    bool workers_set = false;
    bool placement_set = false;
    std::size_t workers = 1;
    std::size_t chunk_size = 0;
    WorkerPlacement placement = WorkerPlacement::os;
    std::filesystem::path repacked_path;
    std::optional<std::size_t> session_id;
    std::filesystem::path sessions_dir;
};

bool parse_run_options(int start, int argc, char** argv, RunOptions& opt, bool allow_chat) {
    using namespace std::string_view_literals;
    bool ok = true;
    for (int i = start; i < argc; ++i) {
        if (argv[i] == "--trace"sv && !opt.trace) opt.trace = true;
        else if (argv[i] == "--timing"sv && !opt.timing) opt.timing = true;
        else if (argv[i] == "--fast"sv && !opt.fast) opt.fast = true;
        else if (allow_chat && argv[i] == "--raw"sv && !opt.raw) opt.raw = true;
        else if (allow_chat && argv[i] == "--think"sv && !opt.think) opt.think = true;
        else if (allow_chat && argv[i] == "--no-think"sv && !opt.no_think) opt.no_think = true;
        else if (allow_chat && argv[i] == "--no-timing"sv && !opt.no_timing) opt.no_timing = true;
        else if (allow_chat && std::string_view(argv[i]).starts_with("--session="sv)) {
            const std::string_view value(argv[i] + 10);
            std::size_t sid{};
            const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), sid);
            if (ec != std::errc{} || end != value.data() + value.size() || sid == 0) ok = false;
            else opt.session_id = sid;
        }
        else if (allow_chat && std::string_view(argv[i]).starts_with("--sessions-dir="sv)) {
            opt.sessions_dir = std::filesystem::path(argv[i] + 15);
            if (opt.sessions_dir.empty()) ok = false;
        }
        else if (argv[i] == "--q8k"sv) opt.q4_q8k = opt.q5_q8k = opt.q6_q8k = true;
        else if (argv[i] == "--q4-avx2"sv && !opt.q4) opt.q4 = true;
        else if (argv[i] == "--q4-q8k"sv && !opt.q4_q8k) opt.q4_q8k = true;
        else if (argv[i] == "--q5-avx2"sv && !opt.q5) opt.q5 = true;
        else if (argv[i] == "--q5-q8k"sv && !opt.q5_q8k) opt.q5_q8k = true;
        else if (argv[i] == "--q6-avx2"sv && !opt.q6) opt.q6 = true;
        else if (argv[i] == "--q6-q8k"sv && !opt.q6_q8k) opt.q6_q8k = true;
        else if (argv[i] == "--cache-ffn-down"sv && !opt.cache_prefill_ffn_down)
            opt.cache_prefill_ffn_down = true;
        else if (argv[i] == "--cache-ffn-gate-up"sv && opt.gate_up_cache == GateUpCacheMode::off)
            opt.gate_up_cache = GateUpCacheMode::forced;
        else if (argv[i] == "--cache-ffn-gate-up=auto"sv && opt.gate_up_cache == GateUpCacheMode::off)
            opt.gate_up_cache = GateUpCacheMode::automatic;
        else if (argv[i] == "--cache-deltanet-f32"sv && !opt.cache_deltanet_f32)
            opt.cache_deltanet_f32 = true;
        else if (argv[i] == "--cache-deltanet-quantized"sv && !opt.cache_deltanet_quantized)
            opt.cache_deltanet_quantized = true;
        else if (argv[i] == "--pair-prefill-ffn-q4"sv && !opt.pair_prefill_ffn_q4)
            opt.pair_prefill_ffn_q4 = true;
        else if (argv[i] == "--pair-prefill-ffn-q6"sv && !opt.pair_prefill_ffn_q6)
            opt.pair_prefill_ffn_q6 = true;
        else if (argv[i] == "--pair-prefill-ffn-q4-down"sv && !opt.pair_prefill_ffn_q4_down)
            opt.pair_prefill_ffn_q4_down = true;
        else if (argv[i] == "--pair-prefill-qkv-q5"sv && !opt.pair_prefill_qkv_q5)
            opt.pair_prefill_qkv_q5 = true;
        else if (argv[i] == "--no-cache-deltanet-alpha-beta"sv && opt.cache_deltanet_alpha_beta)
            opt.cache_deltanet_alpha_beta = false;
        else if (std::string_view(argv[i]).starts_with("--workers="sv)) {
            const std::string_view value(argv[i] + 10);
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), opt.workers);
            if (error != std::errc{} || end != value.data() + value.size() || opt.workers == 0 || opt.workers > 16)
                ok = false;
            opt.workers_set = true;
        }
        else if (std::string_view(argv[i]).starts_with("--placement="sv)) {
            const std::string_view value(argv[i] + 12);
            if (value == "os"sv) opt.placement = WorkerPlacement::os;
            else if (value == "p"sv) opt.placement = WorkerPlacement::p_cores;
            else if (value == "e"sv) opt.placement = WorkerPlacement::e_cores;
            else ok = false;
            opt.placement_set = true;
        }
        else if (std::string_view(argv[i]).starts_with("--repacked="sv)) {
            opt.repacked_path = std::filesystem::path(argv[i] + 11);
            if (opt.repacked_path.empty()) ok = false;
        }
        else if (!parse_chunk(argv[i], opt.chunk_size)) ok = false;
        if (!ok) {
            std::cerr << "Invalid argument '" << argv[i] << "'. See ember " << argv[1] << " --help\n";
            return false;
        }
    }
    if (opt.fast) {
        if (!opt.q4) opt.q4_q8k = true;
        if (!opt.q5) opt.q5_q8k = true;
        if (!opt.q6) opt.q6_q8k = true;
        if (opt.chunk_size == 0) opt.chunk_size = 64;
        if (!opt.workers_set) opt.workers = 4;
        if (!opt.placement_set) opt.placement = WorkerPlacement::p_cores;
    }
    return ok;
}

bool validate_run_options(const RunOptions& opt) {
    if (opt.cache_prefill_ffn_down && opt.chunk_size < 2) {
        std::cerr << "--cache-ffn-down requires --chunk=2 or higher\n";
        return false;
    }
    if (opt.gate_up_cache == GateUpCacheMode::forced && opt.chunk_size < 2) {
        std::cerr << "--cache-ffn-gate-up requires --chunk=2 or higher\n";
        return false;
    }
    if (opt.pair_prefill_ffn_q4 && (!(opt.q4 || opt.q4_q8k) || opt.chunk_size < 2)) {
        std::cerr << "--pair-prefill-ffn-q4 requires --q4-avx2 or --q4-q8k/--q8k and --chunk=2 or higher\n";
        return false;
    }
    if (opt.pair_prefill_ffn_q4_down && (!(opt.q4 || opt.q4_q8k) || opt.chunk_size < 2)) {
        std::cerr << "--pair-prefill-ffn-q4-down requires --q4-avx2 or --q4-q8k/--q8k and --chunk=2 or higher\n";
        return false;
    }
    if (opt.q4_q8k && opt.q4) { std::cerr << "Choose one of --q4-q8k and --q4-avx2\n"; return false; }
    if (opt.q5_q8k && opt.q5) { std::cerr << "Choose one of --q5-q8k and --q5-avx2\n"; return false; }
    if (opt.q6_q8k && opt.q6) { std::cerr << "Choose one of --q6-q8k and --q6-avx2\n"; return false; }
    if (opt.pair_prefill_qkv_q5 && (!(opt.q5 || opt.q5_q8k) || opt.chunk_size < 2)) {
        std::cerr << "--pair-prefill-qkv-q5 requires --q5-avx2 or --q5-q8k/--q8k and --chunk=2 or higher\n";
        return false;
    }
    if (opt.pair_prefill_ffn_q6 && (!(opt.q6 || opt.q6_q8k) || opt.chunk_size < 2)) {
        std::cerr << "--pair-prefill-ffn-q6 requires --q6-avx2 or --q6-q8k/--q8k and --chunk=2 or higher\n";
        return false;
    }
    return true;
}

MatvecKernels build_kernels(const RunOptions& opt, bool report = true) {
    auto kernels = select_kernels(opt.q4, opt.q5, opt.q6);
    kernels.workers = opt.workers;
    kernels.placement = opt.placement;
    const bool q8k_vec = q4_q8k_avx2_available();
    kernels.q4_q8k = opt.q4_q8k;
    kernels.q5_q8k = opt.q5_q8k;
    kernels.q6_q8k = opt.q6_q8k;
    if (opt.q4_q8k) {
        kernels.q4 = q8k_vec ? MatvecKernel::avx2 : MatvecKernel::scalar;
        if (report) std::cerr << "Q4_K matvec uses Q8_K activations (" << (q8k_vec ? "AVX2/FMA" : "scalar") << ")\n";
    }
    if (opt.q5_q8k) {
        kernels.q5 = q8k_vec ? MatvecKernel::avx2 : MatvecKernel::scalar;
        if (report) std::cerr << "Q5_K matvec uses Q8_K activations (" << (q8k_vec ? "AVX2/FMA" : "scalar") << ")\n";
    }
    if (opt.q6_q8k) {
        kernels.q6 = q8k_vec ? MatvecKernel::avx2 : MatvecKernel::scalar;
        if (report) std::cerr << "Q6_K matvec uses Q8_K activations (" << (q8k_vec ? "AVX2/FMA" : "scalar") << ")\n";
    }
    kernels.pair_prefill_ffn_q4 = opt.pair_prefill_ffn_q4;
    kernels.pair_prefill_ffn_q6 = opt.pair_prefill_ffn_q6;
    kernels.pair_prefill_ffn_q4_down = opt.pair_prefill_ffn_q4_down;
    kernels.pair_prefill_qkv_q5 = opt.pair_prefill_qkv_q5;
    return kernels;
}

void print_usage(std::ostream& out, std::string_view topic = {}) {
    if (topic.empty()) {
        out << R"(Ember    Local CPU inference

  ember "C:\path to your model.gguf"
  ember "C:\path to your model.gguf" --fast
  ember chat model.gguf --fast
  ember generate model.gguf prompt.txt 2048 128 --fast
  ember uninstall

Commands
  chat       Start a conversation or resume a saved session
  generate   Generate text from a UTF-8 prompt file
  inspect    Read model metadata and tensor layouts
  tokenize   Show token IDs for a UTF-8 file
  repack     Create a .pforge sidecar for a model
  uninstall  Remove the per-user Ember installation

  ember <command> --help    Usage and options
  ember help tools          Diagnostics and benchmarks
  ember --version           Show installed version
  ember cpu                 CPU features and scalar check
)";
        return;
    }
    if (topic == "chat" || topic == "generate") {
        if (topic == "chat") {
            out << R"(Usage: ember MODEL.gguf [CONTEXT] [MAX_NEW_TOKENS] [options]
       ember chat MODEL.gguf [CONTEXT] [MAX_NEW_TOKENS] [options]

  Defaults     2048 context tokens, 512 new tokens per reply
  --session=N          Resume a saved session by ID
  --sessions-dir=DIR   Override chat storage (Windows: %LOCALAPPDATA%\Ember\sessions)
  --raw                Use plain text instead of ChatML
  --think, --no-think  Show or hide thinking (default hidden)
  --no-timing          Hide per-turn speed and latency
  In chat, use / for commands and ? for keyboard shortcuts.
)";
        } else {
            out << R"(Usage: ember generate MODEL.gguf UTF8_FILE CONTEXT MAX_NEW_TOKENS [options]

  --timing             Report setup, prompt and decoding measurements
)";
        }
        out << R"(
Runtime
  --fast               Q8_K kernels, 4 workers, P-cores, chunk size 64
  --workers=N          Use 1 to 16 workers
  --placement=os|p|e   Request OS scheduling, P-cores or E-cores
  --chunk=N            Evaluate 1 to 64 prompt tokens per chunk
  --repacked=FILE      Load a matching .pforge sidecar
  --trace              Show generated token IDs

  ember help kernels        Advanced runtime options
)";
        return;
    }
    if (topic == "kernels") {
        out << R"(Advanced options for chat and generate
  --q8k                  Use Q8_K activation kernels for Q4_K, Q5_K and Q6_K
  --q4-avx2 | --q4-q8k   Choose one kernel per weight type
  --q5-avx2 | --q5-q8k
  --q6-avx2 | --q6-q8k

  --cache-ffn-down           --cache-ffn-gate-up[=auto]
  --cache-deltanet-f32       --cache-deltanet-quantized
  --no-cache-deltanet-alpha-beta
  --pair-prefill-ffn-q4      --pair-prefill-ffn-q4-down
  --pair-prefill-ffn-q6      --pair-prefill-qkv-q5
  Paired projections require the matching kernel and --chunk=2 or higher.
)";
        return;
    }
    if (topic == "tools") {
        out << R"(Diagnostics    ember COMMAND [arguments]

  embed       MODEL.gguf TOKEN_ID [--values]
  tensor-row  MODEL.gguf TENSOR_NAME ROW_ID [--values]
  matvec      MODEL.gguf TENSOR_NAME [--values]
  rmsnorm     [WIDTH] [--values]
  vector-op   multiply|silu|swiglu [WIDTH] [--values]
  ffn | attention | deltanet   MODEL.gguf LAYER [--trace]
  decode      MODEL.gguf TOKEN_ID... [--logits] [kernel and worker options]
  prompt      MODEL.gguf UTF8_FILE CONTEXT [--logits] [--chunk=N]

Benchmarks
  bench-q4k | bench-q5k | bench-q6k   MODEL.gguf TENSOR_NAME
  bench-par-q4k | bench-par-q5k | bench-par-q6k
                                     MODEL.gguf TENSOR_NAME [os|p|e]
)";
#ifdef _WIN32
        out << "  bench-map-q5k   MODEL.gguf TENSOR_NAME\n";
#endif
        return;
    }
    if (topic == "inspect") out << "Usage: ember inspect MODEL.gguf [--tensors]\n";
    if (topic == "tokenize") out << "Usage: ember tokenize MODEL.gguf UTF8_FILE\n";
    if (topic == "repack") out << "Usage: ember repack MODEL.gguf OUTPUT.pforge\n";
}
} // namespace

int run_chat_command(int argc, char** argv, int model_index) {
    const int context_index = model_index + 1;
    const int max_tokens_index = model_index + 2;
    std::size_t capacity = 2048, max_new_tokens = 512;
    int opt_start = context_index;
    auto parse_pos = [&](int index, std::size_t& out) {
        if (index >= argc || argv[index][0] == '-') return false;
        const std::string_view value(argv[index]);
        std::size_t parsed{};
        const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (ec != std::errc{} || end != value.data() + value.size() || parsed == 0) return false;
        out = parsed;
        return true;
    };
    if (parse_pos(context_index, capacity)) {
        opt_start = max_tokens_index;
        if (parse_pos(max_tokens_index, max_new_tokens)) opt_start = max_tokens_index + 1;
    }
    RunOptions opt;
    if (!parse_run_options(opt_start, argc, argv, opt, true) || !validate_run_options(opt)) return 2;
    try {
        ChatCliConfig cli_cfg;
        cli_cfg.model_path = argv[model_index];
        cli_cfg.repacked_path = opt.repacked_path;
        cli_cfg.sessions_dir = opt.sessions_dir;
        cli_cfg.capacity = capacity;
        cli_cfg.max_new_tokens = max_new_tokens;
        cli_cfg.chunk_size = opt.chunk_size ? opt.chunk_size : 1;
        cli_cfg.initial_session_id = opt.session_id;
        cli_cfg.kernels = build_kernels(opt, opt.trace);
        cli_cfg.cache_prefill_ffn_down = opt.cache_prefill_ffn_down;
        cli_cfg.cache_deltanet_f32 = opt.cache_deltanet_f32;
        cli_cfg.cache_deltanet_alpha_beta = opt.cache_deltanet_alpha_beta;
        cli_cfg.cache_deltanet_quantized = opt.cache_deltanet_quantized;
        cli_cfg.gate_up_cache_forced = opt.gate_up_cache == GateUpCacheMode::forced;
        cli_cfg.gate_up_cache_auto = opt.gate_up_cache == GateUpCacheMode::automatic;
        cli_cfg.available_cache_bytes =
            cli_cfg.gate_up_cache_auto && cli_cfg.chunk_size >= 2
                ? available_cache_memory()
                : std::nullopt;
        cli_cfg.raw_mode = opt.raw;
        cli_cfg.show_thinking = opt.think && !opt.no_think;
        cli_cfg.show_timing = !opt.no_timing;
        cli_cfg.trace_tokens = opt.trace;
        run_chat_cli(cli_cfg, cancel_requested);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Chat failed: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    using namespace std::string_view_literals;
#ifdef _WIN32
    SetConsoleCtrlHandler(handle_console_control, TRUE);
#else
    std::signal(SIGINT, request_cancel);
#endif
    if (argc == 2 && argv[1] == "--version"sv) {
        std::cout << "Ember " << pocketforge::ember_version << '\n';
        return 0;
    }
    if (argc >= 2 && argv[1] == "uninstall"sv) {
        if (argc != 2) {
            std::cerr << "Usage: ember uninstall\n";
            return 2;
        }
#ifdef _WIN32
        return uninstall_installed_copy();
#else
        std::cerr << "The Ember uninstaller is available for Windows installations.\n";
        return 2;
#endif
    }
    if (argc == 1 || (argc == 2 && (argv[1] == "--help"sv || argv[1] == "-h"sv || argv[1] == "help"sv))) {
        print_usage(std::cout);
        return 0;
    }
    if (argc == 3 && (argv[1] == "help"sv || argv[2] == "--help"sv || argv[2] == "-h"sv)) {
        const std::string_view topic(argv[1] == "help"sv ? argv[2] : argv[1]);
        if (topic == "chat" || topic == "generate" || topic == "tools" || topic == "kernels" ||
            topic == "inspect" || topic == "tokenize" || topic == "repack") {
            print_usage(std::cout, topic);
            return 0;
        }
        std::cerr << "Unknown help topic '" << topic << "'. See ember help tools\n";
        return 2;
    }
    // A model path is the common interactive entry point. Use the same
    // settings and validation as the explicit chat subcommand.
    if (argc >= 2 && argv[1][0] != '-') {
        const std::filesystem::path candidate(argv[1]);
        auto extension = candidate.extension().string();
        for (char& ch : extension)
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
        const bool model_path = extension == ".gguf" || candidate.has_parent_path();
        if (model_path) return run_chat_command(argc, argv, 1);
    }
    if (argc != 2 || argv[1] != "cpu"sv) {
        if (argv[1] == "repack"sv) {
            if (argc != 4) {
                std::cerr << "Usage: ember repack MODEL.gguf OUT.pforge\n";
                return 2;
            }
            try {
                repack_model_r8(argv[2], argv[3]);
                std::cout << "Repacked R8 weights to " << argv[3] << '\n';
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Repack failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "tokenize"sv) {
            if (argc != 4) {
                std::cerr << "Usage: ember tokenize MODEL.gguf UTF8_FILE\n";
                return 2;
            }
            try {
                tokenize_file(argv[2], argv[3]);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Tokenization failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "prompt"sv) {
            if (argc < 5 || argc > 7) {
                std::cerr << "Usage: ember prompt MODEL.gguf UTF8_FILE CONTEXT [--logits] [--chunk=N]\n";
                return 2;
            }
            std::size_t capacity{};
            const std::string_view value(argv[4]);
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), capacity);
            bool show_logits = false, valid = true;
            std::size_t chunk_size = 0;
            for (int i = 5; i < argc; ++i) {
                if (argv[i] == "--logits"sv && !show_logits) show_logits = true;
                else if (!parse_chunk(argv[i], chunk_size)) valid = false;
            }
            if (error != std::errc{} || last != value.data() + value.size() || capacity == 0 || !valid) {
                std::cerr << "Invalid prompt context or option\n";
                return 2;
            }
            try {
                prompt_file(argv[2], argv[3], capacity, show_logits, chunk_size ? chunk_size : 1);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Prompt evaluation failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "generate"sv) {
            if (argc < 6) {
                print_usage(std::cerr, "generate");
                return 2;
            }
            std::size_t capacity{}, max_new_tokens{};
            const std::string_view context_text(argv[4]), count_text(argv[5]);
            const auto [context_end, context_error] = std::from_chars(
                context_text.data(), context_text.data() + context_text.size(), capacity);
            const auto [count_end, count_error] = std::from_chars(
                count_text.data(), count_text.data() + count_text.size(), max_new_tokens);
            RunOptions opt;
            const bool options_valid = parse_run_options(6, argc, argv, opt, false);
            if (context_error != std::errc{} || context_end != context_text.data() + context_text.size() ||
                count_error != std::errc{} || count_end != count_text.data() + count_text.size() ||
                capacity == 0 || max_new_tokens == 0 || !options_valid) {
                if (options_valid) std::cerr << "Context and token limit must be positive integers. See ember generate --help\n";
                return 2;
            }
            if (!validate_run_options(opt)) return 2;
            try {
                const auto kernels = build_kernels(opt);
                generate_file(argv[2], argv[3], capacity, max_new_tokens, opt.trace, opt.timing, kernels,
                              opt.chunk_size ? opt.chunk_size : 1, opt.cache_prefill_ffn_down,
                              opt.cache_deltanet_f32, opt.cache_deltanet_alpha_beta, opt.gate_up_cache,
                              opt.cache_deltanet_quantized, opt.repacked_path);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Generation failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "chat"sv) {
            if (argc < 3) {
                print_usage(std::cerr, "chat");
                return 2;
            }
            return run_chat_command(argc, argv, 2);
        }
        if (argv[1] == "decode"sv) {
            bool show_logits = false, q4 = false, q5 = false, q6 = false, workers_seen = false;
            bool q4_q8k = false, q5_q8k = false, q6_q8k = false, placement_seen = false;
            std::size_t workers = 1;
            WorkerPlacement placement = WorkerPlacement::os;
            int end = argc;
            while (end > 3) {
                if (argv[end - 1] == "--logits"sv && !show_logits) show_logits = true;
                else if (argv[end - 1] == "--q8k"sv) q4_q8k = q5_q8k = q6_q8k = true;
                else if (argv[end - 1] == "--q4-avx2"sv && !q4) q4 = true;
                else if (argv[end - 1] == "--q4-q8k"sv && !q4_q8k) q4_q8k = true;
                else if (argv[end - 1] == "--q5-avx2"sv && !q5) q5 = true;
                else if (argv[end - 1] == "--q5-q8k"sv && !q5_q8k) q5_q8k = true;
                else if (argv[end - 1] == "--q6-avx2"sv && !q6) q6 = true;
                else if (argv[end - 1] == "--q6-q8k"sv && !q6_q8k) q6_q8k = true;
                else if (!workers_seen && std::string_view(argv[end - 1]).starts_with("--workers="sv)) {
                    const std::string_view value(argv[end - 1] + 10);
                    const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), workers);
                    if (error != std::errc{} || last != value.data() + value.size() || workers == 0 || workers > 16) break;
                    workers_seen = true;
                }
                else if (!placement_seen && std::string_view(argv[end - 1]).starts_with("--placement="sv)) {
                    const std::string_view value(argv[end - 1] + 12);
                    if (value == "os"sv) placement = WorkerPlacement::os;
                    else if (value == "p"sv) placement = WorkerPlacement::p_cores;
                    else if (value == "e"sv) placement = WorkerPlacement::e_cores;
                    else break;
                    placement_seen = true;
                }
                else break;
                --end;
            }
            if (q4_q8k && q4) {
                std::cerr << "Choose one of --q4-q8k and --q4-avx2\n";
                return 2;
            }
            if (q5_q8k && q5) {
                std::cerr << "Choose one of --q5-q8k and --q5-avx2\n";
                return 2;
            }
            if (q6_q8k && q6) {
                std::cerr << "Choose one of --q6-q8k and --q6-avx2\n";
                return 2;
            }
            if (end < 4) {
                std::cerr << "Usage: ember decode MODEL.gguf TOKEN_ID... [--logits] [--q4-avx2|--q4-q8k] [--q5-avx2|--q5-q8k] [--q6-avx2|--q6-q8k] [--workers=N]\n";
                return 2;
            }
            std::vector<std::uint32_t> tokens;
            for (int i = 3; i < end; ++i) {
                const std::string_view value(argv[i]);
                std::uint32_t token{};
                const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), token);
                if (error != std::errc{} || last != value.data() + value.size()) {
                    std::cerr << "Invalid token ID: " << value << '\n';
                    return 2;
                }
                tokens.push_back(token);
            }
            try {
                auto kernels = select_kernels(q4, q5, q6);
                kernels.workers = workers;
                kernels.placement = placement;
                const bool q8k_vec = q4_q8k_avx2_available();
                kernels.q4_q8k = q4_q8k;
                kernels.q5_q8k = q5_q8k;
                kernels.q6_q8k = q6_q8k;
                if (q4_q8k) {
                    kernels.q4 = q8k_vec ? MatvecKernel::avx2 : MatvecKernel::scalar;
                    std::cerr << "Q4_K matvec uses Q8_K activations ("
                              << (q8k_vec ? "AVX2/FMA" : "scalar") << ")\n";
                }
                if (q5_q8k) {
                    kernels.q5 = q8k_vec ? MatvecKernel::avx2 : MatvecKernel::scalar;
                    std::cerr << "Q5_K matvec uses Q8_K activations ("
                              << (q8k_vec ? "AVX2/FMA" : "scalar") << ")\n";
                }
                if (q6_q8k) {
                    kernels.q6 = q8k_vec ? MatvecKernel::avx2 : MatvecKernel::scalar;
                    std::cerr << "Q6_K matvec uses Q8_K activations ("
                              << (q8k_vec ? "AVX2/FMA" : "scalar") << ")\n";
                }
                decode(argv[2], tokens, show_logits, kernels);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Decode failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "embed"sv) {
            if (argc != 4 && !(argc == 5 && argv[4] == "--values"sv)) {
                std::cerr << "Usage: ember embed MODEL.gguf TOKEN_ID [--values]\n";
                return 2;
            }
            try {
                embedding(argv[2], argv[3], argc == 5);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Embedding lookup failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "tensor-row"sv) {
            if (argc != 5 && !(argc == 6 && argv[5] == "--values"sv)) {
                std::cerr << "Usage: ember tensor-row MODEL.gguf TENSOR_NAME ROW_ID [--values]\n";
                return 2;
            }
            try {
                tensor_row(argv[2], argv[3], argv[4], argc == 6);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Tensor row lookup failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "bench-q4k"sv || argv[1] == "bench-q5k"sv || argv[1] == "bench-q6k"sv) {
            if (argc != 4) {
                std::cerr << "Usage: ember " << argv[1] << " MODEL.gguf TENSOR_NAME\n";
                return 2;
            }
            try {
                const auto format = argv[1] == "bench-q4k"sv ? Encoding::q4_k :
                                    argv[1] == "bench-q5k"sv ? Encoding::q5_k : Encoding::q6_k;
                benchmark_matvec(argv[2], argv[3], format);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Matvec benchmark failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "bench-par-q4k"sv || argv[1] == "bench-par-q5k"sv || argv[1] == "bench-par-q6k"sv) {
            if (argc != 4 && argc != 5) {
                std::cerr << "Usage: ember bench-par-q4k|bench-par-q5k|bench-par-q6k MODEL.gguf TENSOR_NAME [os|p|e]\n";
                return 2;
            }
            try {
                const auto format = argv[1] == "bench-par-q4k"sv ? Encoding::q4_k :
                    argv[1] == "bench-par-q5k"sv ? Encoding::q5_k : Encoding::q6_k;
                if (!matvec_avx2_available()) throw std::runtime_error("AVX2 is unavailable");
                char placement = 'o';
                if (argc == 5) {
                    const std::string_view requested(argv[4]);
                    if (requested == "p") placement = 'p';
                    else if (requested == "e") placement = 'e';
                    else if (requested != "os") throw std::invalid_argument("placement must be os, p or e");
                }
                benchmark_parallel_matvec(argv[2], argv[3], format, placement);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Parallel Q5_K benchmark failed: " << error.what() << '\n';
                return 1;
            }
        }
#ifdef _WIN32
        if (argv[1] == "bench-map-q5k"sv) {
            if (argc != 4) {
                std::cerr << "Usage: ember bench-map-q5k MODEL.gguf TENSOR_NAME\n";
                return 2;
            }
            try {
                benchmark_mapped_q5k(argv[2], argv[3]);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Mapped benchmark failed: " << error.what() << '\n';
                return 1;
            }
        }
#endif
        if (argv[1] == "matvec"sv) {
            if (argc != 4 && !(argc == 5 && argv[4] == "--values"sv)) {
                std::cerr << "Usage: ember matvec MODEL.gguf TENSOR_NAME [--values]\n";
                return 2;
            }
            try {
                projection(argv[2], argv[3], argc == 5);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Matrix-vector product failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "rmsnorm"sv) {
            if (argc > 4 || (argc == 4 && argv[3] != "--values"sv)) {
                std::cerr << "Usage: ember rmsnorm [WIDTH] [--values]\n";
                return 2;
            }
            std::size_t width = 2560;
            if (argc >= 3 && argv[2] != "--values"sv) {
                const std::string_view width_text(argv[2]);
                const auto [end, error] = std::from_chars(width_text.data(), width_text.data() + width_text.size(), width);
                if (error != std::errc{} || end != width_text.data() + width_text.size()) {
                    std::cerr << "RMSNorm width must be an unsigned decimal integer\n";
                    return 2;
                }
            }
            try {
                rmsnorm(width, argc >= 3 && argv[argc - 1] == "--values"sv);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "RMSNorm failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "vector-op"sv) {
            if (argc < 3 || argc > 5) {
                std::cerr << "Usage: ember vector-op multiply|silu|swiglu [WIDTH] [--values]\n";
                return 2;
            }
            std::size_t width = 2560;
            bool show_values = false;
            int width_arg = 3;
            if (argc >= 4 && argv[3] != "--values"sv) {
                const std::string_view width_text(argv[3]);
                const auto [end, error] = std::from_chars(width_text.data(), width_text.data() + width_text.size(), width);
                if (error != std::errc{} || end != width_text.data() + width_text.size()) {
                    std::cerr << "Vector width must be an unsigned decimal integer\n";
                    return 2;
                }
                width_arg = 4;
            }
            if (argc > width_arg && argv[width_arg] == "--values"sv) show_values = true;
            else if (argc > width_arg) {
                std::cerr << "Usage: ember vector-op multiply|silu|swiglu [WIDTH] [--values]\n";
                return 2;
            }
            try {
                vector_operation(argv[2], width, show_values);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "Vector operation failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] == "ffn"sv || argv[1] == "attention"sv || argv[1] == "deltanet"sv) {
            if (argc != 4 && !(argc == 5 && argv[4] == "--trace"sv)) {
                std::cerr << "Usage: ember " << argv[1] << " MODEL.gguf LAYER [--trace]\n";
                return 2;
            }
            std::uint32_t layer{};
            const std::string_view layer_text(argv[3]);
            const auto [end, error] = std::from_chars(layer_text.data(), layer_text.data() + layer_text.size(), layer);
            if (error != std::errc{} || end != layer_text.data() + layer_text.size()) {
                std::cerr << "Layer must be an unsigned decimal integer\n";
                return 2;
            }
            try {
                if (argv[1] == "ffn"sv) ffn(argv[2], layer, argc == 5);
                else if (argv[1] == "attention"sv) attention(argv[2], layer, argc == 5);
                else deltanet(argv[2], layer, argc == 5);
                return 0;
            } catch (const std::exception& error) {
                std::cerr << argv[1] << " execution failed: " << error.what() << '\n';
                return 1;
            }
        }
        if (argv[1] != "inspect"sv || (argc != 3 && !(argc == 4 && argv[3] == "--tensors"sv))) {
            if (argv[1] == "inspect"sv) print_usage(std::cerr, "inspect");
            else std::cerr << "Unknown command '" << argv[1] << "'. Run ember --help for commands.\n";
            return 2;
        }
        try {
            inspect(argv[2], argc == 4);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Inspection failed: " << error.what() << '\n';
            return 1;
        }
    }

    const auto cpu = pocketforge::detect_cpu_features();
    std::cout << "Ember CPU diagnostics\n"
              << "Logical processors: " << cpu.logical_processors << '\n'
              << "AVX2: " << (cpu.avx2 ? "available" : "unavailable") << '\n'
              << "AVX-VNNI: " << (cpu.avx_vnni ? "available" : "unavailable") << '\n';
    constexpr std::array<float, 6> weights{1, 2, 3, 4, 5, 6};
    constexpr std::array<float, 3> input{1, 2, 3};
    std::array<float, 2> output{};
    pocketforge::dense_matvec_f32(weights, input, output, 2, 3);
    std::cout << "Scalar matvec fixture: [" << output[0] << ", " << output[1] << "]\n";
    return output[0] == 14.0f && output[1] == 32.0f ? 0 : 1;
}
