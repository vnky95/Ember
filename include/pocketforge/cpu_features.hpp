#pragma once
#include <cstdint>
namespace pocketforge {
struct CpuFeatures { bool avx2 = false; bool avx_vnni = false; unsigned logical_processors = 0; };
[[nodiscard]] CpuFeatures detect_cpu_features() noexcept;
}