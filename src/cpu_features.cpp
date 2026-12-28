#include "pocketforge/cpu_features.hpp"
#include <thread>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif
namespace pocketforge {
CpuFeatures detect_cpu_features() noexcept {
    CpuFeatures result{};
    result.logical_processors = std::thread::hardware_concurrency();
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4]{};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf >= 7) {
        __cpuidex(regs, 1, 0);
        const bool osxsave = (regs[2] & (1 << 27)) != 0;
        const bool avx_state_enabled = osxsave && (regs[2] & (1 << 28)) &&
                                       ((_xgetbv(0) & 0x6) == 0x6);
        __cpuidex(regs, 7, 0);
        result.avx2 = avx_state_enabled && (regs[1] & (1 << 5)) != 0;
        if (regs[0] >= 1) {
            __cpuidex(regs, 7, 1);
            result.avx_vnni = avx_state_enabled && (regs[0] & (1 << 4)) != 0;
        }
    }
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf >= 7) {
        __cpuid(1, eax, ebx, ecx, edx);
        const bool osxsave = (ecx & (1u << 27)) != 0;
        std::uint32_t xcr0_low = 0, xcr0_high = 0;
        if (osxsave) {
            __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
        }
        const bool avx_state_enabled = osxsave && (ecx & (1u << 28)) &&
                                       ((xcr0_low & 0x6) == 0x6);
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        result.avx2 = avx_state_enabled && (ebx & (1u << 5)) != 0;
        if (eax >= 1) {
            __cpuid_count(7, 1, eax, ebx, ecx, edx);
            result.avx_vnni = avx_state_enabled && (eax & (1u << 4)) != 0;
        }
    }
#endif
    return result;
}
}
