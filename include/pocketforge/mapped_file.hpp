#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace pocketforge {

// Read-only memory-mapped file view. Keeps the mapping alive across spans.
class MappedFile {
public:
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    // Returns nullptr if OS file mapping is unavailable on this platform.
    static std::shared_ptr<const MappedFile> open(const std::filesystem::path& path);

    std::uint64_t size() const noexcept { return size_; }
    std::span<const std::uint8_t> span(std::uint64_t offset, std::uint64_t bytes) const;

private:
    MappedFile() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
};

} // namespace pocketforge
