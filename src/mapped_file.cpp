#include "pocketforge/mapped_file.hpp"

#include <limits>
#include <stdexcept>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace pocketforge {

struct MappedFile::Impl {
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    void* view = nullptr;

    ~Impl() {
        if (view) UnmapViewOfFile(view);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
#endif
};

MappedFile::~MappedFile() = default;

std::shared_ptr<const MappedFile> MappedFile::open(const std::filesystem::path& path) {
#ifdef _WIN32
    auto mapped = std::shared_ptr<MappedFile>(new MappedFile());
    mapped->impl_ = std::make_unique<Impl>();
    mapped->impl_->file = CreateFileW(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (mapped->impl_->file == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot open model file for mapping");

    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(mapped->impl_->file, &file_size) || file_size.QuadPart <= 0)
        throw std::runtime_error("cannot query mapped model file size");
    mapped->size_ = static_cast<std::uint64_t>(file_size.QuadPart);
    if (mapped->size_ > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("mapped model file exceeds process address space");

    mapped->impl_->mapping = CreateFileMappingW(
        mapped->impl_->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapped->impl_->mapping)
        throw std::runtime_error("CreateFileMappingW failed");

    mapped->impl_->view = MapViewOfFile(mapped->impl_->mapping, FILE_MAP_READ, 0, 0, 0);
    if (!mapped->impl_->view)
        throw std::runtime_error("MapViewOfFile failed");

    mapped->data_ = static_cast<const std::uint8_t*>(mapped->impl_->view);
    return mapped;
#else
    (void)path;
    return nullptr;
#endif
}

std::span<const std::uint8_t> MappedFile::span(std::uint64_t offset, std::uint64_t bytes) const {
    if (offset > size_ || bytes > size_ - offset ||
        bytes > std::numeric_limits<std::size_t>::max())
        throw std::out_of_range("mapped file span exceeds file bounds");
    return {data_ + static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes)};
}

} // namespace pocketforge
