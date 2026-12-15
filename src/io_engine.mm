#include "macflash/io_engine.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace macflash {

// -----------------------------------------------------------------------------
// Cold Test File Generation & Sentinel Verification
// -----------------------------------------------------------------------------

bool create_cold_test_file(const std::string& path, size_t size_bytes) {
    if (size_bytes == 0 || (size_bytes % kPageSize) != 0) {
        std::fprintf(stderr, "create_cold_test_file: size_bytes must be a non-zero multiple of 4096\n");
        return false;
    }

    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        std::perror("create_cold_test_file open");
        return false;
    }

    // Set F_NOCACHE BEFORE writing so macOS does not leave the file warm in UBC page cache.
    if (::fcntl(fd, F_NOCACHE, 1) < 0) {
        std::perror("create_cold_test_file fcntl(F_NOCACHE)");
        ::close(fd);
        return false;
    }

    constexpr size_t kChunkBytes = 4 * 1024 * 1024; // 4 MiB aligned chunks
    void* raw_chunk = nullptr;
    if (::posix_memalign(&raw_chunk, kPageSize, kChunkBytes) != 0 || raw_chunk == nullptr) {
        ::close(fd);
        return false;
    }
    uint8_t* chunk = static_cast<uint8_t*>(raw_chunk);

    size_t written_total = 0;
    uint64_t page_idx = 0;
    while (written_total < size_bytes) {
        size_t to_write = std::min(kChunkBytes, size_bytes - written_total);
        size_t num_pages = to_write / kPageSize;
        for (size_t p = 0; p < num_pages; ++p) {
            uint64_t* p64 = reinterpret_cast<uint64_t*>(chunk + p * kPageSize);
            uint64_t tag = expected_page_tag(page_idx);
            p64[0] = tag;
            // Fill interior lightly (deterministic non-zero pattern to prevent APFS zero-page compression)
            for (size_t w = 1; w < (kPageSize / sizeof(uint64_t)) - 1; ++w) {
                p64[w] = tag ^ (static_cast<uint64_t>(w) * 0xBF58476D1CE4E5B9ULL);
            }
            p64[(kPageSize / sizeof(uint64_t)) - 1] = ~tag;
            ++page_idx;
        }

        size_t chunk_off = 0;
        while (chunk_off < to_write) {
            ssize_t w = ::write(fd, chunk + chunk_off, to_write - chunk_off);
            if (w <= 0) {
                std::perror("create_cold_test_file write");
                std::free(raw_chunk);
                ::close(fd);
                return false;
            }
            chunk_off += static_cast<size_t>(w);
        }
        written_total += to_write;
    }

    ::fsync(fd);
    std::free(raw_chunk);
    ::close(fd);
    return true;
}

bool verify_page_buffer(const void* buf, uint64_t file_offset, size_t size_bytes) {
    if ((file_offset % kPageSize) != 0 || (size_bytes % kPageSize) != 0) {
        return false;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(buf);
    uint64_t base_page = file_offset / kPageSize;
    size_t num_pages = size_bytes / kPageSize;
    constexpr size_t kLastWord = (kPageSize / sizeof(uint64_t)) - 1;

    for (size_t p = 0; p < num_pages; ++p) {
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr + p * kPageSize);
        uint64_t tag = expected_page_tag(base_page + p);
        if (p64[0] != tag || p64[kLastWord] != ~tag) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// FixedLRUCache
// -----------------------------------------------------------------------------

FixedLRUCache::FixedLRUCache(size_t max_bytes) : max_bytes_(max_bytes) {}

bool FixedLRUCache::get(uint64_t key, void* dst, size_t size_bytes) {
    if (max_bytes_ == 0) {
        ++misses_;
        return false;
    }
    auto it = map_.find(key);
    if (it == map_.end() || it->second->data.size() != size_bytes) {
        ++misses_;
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    std::memcpy(dst, it->second->data.data(), size_bytes);
    ++hits_;
    return true;
}

void FixedLRUCache::put(uint64_t key, const void* src, size_t size_bytes) {
    if (max_bytes_ == 0 || size_bytes > max_bytes_) {
        return;
    }
    auto it = map_.find(key);
    if (it != map_.end()) {
        current_bytes_ -= it->second->data.size();
        it->second->data.assign(static_cast<const uint8_t*>(src),
                                static_cast<const uint8_t*>(src) + size_bytes);
        current_bytes_ += size_bytes;
        lru_.splice(lru_.begin(), lru_, it->second);
    } else {
        while (current_bytes_ + size_bytes > max_bytes_ && !lru_.empty()) {
            const Entry& victim = lru_.back();
            current_bytes_ -= victim.data.size();
            map_.erase(victim.key);
            lru_.pop_back();
        }
        Entry e;
        e.key = key;
        e.data.assign(static_cast<const uint8_t*>(src),
                      static_cast<const uint8_t*>(src) + size_bytes);
        lru_.push_front(std::move(e));
        map_[key] = lru_.begin();
        current_bytes_ += size_bytes;
    }
}

void FixedLRUCache::clear() {
    lru_.clear();
    map_.clear();
    current_bytes_ = 0;
}

// -----------------------------------------------------------------------------
// MmapBackend
// -----------------------------------------------------------------------------

MmapBackend::~MmapBackend() {
    close();
}

bool MmapBackend::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::perror("MmapBackend open");
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        std::perror("MmapBackend fstat");
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    mapped_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        mapped_ = nullptr;
        std::perror("MmapBackend mmap");
        close();
        return false;
    }
    ::madvise(mapped_, file_size_, MADV_RANDOM);
    return true;
}

void MmapBackend::close() {
    if (mapped_ != nullptr) {
        ::munmap(mapped_, file_size_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
}

bool MmapBackend::load_batch_sync(const std::vector<ReadRequest>& requests, void* dst_base) {
    if (mapped_ == nullptr) return false;
    const uint8_t* src_base = static_cast<const uint8_t*>(mapped_);
    uint8_t* dst = static_cast<uint8_t*>(dst_base);
    for (const auto& req : requests) {
        if (req.file_offset + req.size_bytes > file_size_) return false;
        std::memcpy(dst + req.dst_offset, src_base + req.file_offset, req.size_bytes);
    }
    return true;
}

void MmapBackend::advise_dontneed(uint64_t offset, size_t length) {
    if (mapped_ != nullptr && offset + length <= file_size_) {
        ::madvise(static_cast<uint8_t*>(mapped_) + offset, length, MADV_DONTNEED);
    }
}

// -----------------------------------------------------------------------------
// DirectPreadBackend (F_NOCACHE + Persistent Worker Pool + Optional LRU Cache)
// -----------------------------------------------------------------------------

DirectPreadBackend::DirectPreadBackend(size_t num_threads, size_t lru_budget_bytes)
    : num_threads_(std::max<size_t>(1, num_threads)) {
    if (lru_budget_bytes > 0) {
        cache_ = std::make_unique<FixedLRUCache>(lru_budget_bytes);
    }
    workers_.reserve(num_threads_);
    for (size_t i = 0; i < num_threads_; ++i) {
        workers_.emplace_back(&DirectPreadBackend::worker_loop, this);
    }
}

DirectPreadBackend::~DirectPreadBackend() {
    close();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

bool DirectPreadBackend::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::perror("DirectPreadBackend open");
        return false;
    }
    if (::fcntl(fd_, F_NOCACHE, 1) < 0) {
        std::perror("DirectPreadBackend fcntl(F_NOCACHE)");
        close();
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        std::perror("DirectPreadBackend fstat");
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    if (cache_) cache_->clear();
    return true;
}

void DirectPreadBackend::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
}

void DirectPreadBackend::worker_loop() {
    uint64_t seen_gen = 0;
    while (true) {
        std::shared_ptr<BatchState> batch;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || generation_ != seen_gen; });
            if (stop_) return;
            seen_gen = generation_;
            batch = current_batch_;
        }
        if (!batch) continue;

        const size_t total = batch->total;

        while (true) {
            size_t i = batch->next.fetch_add(1, std::memory_order_relaxed);
            if (i >= total) break;
            const ReadRequest& req = (*batch->reqs)[(*batch->indices)[i]];
            uint8_t* dst_base = batch->dst;
            size_t got = 0;
            bool ok = true;
            while (got < req.size_bytes) {
                ssize_t r = ::pread(fd_,
                                    dst_base + req.dst_offset + got,
                                    req.size_bytes - got,
                                    static_cast<off_t>(req.file_offset + got));
                if (r <= 0) {
                    ok = false;
                    break;
                }
                got += static_cast<size_t>(r);
            }
            if (!ok) {
                batch->ok.store(false, std::memory_order_relaxed);
            }
            if (batch->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }
}

bool DirectPreadBackend::load_batch_sync(const std::vector<ReadRequest>& requests, void* dst_base) {
    if (fd_ < 0) return false;
    uint8_t* dst = static_cast<uint8_t*>(dst_base);

    std::vector<size_t> miss_indices;
    miss_indices.reserve(requests.size());

    if (cache_) {
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto& req = requests[i];
            if (!cache_->get(req.file_offset, dst + req.dst_offset, req.size_bytes)) {
                miss_indices.push_back(i);
            }
        }
    } else {
        for (size_t i = 0; i < requests.size(); ++i) {
            miss_indices.push_back(i);
        }
    }

    if (miss_indices.empty()) {
        return true;
    }

    if (miss_indices.size() == 1 || num_threads_ == 1) {
        for (size_t idx : miss_indices) {
            const auto& req = requests[idx];
            size_t got = 0;
            while (got < req.size_bytes) {
                ssize_t r = ::pread(fd_,
                                    dst + req.dst_offset + got,
                                    req.size_bytes - got,
                                    static_cast<off_t>(req.file_offset + got));
                if (r <= 0) return false;
                got += static_cast<size_t>(r);
            }
        }
    } else {
        auto batch = std::make_shared<BatchState>();
        batch->reqs = &requests;
        batch->indices = &miss_indices;
        batch->dst = dst;
        batch->total = miss_indices.size();
        batch->next.store(0, std::memory_order_relaxed);
        batch->remaining.store(miss_indices.size(), std::memory_order_relaxed);
        batch->ok.store(true, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(mu_);
            current_batch_ = batch;
            ++generation_;
        }
        cv_work_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return batch->remaining.load(std::memory_order_acquire) == 0; });
            current_batch_.reset();
        }
        if (!batch->ok.load(std::memory_order_relaxed)) {
            return false;
        }
    }

    if (cache_) {
        for (size_t idx : miss_indices) {
            const auto& req = requests[idx];
            cache_->put(req.file_offset, dst + req.dst_offset, req.size_bytes);
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// MetalIOBackend (Apple Metal 3 MTLIOCommandQueue + MTLSharedEvent)
// -----------------------------------------------------------------------------

struct MetalIOBackend::Impl {
    id<MTLDevice> device = nil;
    id<MTLIOCommandQueue> io_queue = nil;
    id<MTLIOFileHandle> file_handle = nil;
};

MetalIOBackend::MetalIOBackend(size_t lru_budget_bytes)
    : impl_(std::make_unique<Impl>()) {
    if (lru_budget_bytes > 0) {
        cache_ = std::make_unique<FixedLRUCache>(lru_budget_bytes);
    }
}

MetalIOBackend::~MetalIOBackend() {
    close();
}

bool MetalIOBackend::open(void* mtl_device, const std::string& path) {
    close();
    if (mtl_device == nullptr) return false;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) {
            std::perror("MetalIOBackend stat");
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);

        NSError* err = nil;
        MTLIOCommandQueueDescriptor* desc = [[MTLIOCommandQueueDescriptor alloc] init];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityHigh;
        desc.maxCommandBufferCount = 64;
        desc.maxCommandsInFlight = 64;

        id<MTLIOCommandQueue> q = [dev newIOCommandQueueWithDescriptor:desc error:&err];
        if (!q) {
            std::fprintf(stderr, "MetalIOBackend: failed to create MTLIOCommandQueue: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        id<MTLIOFileHandle> handle = [dev newIOFileHandleWithURL:url error:&err];
        if (!handle) {
            std::fprintf(stderr, "MetalIOBackend: failed to open MTLIOFileHandle: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        impl_->device = dev;
        impl_->io_queue = q;
        impl_->file_handle = handle;
        if (cache_) cache_->clear();
        return true;
    }
}

void MetalIOBackend::close() {
    @autoreleasepool {
        impl_->file_handle = nil;
        impl_->io_queue = nil;
        impl_->device = nil;
    }
    file_size_ = 0;
}

bool MetalIOBackend::load_batch_sync(const std::vector<ReadRequest>& requests, void* dst_mtl_buffer) {
    if (!impl_->io_queue || !impl_->file_handle || dst_mtl_buffer == nullptr) {
        return false;
    }

    @autoreleasepool {
        id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_mtl_buffer;
        uint8_t* cpu_ptr = static_cast<uint8_t*>([dst_buf contents]);

        std::vector<size_t> miss_indices;
        miss_indices.reserve(requests.size());
        if (cache_ && cpu_ptr != nullptr) {
            for (size_t i = 0; i < requests.size(); ++i) {
                const auto& req = requests[i];
                if (!cache_->get(req.file_offset, cpu_ptr + req.dst_offset, req.size_bytes)) {
                    miss_indices.push_back(i);
                }
            }
        } else {
            for (size_t i = 0; i < requests.size(); ++i) {
                miss_indices.push_back(i);
            }
        }

        if (miss_indices.empty()) {
            return true;
        }

        id<MTLIOCommandBuffer> cmd = [impl_->io_queue commandBuffer];
        for (size_t idx : miss_indices) {
            const auto& req = requests[idx];
            [cmd loadBuffer:dst_buf
                     offset:req.dst_offset
                       size:req.size_bytes
               sourceHandle:impl_->file_handle
         sourceHandleOffset:req.file_offset];
        }
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status != MTLIOStatusComplete) {
            std::fprintf(stderr, "MetalIOBackend: load_batch_sync failed status=%ld err=%s\n",
                         static_cast<long>(cmd.status),
                         cmd.error ? [[cmd.error localizedDescription] UTF8String] : "none");
            return false;
        }

        if (cache_ && cpu_ptr != nullptr) {
            for (size_t idx : miss_indices) {
                const auto& req = requests[idx];
                cache_->put(req.file_offset, cpu_ptr + req.dst_offset, req.size_bytes);
            }
        }
        return true;
    }
}

bool MetalIOBackend::enqueue_load_async(const std::vector<ReadRequest>& requests,
                                        void* dst_mtl_buffer,
                                        void* mtl_shared_event,
                                        uint64_t signal_value) {
    return enqueue_load_async_after_event(
        requests, dst_mtl_buffer, nullptr, 0, mtl_shared_event, signal_value);
}

bool MetalIOBackend::enqueue_load_async_after_event(const std::vector<ReadRequest>& requests,
                                                    void* dst_mtl_buffer,
                                                    void* wait_event,
                                                    uint64_t wait_value,
                                                    void* signal_event,
                                                    uint64_t signal_value) {
    if (!impl_->io_queue || !impl_->file_handle || dst_mtl_buffer == nullptr) {
        return false;
    }

    @autoreleasepool {
        id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_mtl_buffer;
        id<MTLIOCommandBuffer> cmd = [impl_->io_queue commandBuffer];

        if (wait_event != nullptr) {
            id<MTLSharedEvent> w_ev = (__bridge id<MTLSharedEvent>)wait_event;
            [cmd waitForEvent:w_ev value:wait_value];
        }

        for (const auto& req : requests) {
            [cmd loadBuffer:dst_buf
                     offset:req.dst_offset
                       size:req.size_bytes
               sourceHandle:impl_->file_handle
         sourceHandleOffset:req.file_offset];
        }

        if (signal_event != nullptr) {
            id<MTLSharedEvent> s_ev = (__bridge id<MTLSharedEvent>)signal_event;
            [cmd signalEvent:s_ev value:signal_value];
        }

        [cmd commit];
        return true;
    }
}

} // namespace macflash
