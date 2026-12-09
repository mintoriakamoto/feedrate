// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 mintoriakamoto
// state_copy_probe.cu — is the 117 ms checkpoint the copy, or the way it copies?
//
// Measured fact this tests: the served lane spends 116.9 ms of a 246.4 ms
// prompt eval copying 149.626 MiB of recurrent state into a context
// checkpoint. That is 1.34 GB/s, roughly a thousand times under the card's
// HBM rate and twenty times under a PCIe 4.0 x16 link. A copy that slow is not
// a bandwidth result; it is a path result.
//
// Five ways to move the same buffer, on the same card, while the model is
// resident:
//
//   d2d        device to device, one call        -> the card's copy engine
//   d2h_pinned device to page-locked host        -> PCIe, best case
//   d2h_page   device to pageable host           -> PCIe, the common case
//   h2d_pinned page-locked host to device        -> the restore half
//   d2h_chunks the same bytes in 96 pieces with a sync after each
//                                                -> the per-layer save shape
//
// If d2d is ~1000x faster than the lane's 116.9 ms, the state never had to
// leave the device. If d2h_pinned is ~20x faster, the lane's save is not using
// the copy path efficiently. If d2h_chunks lands near 116.9 ms, the checkpoint
// is paying a per-layer synchronization cost and the lever is batching.
//
// build: nvcc -O3 -arch=sm_80 -o state_copy_probe state_copy_probe.cu
// run:   ./state_copy_probe [MiB] [iterations] [chunks]
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

static void ck(const char* what, cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static float time_ms(void (*body)(void*), void* arg, int iterations) {
    cudaEvent_t a, b;
    ck("event", cudaEventCreate(&a));
    ck("event", cudaEventCreate(&b));
    body(arg);                                   // warm the path once
    ck("sync", cudaDeviceSynchronize());
    ck("record", cudaEventRecord(a));
    for (int i = 0; i < iterations; ++i) body(arg);
    ck("record", cudaEventRecord(b));
    ck("sync", cudaDeviceSynchronize());
    float ms = 0.0f;
    ck("elapsed", cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iterations;
}

struct one {
    void* dst;
    void* src;
    size_t bytes;
};

static void d2d(void* p) {
    one* o = (one*)p;
    ck("d2d", cudaMemcpy(o->dst, o->src, o->bytes, cudaMemcpyDeviceToDevice));
}

static void d2h_pinned(void* p) {
    one* o = (one*)p;
    ck("d2h", cudaMemcpy(o->dst, o->src, o->bytes, cudaMemcpyDeviceToHost));
}

static void d2h_page(void* p) {
    one* o = (one*)p;
    ck("d2h", cudaMemcpy(o->dst, o->src, o->bytes, cudaMemcpyDeviceToHost));
}

static void h2d_pinned(void* p) {
    one* o = (one*)p;
    ck("h2d", cudaMemcpy(o->dst, o->src, o->bytes, cudaMemcpyHostToDevice));
}

struct many {
    void* dst;
    void* src;
    size_t chunk;     // bytes per piece
    int pieces;
};

static void d2h_chunks(void* p) {
    many* m = (many*)p;
    char* dst = (char*)m->dst;
    char* src = (char*)m->src;
    for (int i = 0; i < m->pieces; ++i) {
        ck("chunk", cudaMemcpy(dst + (size_t)i * m->chunk,
                               src + (size_t)i * m->chunk, m->chunk,
                               cudaMemcpyDeviceToHost));
        ck("chunk sync", cudaDeviceSynchronize());
    }
}

int main(int argc, char** argv) {
    size_t mib = argc > 1 ? (size_t)std::atol(argv[1]) : 150;
    int iterations = argc > 2 ? std::atoi(argv[2]) : 20;
    int pieces = argc > 3 ? std::atoi(argv[3]) : 96;

    // Fourth argument selects the device when more than one is visible.
    int device = argc > 4 ? std::atoi(argv[4]) : 0;
    cudaDeviceProp prop;
    ck("get", cudaGetDeviceProperties(&prop, device));
    ck("set", cudaSetDevice(device));

    // 149.626 MiB is the checkpoint the server prints.  Use the named size by
    // default so the numbers are comparable with the trace.
    size_t bytes = mib == 150 ? (size_t)(149.626 * 1024.0 * 1024.0)
                              : mib * 1024 * 1024;
    size_t chunk = (bytes / (size_t)pieces) & ~(size_t)255;

    void* dev_a = nullptr;
    void* dev_b = nullptr;
    void* host_pinned = nullptr;
    void* host_page = nullptr;
    ck("alloc", cudaMalloc(&dev_a, bytes));
    ck("alloc", cudaMalloc(&dev_b, bytes));
    ck("host alloc", cudaHostAlloc(&host_pinned, bytes, cudaHostAllocDefault));
    host_page = std::malloc(bytes);
    if (!host_page) { std::fprintf(stderr, "pageable alloc failed\n"); return 1; }
    ck("memset", cudaMemset(dev_a, 0x5a, bytes));

    one d2d_pair = {dev_b, dev_a, bytes};
    one down_pair = {host_pinned, dev_a, bytes};
    one page_pair = {host_page, dev_a, bytes};
    one up_pair = {dev_a, host_pinned, bytes};
    many chunked = {host_pinned, dev_a, chunk, pieces};

    // Decimal GB/s, so the column is what it says.  (MiB/s is not GB/s.)
    double gigabyte = (double)bytes / 1.0e9;
    struct { const char* name; float ms; } rows[5];

    rows[0] = {"d2d", time_ms(d2d, &d2d_pair, iterations)};
    rows[1] = {"d2h_pinned", time_ms(d2h_pinned, &down_pair, iterations)};
    rows[2] = {"d2h_pageable", time_ms(d2h_page, &page_pair, iterations)};
    rows[3] = {"h2d_pinned", time_ms(h2d_pinned, &up_pair, iterations)};
    rows[4] = {"d2h_chunks", time_ms(d2h_chunks, &chunked, iterations)};

    std::printf("%s, %.1f MiB on %s\n", prop.name, bytes / 1048576.0,
                "one card");
    std::printf("%-14s %10s %10s %8s\n", "path", "ms", "GB/s", "vs lane");
    const double lane_ms = 116.868;
    for (int i = 0; i < 5; ++i) {
        double gbps = gigabyte / (rows[i].ms / 1000.0);
        std::printf("%-14s %10.3f %10.2f %7.1fx\n", rows[i].name, rows[i].ms,
                    gbps, lane_ms / rows[i].ms);
    }
    std::printf("\nchunked: %d pieces of %.2f MiB, each followed by a sync\n",
                pieces, chunk / 1048576.0);

    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFreeHost(host_pinned);
    std::free(host_page);
    return 0;
}
