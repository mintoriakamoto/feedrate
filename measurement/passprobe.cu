// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 mintoriakamoto
// passprobe.cu — is 41 % of HBM the card, or the kernel?
//
// Measured fact this tests: the lane reads its 16,994,361,344 bytes of weights
// in 26.58 ms = 639 GB/s, against a 1.56 TB/s HBM spec. Every configuration
// knob tried (CUDA graphs, fusion, MMQ_PREC, op-offload, poll, ubatch) moved
// that by under 2 % except ubatch, which moved acceptance instead.
//
// Three measurements, same 16.994 GB buffer:
//   one     one kernel over the whole buffer        -> peak read bandwidth
//   serial  the buffer cut into 651 dependent launches -> the layer chain
//   wide    same, but 4x the blocks per launch      -> occupancy sensitivity
//
// If `one` lands near 1.5 TB/s and `serial` lands near 639 GB/s, the lane is
// paying launch+dependency cost, not bandwidth, and a fused/persistent kernel
// is worth a 2x. If `one` also lands near 639 GB/s, the card's real read
// ceiling is 639 and the only remaining lever is reading fewer bytes.
//
// build: nvcc -O3 -arch=sm_80 -o passprobe passprobe.cu
// run:   ./passprobe [GB] [iterations]
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHUNKS 651   // kernels in one decode step of the 27B model (770 tensors,
                     // 651 of them matvec-sized; see GGUF tensor table)

static void ck(const char* what, cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "FATAL %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

__global__ void read_buf(const float4* __restrict__ p, long n4, float* sink) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long stride = (long)gridDim.x * blockDim.x;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; i < n4; i += stride) {
        float4 v = p[i];
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    // never true for finite data; keeps the loads from being optimised away
    if (a.x + a.y + a.z + a.w == 1.2345678e30f) sink[0] = a.x;
}

int main(int argc, char** argv) {
    double gb = argc > 1 ? atof(argv[1]) : 16.994361344;
    int iters = argc > 2 ? atoi(argv[2]) : 20;

    int dev = 0;
    cudaDeviceProp prop;
    ck("cudaGetDeviceProperties", cudaGetDeviceProperties(&prop, dev));
    int sm = prop.multiProcessorCount;
    int clk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
    printf("device: %s  SMs=%d  SM clock=%.0f MHz\n", prop.name, sm, clk / 1000.0);

    long bytes = (long)(gb * 1e9);
    bytes -= bytes % 16;
    long n4 = bytes / 16;
    printf("buffer: %.3f GB (%ld float4)\n", bytes / 1e9, n4);

    float4* buf = nullptr;
    ck("cudaMalloc", cudaMalloc(&buf, bytes));
    float* sink = nullptr;
    ck("cudaMalloc sink", cudaMalloc(&sink, 64));
    ck("memset", cudaMemset(buf, 0x3c, bytes));

    const int threads = 256;
    const int blocks_wide = sm * 32;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // warm the device out of any idle clock state
    read_buf<<<blocks_wide, threads>>>(buf, n4, sink);
    ck("warmup", cudaDeviceSynchronize());

    // ---- one ---------------------------------------------------------------
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++)
        read_buf<<<blocks_wide, threads>>>(buf, n4, sink);
    cudaEventRecord(e1);
    ck("one", cudaEventSynchronize(e1));
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    double per = ms / iters;
    printf("one     %8.3f ms  %7.1f GB/s  (1 kernel over the whole buffer)\n",
           per, bytes / (per / 1000.0) / 1e9);

    // ---- serial: CHUNKS dependent launches ---------------------------------
    long per_chunk = n4 / CHUNKS;
    long rem = n4 - per_chunk * CHUNKS;
    int blocks_chunk = sm * 8;
    // warm chunk path
    for (int c = 0; c < 8; c++)
        read_buf<<<blocks_chunk, threads>>>(buf + c * per_chunk, per_chunk, sink);
    ck("warm chunk", cudaDeviceSynchronize());

    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) {
        for (int c = 0; c < CHUNKS; c++) {
            long n = per_chunk + (c == CHUNKS - 1 ? rem : 0);
            read_buf<<<blocks_chunk, threads>>>(buf + (long)c * per_chunk, n, sink);
        }
    }
    cudaEventRecord(e1);
    ck("serial", cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms, e0, e1);
    per = ms / iters;
    printf("serial  %8.3f ms  %7.1f GB/s  (%d dependent kernels, %.2f MB each)\n",
           per, bytes / (per / 1000.0) / 1e9, CHUNKS, bytes / 1e6 / CHUNKS);

    // ---- serial but wider launches ----------------------------------------
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) {
        for (int c = 0; c < CHUNKS; c++) {
            long n = per_chunk + (c == CHUNKS - 1 ? rem : 0);
            read_buf<<<blocks_wide, threads>>>(buf + (long)c * per_chunk, n, sink);
        }
    }
    cudaEventRecord(e1);
    ck("serial wide", cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms, e0, e1);
    per = ms / iters;
    printf("serial* %8.3f ms  %7.1f GB/s  (same, %d blocks per launch)\n",
           per, bytes / (per / 1000.0) / 1e9, blocks_wide);

    printf("\ninterpretation:\n");
    printf("  one >> serial  -> launch/dependency cost; fuse the layer chain\n");
    printf("  one == serial  -> memory ceiling; only fewer bytes help\n");
    return 0;
}
