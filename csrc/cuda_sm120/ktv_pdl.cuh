#pragma once

#include <cuda_runtime.h>

/*
 * Blackwell SM120 / Hopper SM90+ Programmatic Dependent Launch (PDL).
 * Allows dependent kernels in the same stream / CUDA Graph to overlap their
 * prologue (index setup, weight pointer math, static preloads) with the
 * predecessor kernel's tail wave before synchronizing on global writes.
 */

__device__ __forceinline__ void ktv_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void ktv_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFunc, typename... Args>
inline cudaError_t ktv_launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args
) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;

    return cudaLaunchKernelEx(&config, kernel, args...);
}
