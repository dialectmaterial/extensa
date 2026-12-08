#pragma once

#include "extensa/core/memory.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <utility>

namespace extensa {

// Device-side Programmatic Dependent Launch (PDL) synchronization & trigger helpers.
// Compile-time guarded for Hopper/Blackwell (__CUDA_ARCH__ >= 900) and CUDA 12.x/13.x.
// On older architectures (sm_86/sm_89), both compile to zero instructions.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Host-side PDL-aware kernel launcher.
// Uses cudaLaunchKernelEx with cudaLaunchAttributeProgrammaticStreamSerialization when
// CUDART_VERSION >= 12000 and runtime compute capability >= 9.0 (and EXTENSA_PDL != 0).
// Falls back cleanly to standard <<<>>> launch otherwise.
template <typename KernelFn, typename... Args>
inline bool pdl_launch(const char* name,
                       std::string& err,
                       KernelFn kernel,
                       dim3 grid,
                       dim3 block,
                       size_t dynamic_smem,
                       cudaStream_t stream,
                       Args&&... args) {
    cudaError_t e = cudaSuccess;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (pdl_enabled()) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;

        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = dynamic_smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;

        e = cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
    } else
#endif
    {
        kernel<<<grid, block, dynamic_smem, stream>>>(std::forward<Args>(args)...);
        e = cudaGetLastError();
    }
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa
