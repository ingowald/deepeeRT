// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dprt/dprt.h"
#include "cuBQL/math/box.h"
#include "cuBQL/math/linear.h"
#include <cuda_runtime.h>

#include <vector>
#include <map>
#include <memory>
#include <string>
#include <iostream>

namespace dprt {
  using namespace ::cuBQL;

  /*! helper class that sets the active cuda device to the given gpuID
      for the lifetime of this class, and restores it to whatever it
      was after that variable dies */
  struct SetActiveGPU {
    SetActiveGPU(int gpuID) { cudaGetDevice(&savedActive); cudaSetDevice(gpuID); }
    ~SetActiveGPU() { cudaSetDevice(savedActive); }
    int savedActive = -1;
  };

  /*! the hit test of dprtTrace_OpenMC() (see there): whether a
      candidate hit at distance t on a surface with the given
      userData (front material in the upper, back material in the
      lower 32 bits) gets accepted, given the ray's material, whether
      the ray hits the surface from its front side, and the distance
      to the closest hit accepted so far */
  template<typename T>
  inline __cubql_both
  bool openMCAcceptHit(uint64_t surfaceMaterials, bool fromFront,
                       int rayMaterial, bool properlyEmbedded,
                       T t, T tHit)
  {
    const int frontMaterial = (int)(int32_t)(uint32_t)(surfaceMaterials >> 32);
    const int backMaterial  = (int)(int32_t)(uint32_t)(surfaceMaterials & 0xffffffffull);
    const int leaving  = fromFront ? frontMaterial : backMaterial;
    const int entering = fromFront ? backMaterial  : frontMaterial;
    if (properlyEmbedded)
      return entering != rayMaterial && t < tHit;
    if (rayMaterial == DPRT_VOID_MATERIAL)
      return entering != DPRT_VOID_MATERIAL && t <= tHit;
    if (leaving == rayMaterial && t <= tHit)
      return true;
    if (leaving == DPRT_VOID_MATERIAL && entering != rayMaterial && t < tHit)
      return true;
    return false;
  }

  inline __cubql_both float abst(float f)   { return (f < 0.f) ? -f : f; }
  inline __cubql_both double abst(double f) { return (f < 0. ) ? -f : f; }

  template<typename T>
  bool isDevicePointer(T *ptr)
  {
    cudaPointerAttributes attributes = {};
    // do NOT check for error: in CUDA<10, passing a host pointer will
    // actually create a cuda error, so let's just call and then
    // ignore/clear the error
    cudaPointerGetAttributes(&attributes,(const void *)ptr);
    cudaGetLastError();
      
    return attributes.devicePointer != 0;
  }

  /*! returns a host-side copy of 'count' elements of 'src', where
      'src' may be either a host or a device pointer */
  template<typename T>
  std::vector<T> copyToHost(const T *src, size_t count)
  {
    std::vector<T> result(count);
    if (count)
      cudaMemcpy((void*)result.data(),(const void*)src,count*sizeof(T),
                 cudaMemcpyDefault);
    return result;
  }

} // ::dprt
