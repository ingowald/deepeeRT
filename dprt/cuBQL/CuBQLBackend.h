// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dprt/Context.h"
#if DPRT_OMP
# include <omp.h>
#endif
#include <cuBQL/bvh.h>
#include <cuBQL/math/common.h>
#include <cuBQL/math/Ray.h>
#include <cuBQL/math/affine.h>
#include <cuBQL/queries/triangleData/Triangle.h>
#include <cuBQL/queries/triangleData/math/rayTriangleIntersections.h>
#include <cuBQL/traversal/rayQueries.h>

namespace dprt {
  namespace cubql_cuda {
    
    using namespace ::cuBQL;

    // using bvh3d = bvh_t<double,3>;
    using TriangleDP = cuBQL::triangle_t<double>;
    using cuBQL::affine3d;

#ifdef DPRT_EXP_SP
    using impl_scalar_t = float;
    using impl_affine_t = cuBQL::affine3f;
#else
    using impl_scalar_t = double;
    using impl_affine_t = cuBQL::affine3d;
#endif
    using impl_vec_t = cuBQL::vec_t<impl_scalar_t,3>;
    using impl_box_t = cuBQL::box_t<impl_scalar_t,3>;
    using impl_bvh_t = bvh_t<impl_scalar_t,3>;
    using impl_triangle_t = cuBQL::triangle_t<impl_scalar_t>;
    using impl_ray_t = ::cuBQL::ray_t<impl_scalar_t>;

    using impl_RayTriangleIntersection = cuBQL::RayTriangleIntersection_t<impl_scalar_t>;
    
#if DPRT_OMP
# define __dprt_global /* nothing */
    struct Kernel {
      int threadIdx;
      inline int workIdx() const { return threadIdx; }
    };
#elif defined (__CUDACC__)
# define __dprt_global __global__
    struct Kernel {
      inline __device__
      int workIdx() const { return threadIdx.x+blockIdx.x*blockDim.x; }
    };
#endif

    
    /*! an array that uploads an array (from either host or device
      memory) into a newly allocated device array, converting from
      INPUT_T to T if required, and frees that on destruction */
    template<typename T, typename INPUT_T>
    struct AutoUploadArray {
      AutoUploadArray(Context *context,
                      const INPUT_T *elements, size_t count);
      AutoUploadArray(const AutoUploadArray &other) = delete;
      AutoUploadArray &operator=(const AutoUploadArray &other) = delete;
      ~AutoUploadArray() { release(); }

      // move operator
      AutoUploadArray &operator=(AutoUploadArray &&other);

      /*! frees the device memory (if owned) and resets to empty */
      void release();
      
      const T *elements      = 0;
      size_t   count         = 0;
      bool     needsCudaFree = false;
      Context *context = 0;
    };
  
    struct CuBQLCUDABackend : public dprt::Context
    {
      CuBQLCUDABackend(int gpuID);
      virtual ~CuBQLCUDABackend() = default;

      dprt::InstanceGroup *
      createInstanceGroup(const std::vector<dprt::TrianglesGroup *> &groups,
                          const DPRTAffine *transforms) override;
    
      dprt::TriangleMesh *
      createTriangleMesh(uint64_t         userData,
                         const vec3d     *vertexArray,
                         int              vertexCount,
                         const vec3i     *indexArray,
                         int              indexCount) override;
      
      dprt::TrianglesGroup *
      createTrianglesGroup(const std::vector<dprt::TriangleMesh *> &geoms) override;
    };

    // ==================================================================
    // INLINE IMPLEMENTATION SECTION
    // ==================================================================

    template<typename T, typename INPUT_T>
    inline
    AutoUploadArray<T,INPUT_T> &
    AutoUploadArray<T,INPUT_T>::operator=(AutoUploadArray &&other)
    {
      if (this == &other) return *this;
      release();
      context = other.context;
      elements = other.elements; other.elements = 0;
      count = other.count; other.count = 0;
      needsCudaFree = other.needsCudaFree; other.needsCudaFree = false;
      return *this;
    }

#ifdef DPRT_OMP
    template<typename T, typename INPUT_T> inline
    AutoUploadArray<T,INPUT_T>::AutoUploadArray(Context *context,
                                                const INPUT_T *elements,
                                                size_t count)
      : context(context)
    {
      this->count = count;
      if (count == 0) return;
      this->elements = (T*)omp_target_alloc(count*sizeof(T),
                                            context->gpuID);
      this->needsCudaFree = true;
      if (std::is_same<T,INPUT_T>()) {
        // input may live on either host or device
        int srcDevice
          = isDevicePointer(elements) ? context->gpuID : context->hostID;
        omp_target_memcpy((void*)this->elements,(void*)elements,
                          count*sizeof(T),
                          0,0,
                          context->gpuID,
                          srcDevice);
      } else {
        // need to convert on the host; first make sure the input is
        // actually host-accessible
        std::vector<INPUT_T> input = copyToHost(elements,count);
        std::vector<T> tmp(count);
        for (size_t i=0;i<count;i++)
          tmp[i] = T(input[i]);
        omp_target_memcpy((void*)this->elements,(void*)tmp.data(),
                          count*sizeof(T),
                          0,0,
                          context->gpuID,
                          context->hostID);
      }
    }

    template<typename T, typename INPUT_T> inline
    void AutoUploadArray<T,INPUT_T>::release()
    {
      if (needsCudaFree)
        omp_target_free((void*)elements,context->gpuID);
      elements = 0;
      count = 0;
      needsCudaFree = false;
    }
#endif

#ifdef __CUDACC__
# ifndef DPRT_OMP
    template<typename T, typename INPUT_T> inline
    AutoUploadArray<T,INPUT_T>::AutoUploadArray(Context *context,
                                                const INPUT_T *elements,
                                                size_t count)
      : context(context)
    {
      this->count = count;
      if (count == 0) return;
      SetActiveGPU forDuration(context->gpuID);
      CUBQL_CUDA_SYNC_CHECK();
      cudaMalloc((void **)&this->elements,count*sizeof(T));
      this->needsCudaFree = true;
      if (std::is_same<T,INPUT_T>()) {
        cudaMemcpy((void*)this->elements,(void*)elements,count*sizeof(T),
                   cudaMemcpyDefault);
      } else {
        // need to convert on the host; first make sure the input is
        // actually host-accessible
        std::vector<INPUT_T> input = copyToHost(elements,count);
        std::vector<T> tmp(count);
        for (size_t i=0;i<count;i++)
          tmp[i] = T(input[i]);
        cudaMemcpy((void*)this->elements,(void*)tmp.data(),count*sizeof(T),
                   cudaMemcpyDefault);
      }
      CUBQL_CUDA_SYNC_CHECK();
    }

    template<typename T, typename INPUT_T> inline
    void AutoUploadArray<T,INPUT_T>::release()
    {
      if (needsCudaFree) {
        SetActiveGPU forDuration(context->gpuID);
        cudaFree((void*)elements);
      }
      elements = 0;
      count = 0;
      needsCudaFree = false;
    }
# endif
#endif
    
  }
} // ::dprt

