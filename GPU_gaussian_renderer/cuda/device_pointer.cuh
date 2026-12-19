#pragma once

#include "cuda_check.cuh"

template<typename T>
class DeviceBuffer
{
    public:
        DeviceBuffer() = default;

        // remove copy constructor to prevent potential double free
        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer operator=(const DeviceBuffer&) = delete;

        explicit DeviceBuffer(size_t count) : count(count)
        {
            if(count > 0)
            {
                CUDA_CHECK(cudaMalloc((void **)&ptr, count * sizeof(T)));
            }
        }

        ~DeviceBuffer()
        {
            if(ptr)
                CUDA_CHECK(cudaFree(ptr));
        }

        T* get() const { return ptr; }

        size_t size() const { return count; }

        size_t bytes() const { return count * sizeof(T); }

        void upload(const T* src)
        {
            CUDA_CHECK(cudaMemcpy(ptr, src, bytes(), cudaMemcpyHostToDevice));
        }

        void download(T* dst) const
        {
            CUDA_CHECK(cudaMemcpy(dst, ptr, bytes(), cudaMemcpyDeviceToHost));
        }

    private:
        T* ptr = nullptr;
        size_t count = 0;
};
