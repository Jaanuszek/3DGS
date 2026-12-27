#pragma once

#include "cuda_check.cuh"
#include <utility>

template<typename T>
class DeviceBuffer
{
    public:
        DeviceBuffer() = default;

        // remove copy constructor to prevent potential double free
        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&& other) noexcept
            : ptr(std::exchange(other.ptr, nullptr)),
                count(std::exchange(other.count, 0))
        {
        }

        DeviceBuffer& operator=(DeviceBuffer&& other ) noexcept
        {
            if(this != &other)
            {
                if(ptr)
                    CUDA_CHECK(cudaFree(ptr));

                this->ptr = std::exchange(other.ptr, nullptr);
                this->count = std::exchange(other.count, 0);
            }
            return *this;
        }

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
            {
                printf("==== Destructor\n");
                CUDA_CHECK(cudaFree(ptr));
            }
        }

        T* get() const { return ptr; }

        size_t size() const { return count; }

        size_t bytes() const { return count * sizeof(T); }

        void upload(const T* src)
        {
            if(!src)
            {
                printf("Cannot upload data from nullptr!\n");
                return;
            }

            CUDA_CHECK(cudaMemcpy(ptr, src, bytes(), cudaMemcpyHostToDevice));
        }

        void download(T* dst) const
        {
            if(!dst)
            {
                printf("Cannot download data from gpu to null ptr!\n");
                return;
            }
            CUDA_CHECK(cudaMemcpy(dst, ptr, bytes(), cudaMemcpyDeviceToHost));
        }

        void resize(size_t count)
        {
            // TODO add capacity to not realloc every resize
            if(count == this->count)
                return;

            DeviceBuffer<T> temp(count);
            *this = std::move(temp);
        }

        void memset(int value)
        {
            CUDA_CHECK(cudaMemset(this->ptr, value, bytes()));
        }

    private:
        T* ptr = nullptr;
        size_t count = 0;
};
