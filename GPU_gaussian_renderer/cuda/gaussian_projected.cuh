#pragma once

#include "device_pointer.cuh"

struct GaussianProjectedView
{
    float3 *cov2D;
    float3 *inv_sigma;
    float2 *pix_mean;
    float *depth;
    uint32_t *tiles_touched; // needed here?

    size_t count;
};

class GaussianProjected{
    public:
        GaussianProjected() = default;
        explicit GaussianProjected(size_t count):
            cov2D(count), inv_sigma(count), pix_mean(count),
            depth(count), tiles_touched(count), count(count)
        {
        }

        void resize(size_t count)
        {
            if(count == this->count)
                return;

            cov2D.resize(count);
            inv_sigma.resize(count);
            pix_mean.resize(count);
            depth.resize(count);
            tiles_touched.resize(count);
            this->count = count;
        }

        GaussianProjectedView view()
        {
            return{
                .cov2D = cov2D.get(),
                .inv_sigma = inv_sigma.get(),
                .pix_mean = pix_mean.get(),
                .depth = depth.get(),
                .tiles_touched = tiles_touched.get(),
                .count = this->count
            };
        }

        size_t size() const
        {
            return this->count;
        }

        DeviceBuffer<float3> cov2D;
        DeviceBuffer<float3> inv_sigma;
        DeviceBuffer<float2> pix_mean;
        DeviceBuffer<float> depth;
        DeviceBuffer<uint32_t> tiles_touched;

    private:
      size_t count = 0;
};
