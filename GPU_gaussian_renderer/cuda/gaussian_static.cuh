#pragma once

#include "device_pointer.cuh"

struct GaussianStaticView
{
    float *cov3D; // 6 elements per gaussain, since 3d cov can be represented by 6 values
    float3 *pos;
    float3 *color;
    float *opacity;
    size_t count;
};

class GaussianStatic{
    public:
        GaussianStatic() = default;
        explicit GaussianStatic(size_t count):
            pos(count), color(count), opacity(count),
            cov3D(count * 6), count(count)
        {
        }

        void resize(size_t count)
        {
            if(count == this->count)
                return;

            cov3D.resize(6 * count);
            pos.resize(count);
            opacity.resize(count);
            color.resize(count);
            this->count = count;
        }

        GaussianStaticView view()
        {
            return{
                .cov3D = cov3D.get(),
                .pos = pos.get(),
                .color = color.get(),
                .opacity = opacity.get(),
                .count = this->count
            };
        }

        size_t size() const
        {
            return this->count;
        }

        DeviceBuffer<float3> pos;
        DeviceBuffer<float3> color;
        DeviceBuffer<float> opacity;
        DeviceBuffer<float> cov3D;

    private:
      size_t count = 0;
};
