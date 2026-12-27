#pragma once
#include <memory>
#include <vector>
#include <random>
#include "gaussian.cuh"
#include "device_pointer.cuh"
#include "gaussian_static.cuh"
#include "gaussian_projected.cuh"
#include <glm/detail/qualifier.hpp>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cub/cub.cuh>
#include <curand_kernel.h>

#include "helpers.cuh"
#include "cuda_check.cuh"
#include "camera.hpp"

#include "defines.hpp"
#include "ppm.hpp"
#include "renderer.hpp"

#include "nvtx3/nvtx3.hpp"


#include "cpu_helpers.hpp"

namespace D_GS
{
    void renderPPM(std::shared_ptr<H_GS::Renderer> renderer);

    // Dynamic Gaussian data required to project it on the screen
    // It will change every frame (unless no movement is involved)
//     struct GaussianProjected
//     {
//         float3 *cov2D;
//         float3 *inv_sigma;
//         float2 *pix_mean;
//         float *depth;
//         uint32_t *tiles_touched; // needed here?
//
//         size_t count;
//     };

    class GaussianRenderer
    {
        public:
            GaussianRenderer();

            void Render(Movement movement);

            const std::vector<D_GS::pixel> getImage() const { return h_image; }

        private:
            std::vector<Gaussian> generateRandomGaussians();
        private:

            // If scene need gaussian preprocessing this flag will be set to true
            bool gaussianSceneDirty = true;

            size_t gc{}; // Gaussian count

            GaussianStatic d_gs_static;
            GaussianProjected d_gs_proj;

            glm::vec3 tempCameraPos = glm::vec3(0.0f, 0.0f, 5.0f);

            glm::mat4 projMat;
            glm::mat4 viewMat;
            DeviceBuffer<D_GS::pixel> d_image = DeviceBuffer<D_GS::pixel>(CONSTANT::PIXEL_COUNT);
            DeviceBuffer<float> d_projMat = DeviceBuffer<float>(16);
            DeviceBuffer<float> d_viewMat = DeviceBuffer<float>(16);
            DeviceBuffer<uint32_t> d_tiles_offset;
            DeviceBuffer<uint64_t> d_keys_unsorted;
            DeviceBuffer<uint64_t> d_keys_sorted;
            DeviceBuffer<uint32_t> d_values_unsorted;
            DeviceBuffer<uint32_t> d_values_sorted;
            DeviceBuffer<uint2> d_tiles_range;

            DeviceBuffer<Gaussian> temp_gaussians;

            float focal_x, focal_y;

            int tpb, bpg;

            // Image data stored in host memory
            // Ultimately, I want to have image data on GPU, to get rid of
            // CPU <-> GPU data copy overhead
            std::vector<D_GS::pixel> h_image;
    };
}
