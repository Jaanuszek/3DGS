#pragma once
#include <memory>
#include <vector>
#include "renderer.hpp"
#include "ppm.hpp"
#include "device_pointer.cuh"
#include "gaussian.cuh"
#include <glm/detail/qualifier.hpp>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace D_GS
{
    void renderPPM(std::shared_ptr<H_GS::Renderer> renderer);

    // Static Gaussian data that will not change each frame
    struct GaussianStatic
    {
        // 6 elements per gaussian
        float *cov3D; // 3d covariance that contains rotation and scale
        float3 *pos;
        float *opacity;
        float *col;

        size_t count;
    };

    // Dynamic Gaussian data required to project it on the screen
    // It will change every frame (unless no movement is involved)
    struct GaussianProjected
    {
        float3 *cov2D;
        float3 *inv_sigma;
        float2 *pix_mean;
        float *depth;
        uint32_t *tiles_touched; // needed here?

        size_t count;
    };

    class GaussianRenderer
    {
        public:
            GaussianRenderer();

            void Render();

            const std::vector<H_GS::pixel> getImage() const { return h_image; }

        private:
            std::vector<Gaussian> generateRandomGaussians();
        private:

            // If scene need gaussian preprocessing this flag will be set to true
            bool gaussianSceneDirty = true;

            size_t gc{}; // Gaussian count

            DeviceBuffer<GaussianStatic> gaussians;

            glm::mat4 projMat;

            float focal_x, focal_y;

            // Image data stored in host memory
            // Ultimately, I want to have image data on GPU, to get rid of
            // CPU <-> GPU data copy overhead
            std::vector<H_GS::pixel> h_image;
    };
}
