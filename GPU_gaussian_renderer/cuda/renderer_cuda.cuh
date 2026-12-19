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
        float cov[6]; // 3d covariance that contains rotation and scale
        float3 pos;
        float opacity;
        float col;
    };

    // Dynamic Gaussian data required to project it on the screen
    // It will change every frame (unless no movement is involved)
    struct GaussianProjected
    {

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

            DevicePointer<GaussianStatic> gaussians;

            glm::mat4 projMat;

            // Image data stored in host memory
            // Ultimately, I want to have image data on GPU, to get rid of
            // CPU <-> GPU data copy overhead
            std::vector<H_GS::pixel> h_image;
    };
}
