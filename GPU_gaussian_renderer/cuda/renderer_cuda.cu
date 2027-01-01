#include "cuda_check.cuh"
#include "renderer_cuda.cuh"
#include <glm/geometric.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <glm/trigonometric.hpp>
#include <iostream>
#include <ostream>

namespace D_GS
{
    namespace
    {
        constexpr uint32_t MAX = 255;

        constexpr uint32_t GAUSSIANS_COUNT = 1000;

        constexpr float ASPECT_RATIO = static_cast<float>(CONSTANT::WIDTH) / static_cast<float>(CONSTANT::HEIGHT);
        constexpr float NEAR = 0.1f;
        constexpr float FAR = 100.0f;
        constexpr float FOV = 120.0f;
        constexpr float cameraSpeed = 5.0f;
        constexpr float camSensitivity = 0.1f;

        bool firstMouse = true;

        float yaw = -90.0f;
        float pitch = 0.0f;

        glm::vec3 cameraPos = glm::vec3(0.0f ,0.0f, 5.0f);
        glm::vec3 cameraFront = glm::vec3(0.0f, 0.0f, -1.0f);

        const glm::vec3 targetPos = glm::vec3(0.0f ,0.0f, 0.0f);
        const glm::vec3 GLOBAL_UP = glm::vec3(0.0f, 1.0f, 0.0f);
    }

    GaussianRenderer::GaussianRenderer()
    {
        h_image.resize(CONSTANT::PIXEL_COUNT);
    }

    void GaussianRenderer::Render(Movement movement, float x_d, float y_d, double dTime)
    {
        if(gaussianSceneDirty)
        {
            auto h_gaussians = generateRandomGaussians();

            this->gc = h_gaussians.size();

            this->projMat = glm::perspective(
                glm::radians(FOV),
                ASPECT_RATIO,
                NEAR,
                FAR
            );

            // This is temp array, needed to compute covariance matrix, that will eventually
            // ends in GaussianStatic structure
            temp_gaussians.resize(this->gc);
            temp_gaussians.upload(h_gaussians.data());

            this->viewMat = glm::lookAt(cameraPos, targetPos, GLOBAL_UP);

            this->focal_x = projMat[0][0] * CONSTANT::WIDTH * 0.5f;
            this->focal_y = projMat[1][1] * CONSTANT::HEIGHT * 0.5f;

            this->tpb = std::min(128, static_cast<int>(this->gc));
            this->bpg = (this->gc + this->tpb - 1) / this->tpb;

            this->d_gs_static.resize(this->gc);
            this->d_gs_proj.resize(this->gc);
            this->d_tiles_offset.resize(this->gc);

            float* d_proj_mat_ptr = glm::value_ptr(this->projMat);
            float* d_view_mat_ptr = glm::value_ptr(this->viewMat);
            d_projMat.upload(d_proj_mat_ptr);
            d_viewMat.upload(d_view_mat_ptr);

            // TODO split this preprocess kernel, because it computes both static and projected (dynamic)
            // gaussian data, so it's not suitable to be processed one per scene
            // Because camera movement will not work.

            //
            // D_GS::preprocess<<<bpg, tpb>>>(
            //     this->focal_x, this->focal_y, CONSTANT::HEIGHT, CONSTANT::WIDTH,
            //     temp_gaussians.get(),
            //     d_gs_static.view(), d_gs_proj.view(),
            //     d_viewMat.get(), d_projMat.get(), gc
            // );

            cudaDeviceSynchronize();
            // CUDA_KERNEL_CHECK();
            gaussianSceneDirty = false;
        }

        // Mouse input
        if(x_d != 0.0f || y_d != 0.0f)
        {
            if(firstMouse)
            {
                x_d = 0.0f;
                y_d = 0.0f;
                firstMouse = false;
            }
            else
            {
                yaw += x_d * camSensitivity;
                pitch += -y_d * camSensitivity;

                // Anti gimball lock
                if(pitch > 89.0f)
                    pitch = 89.0f;
                if(pitch < -89.0f)
                    pitch = -89.0f;

                glm::vec3 dir;
                dir.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
                dir.y = sin(glm::radians(pitch));
                dir.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
                cameraFront = glm::normalize(dir);
            }
        }

        switch(movement)
        {
            case(Movement::UP):
            {
                cameraPos.y += 0.1f;
                break;
            }
            case(Movement::DOWN):
            {
                cameraPos.y -= 0.1f;
                break;
            }
            case(Movement::LEFT):
            {
                cameraPos -= glm::normalize(glm::cross(cameraFront, GLOBAL_UP)) * (float)dTime * cameraSpeed;
                break;
            }
            case(Movement::RIGHT):
            {
                cameraPos += glm::normalize(glm::cross(cameraFront, GLOBAL_UP)) * (float)dTime * cameraSpeed;
                break;
            }
            case(Movement::FORWARD):
            {
                cameraPos += cameraFront * (float)dTime * cameraSpeed;
                break;
            }
            case(Movement::BACKWARD):
            {
                cameraPos -= cameraFront * (float)dTime * cameraSpeed;
                break;
            }
            default:
                break;
        }
        this->viewMat = glm::lookAt(cameraPos, cameraPos + cameraFront, GLOBAL_UP);
        d_viewMat.upload(glm::value_ptr(this->viewMat));

        D_GS::preprocess<<<bpg, tpb>>>(
            this->focal_x, this->focal_y, CONSTANT::HEIGHT, CONSTANT::WIDTH,
            temp_gaussians.get(),
            d_gs_static.view(), d_gs_proj.view(),
            d_viewMat.get(), d_projMat.get(), gc
        );

        void *d_temp_storage = nullptr;
        size_t temp_storage_bytes_IS = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, temp_storage_bytes_IS,
            d_gs_proj.tiles_touched.get(), d_tiles_offset.get(), gc
        ));

        // second step allocate required memory
        CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes_IS));

        // Finally run inlcusive prefix sum
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            d_temp_storage, temp_storage_bytes_IS,
            d_gs_proj.tiles_touched.get(), d_tiles_offset.get(), gc
        ));

        // Last element of inclusive prefix sum contains the number of tiles in total
        // so lets copy only the last value
        uint32_t keys_size = 0;
        uint32_t total_tiles = CONSTANT::GRID_X_MAX * CONSTANT::GRID_Y_MAX;
        CUDA_CHECK(cudaMemcpy(
            &keys_size,
            &d_tiles_offset.get()[gc-1],
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost
        ));
        // if keys_szie is zero, that means there are no Gaussian-Tiles pairs
        // that means no gaussian can be rendered.
        // In that case, just render black screen.
        if(keys_size == 0)
        {
            CUDA_CHECK(cudaFree(d_temp_storage));
            d_image.memset(0);
            d_image.download(h_image.data());
            return;
        }

        d_keys_unsorted.resize(keys_size);
        d_keys_sorted.resize(keys_size);
        d_values_unsorted.resize(keys_size);
        d_values_sorted.resize(keys_size);
        // this is count of all existing tiles, not unique ones (not keys_size)
        d_tiles_range.resize(total_tiles);
        d_tiles_range.memset(0);
        // Get (unsorted) key-values arrays
        D_GS::gaussToTile<<<this->bpg, this->tpb>>>(
            CONSTANT::AABB_DIST,
            d_gs_proj.view(),
            d_tiles_offset.get(), d_keys_unsorted.get(),
            d_values_unsorted.get(), gc
        );

        CUDA_KERNEL_CHECK();

        // required size of Temp storege of radix sort
        size_t temp_storage_bytes_RS = 0;
        void *d_temp_storage_RS = nullptr;

        int tile_count_msb_idx = H_GS::get_msb_index(CONSTANT::GRID_X_MAX * CONSTANT::GRID_Y_MAX);
        tile_count_msb_idx += 1; // SortPairs expect values [beginBit, endBit) <--- !
        int end_bit = 32 + tile_count_msb_idx;

        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, temp_storage_bytes_RS,
            d_keys_unsorted.get(), d_keys_sorted.get(),
            d_values_unsorted.get(), d_values_sorted.get(),
            keys_size, 0, end_bit
        ));

        CUDA_CHECK(cudaMalloc((void**)&d_temp_storage_RS, temp_storage_bytes_RS));

        // Idea is, use exsting sort alrogithm from CUB
        // check how it works, then I will implement radix sort by myself

        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            d_temp_storage_RS, temp_storage_bytes_RS,
            d_keys_unsorted.get(), d_keys_sorted.get(),
            d_values_unsorted.get(), d_values_sorted.get(),
            keys_size, 0, end_bit
        ));

        // To synchronize asynchronous Cuda operations
        CUDA_CHECK(cudaDeviceSynchronize());

        int blocks_tiles_size = max(1, (keys_size + this->tpb - 1) / this->tpb);

        D_GS::identifyTileRanges<<<blocks_tiles_size, this->tpb>>>(
            d_keys_sorted.get(), d_tiles_range.get(),
            keys_size, total_tiles
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        int blocks_render = (CONSTANT::PIXEL_COUNT + this->tpb - 1) / this->tpb;

        cudaEvent_t start1, stop1;
        cudaEventCreate(&start1);
        cudaEventCreate(&stop1);
        cudaEventRecord(start1, 0);

        int gridX = (CONSTANT::WIDTH + CONSTANT::TILE_X - 1) / CONSTANT::TILE_X;
        int gridY = (CONSTANT::HEIGHT + CONSTANT::TILE_Y - 1) / CONSTANT::TILE_Y;
        dim3 render_grid(gridX, gridY, 1);
        dim3 render_block(CONSTANT::TILE_X, CONSTANT::TILE_Y, 1);
        D_GS::render<<<render_grid, render_block>>>(
            CONSTANT::WIDTH, CONSTANT::HEIGHT,
            d_tiles_range.get(), d_gs_static.view(),
            d_gs_proj.view(),
            d_values_sorted.get(), d_image.get(),
            keys_size
        );
        cudaEventRecord(stop1,0);
        cudaEventSynchronize(stop1);

        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start1, stop1);
        // printf("Render Time: %f ms\n", milliseconds);
        cudaEventDestroy(start1);
        cudaEventDestroy(stop1);
        CUDA_KERNEL_CHECK();

        this->d_image.download(h_image.data());
        CUDA_CHECK(cudaFree(d_temp_storage));
        CUDA_CHECK(cudaFree(d_temp_storage_RS));
    }

    std::vector<Gaussian> GaussianRenderer::generateRandomGaussians()
    {
        std::random_device rd;
        // std::mt19937 gen(rd());
        std::mt19937 gen(12345);

        std::uniform_real_distribution<float> dist_x(-10.0f, 10.0f);
        std::uniform_real_distribution<float> dist_y(-10.0f, 10.0f);
        std::uniform_real_distribution<float> dist_z(-30.0f, -5.0f);
        std::uniform_real_distribution<float> dist_color(0.0f, 1.0f);
        std::uniform_real_distribution<float> dist_opacity(0.0f, 1.0f);
        std::vector<Gaussian> h_gaussians;
        h_gaussians.reserve(GAUSSIANS_COUNT);

        for(uint32_t i = 0; i < GAUSSIANS_COUNT; i++)
        {
            h_gaussians.emplace_back(Gaussian{
                    .rotation = make_float4(1.0f, 0.0f, 0.0f, 0.0f),
                    .mean3d = make_float3(dist_x(gen), dist_y(gen), dist_z(gen)),
                    .scale = make_float3(1.0f, 1.0f, 1.0f),
                    .color = make_float3(dist_color(gen), dist_opacity(gen), dist_color(gen)),
                    .opacity = dist_opacity(gen)
                }
            );
        }
        return h_gaussians;
    }

    void renderPPM(std::shared_ptr<H_GS::Renderer> renderer)
    {
        std::random_device rd;
        std::mt19937 gen(rd());

        std::uniform_real_distribution<float> dist_x(-10.0f, 10.0f);
        std::uniform_real_distribution<float> dist_y(-10.0f, 10.0f);
        std::uniform_real_distribution<float> dist_z(-30.0f, -5.0f);
        std::uniform_real_distribution<float> dist_color(0.0f, 1.0f);
        std::uniform_real_distribution<float> dist_opacity(0.0f, 1.0f);

        std::vector<Gaussian> h_gaussians;
        h_gaussians.reserve(GAUSSIANS_COUNT);

        for(uint32_t i = 0; i < GAUSSIANS_COUNT; i++)
        {
            h_gaussians.emplace_back(Gaussian{
                    .rotation = make_float4(1.0f, 0.0f, 0.0f, 0.0f),
                    .mean3d = make_float3(dist_x(gen), dist_y(gen), dist_z(gen)),
                    .scale = make_float3(1.0f, 1.0f, 1.0f),
                    .color = make_float3(dist_color(gen), dist_opacity(gen), dist_color(gen)),
                    .opacity = dist_opacity(gen)
                }
            );
        }

        size_t gc = h_gaussians.size();

        glm::mat4 projMat = glm::perspective(
            glm::radians(FOV),
            ASPECT_RATIO,
            NEAR,
            FAR
        );

        const float FOCAL_X = projMat[0][0] * CONSTANT::WIDTH * 0.5f;
        const float FOCAL_Y = projMat[1][1] * CONSTANT::HEIGHT * 0.5f;

        glm::mat4 viewMat = glm::lookAt(cameraPos, targetPos, GLOBAL_UP);

        std::vector<H_GS::pixel>& img = renderer->getImage();

        pixel* d_image = nullptr;

        Gaussian* d_gaussians = nullptr;
        float* d_cov3Ds = nullptr;
        float3* d_cov2Ds = nullptr;
        float3* d_inv_cov = nullptr;
        float2* d_pix_mean = nullptr;
        float* d_depth = nullptr;
        float* d_proj_mat = nullptr;
        float* d_view_mat = nullptr;
        uint32_t* d_tiles_touched = nullptr;
        uint32_t* d_tiles_offset = nullptr;
        uint64_t* d_keys_unsorted = nullptr;
        uint64_t* d_keys_sorted = nullptr;
        uint32_t* d_values_unsorted = nullptr;
        uint32_t* d_values_sorted = nullptr;
        uint2* d_tiles_range = nullptr;

        size_t ele_num = img.size();

        uint32_t image_size = static_cast<uint32_t>(ele_num);
        size_t image_bytes = ele_num * sizeof(pixel);


        size_t gaussian_size = gc * sizeof(D_GS::Gaussian);
        size_t gs_float_size = gc * sizeof(float);
        size_t gs_float2_size = gc * sizeof(float2);
        size_t gs_float3_size = gc * sizeof(float3);
        size_t gs_uint32_size = gc * sizeof(uint32_t);
        size_t inv_cov_size = gc * sizeof(float3);
        size_t mat4x4_size_f = 16 * sizeof(float);

        nvtx3::range_handle h = nvtx3::start_range("First CudaMalloc batch", nvtx3::rgb{127,255,0});

        CUDA_CHECK(cudaMalloc((void**)&d_image, image_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d_gaussians, gaussian_size));

        CUDA_CHECK(cudaMalloc((void**)&d_cov3Ds, gs_float_size * 6));
        CUDA_CHECK(cudaMalloc((void**)&d_cov2Ds, gs_float3_size));
        CUDA_CHECK(cudaMalloc((void**)&d_inv_cov, inv_cov_size));
        CUDA_CHECK(cudaMalloc((void**)&d_pix_mean, gs_float2_size));
        CUDA_CHECK(cudaMalloc((void**)&d_depth, gs_float_size));
        CUDA_CHECK(cudaMalloc((void**)&d_proj_mat, mat4x4_size_f));
        CUDA_CHECK(cudaMalloc((void**)&d_view_mat, mat4x4_size_f));
        CUDA_CHECK(cudaMalloc((void**)&d_tiles_touched, gs_uint32_size));
        CUDA_CHECK(cudaMalloc((void**)&d_tiles_offset, gs_uint32_size));

        nvtx3::end_range(h);

        CUDA_CHECK(cudaMemcpy(d_image, img.data(), image_bytes, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(d_gaussians, h_gaussians.data(), gaussian_size, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_proj_mat, glm::value_ptr(projMat), mat4x4_size_f, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_view_mat, glm::value_ptr(viewMat), mat4x4_size_f, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemset(d_cov3Ds, 0, gs_float_size));
        CUDA_CHECK(cudaMemset(d_cov2Ds, 0, gs_float3_size));
        CUDA_CHECK(cudaMemset(d_inv_cov, 0, inv_cov_size));
        CUDA_CHECK(cudaMemset(d_pix_mean, 0, gs_float2_size));
        CUDA_CHECK(cudaMemset(d_depth, 0, gs_float_size));
        CUDA_CHECK(cudaMemset(d_tiles_touched, 0, gs_uint32_size));

        int threads = std::min(128, static_cast<int>(gc));

        int blocks_preprocess = (gc + threads - 1) / threads;

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start, 0);
        D_GS::preprocess<<<blocks_preprocess, threads>>>(
            FOCAL_X, FOCAL_Y, CONSTANT::HEIGHT, CONSTANT::WIDTH,
            d_gaussians, d_cov3Ds, d_cov2Ds,
            d_inv_cov, d_pix_mean, d_depth,
            d_tiles_touched,
            d_view_mat, d_proj_mat, gc);
        cudaEventRecord(stop,0);
        cudaEventSynchronize(stop);

        CUDA_KERNEL_CHECK();

        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        printf("Preprocess Time: %f ms\n", milliseconds);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Prefix sum of tiles touched [8, 1, 2, 3] -> [8, 9, 11, 14]
        void *d_temp_storage = nullptr;
        // required size of Inclusive Sum
        size_t temp_storage_bytes_IS = 0;
        // first step get required size of temp_storage_bytes
        // first argument should be nullptr to determine that
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, temp_storage_bytes_IS,
            d_tiles_touched, d_tiles_offset, gc
        ));

        // second step allocate required memory
        CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes_IS));

        // Finally run inlcusive prefix sum
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            d_temp_storage, temp_storage_bytes_IS,
            d_tiles_touched, d_tiles_offset, gc
        ));

        // Last element of inclusive prefix sum contains the number of tiles in total
        // so lets copy only the last value
        uint32_t keys_size = 0;
        uint32_t total_tiles = CONSTANT::GRID_X_MAX * CONSTANT::GRID_Y_MAX;
        CUDA_CHECK(cudaMemcpy(
            &keys_size,
            &d_tiles_offset[gc-1],
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost
        ));

        nvtx3::range_handle h2 = nvtx3::start_range("Second CudaMalloc batch", nvtx3::rgb{0,255,0});

        CUDA_CHECK(cudaMalloc((void**)&d_keys_unsorted, keys_size * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc((void**)&d_keys_sorted, keys_size * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc((void**)&d_values_unsorted, keys_size * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc((void**)&d_values_sorted, keys_size * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc((void**)&d_tiles_range, keys_size * sizeof(uint2)));

        nvtx3::end_range(h2);

        // Get (unsorted) key-values arrays
        D_GS::gaussToTile<<<blocks_preprocess, threads>>>(
            CONSTANT::AABB_DIST,
            d_depth, d_cov2Ds, d_pix_mean,
            d_tiles_offset, d_keys_unsorted,
            d_values_unsorted, gc
        );

        CUDA_KERNEL_CHECK();

        // required size of Temp storege of radix sort
        size_t temp_storage_bytes_RS = 0;
        void *d_temp_storage_RS = nullptr;

        int tile_count_msb_idx = H_GS::get_msb_index(CONSTANT::GRID_X_MAX * CONSTANT::GRID_Y_MAX);
        tile_count_msb_idx += 1; // SortPairs expect values [beginBit, endBit) <--- !
        int end_bit = 32 + tile_count_msb_idx;

        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, temp_storage_bytes_RS,
            d_keys_unsorted, d_keys_sorted,
            d_values_unsorted, d_values_sorted,
            keys_size, 0, end_bit
        ));

        CUDA_CHECK(cudaMalloc((void**)&d_temp_storage_RS, temp_storage_bytes_RS));

        // Idea is, use exsting sort alrogithm from CUB
        // check how it works, then I will implement radix sort by myself

        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            d_temp_storage_RS, temp_storage_bytes_RS,
            d_keys_unsorted, d_keys_sorted,
            d_values_unsorted, d_values_sorted,
            keys_size, 0, end_bit
        ));

        // To synchronize asynchronous Cuda operations
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_temp_storage));

        int blocks_tiles_size = (keys_size + threads - 1) / threads;

        D_GS::identifyTileRanges<<<blocks_tiles_size, threads>>>(d_keys_sorted, d_tiles_range, keys_size, total_tiles);
        CUDA_CHECK(cudaDeviceSynchronize());

        int blocks_render = (ele_num + threads - 1) / threads;

        cudaEvent_t start1, stop1;
        cudaEventCreate(&start1);
        cudaEventCreate(&stop1);
        cudaEventRecord(start1, 0);

        int gridX = (CONSTANT::WIDTH + CONSTANT::TILE_X - 1) / CONSTANT::TILE_X;
        int gridY = (CONSTANT::HEIGHT + CONSTANT::TILE_Y - 1) / CONSTANT::TILE_Y;
        dim3 render_grid(gridX, gridY, 1);
        dim3 render_block(CONSTANT::TILE_X, CONSTANT::TILE_Y, 1);
        D_GS::render<<<render_grid, render_block>>>(
            CONSTANT::WIDTH, CONSTANT::HEIGHT,
            d_tiles_range, d_gaussians,
            d_pix_mean, d_inv_cov,
            d_values_sorted, d_image
        );
        cudaEventRecord(stop1,0);
        cudaEventSynchronize(stop1);

        milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start1, stop1);
        printf("Render Time: %f ms\n", milliseconds);
        cudaEventDestroy(start1);
        cudaEventDestroy(stop1);
        CUDA_KERNEL_CHECK();

        CUDA_CHECK(cudaMemcpy(img.data(), d_image, image_bytes, cudaMemcpyDeviceToHost));

        // renderer.saveToPPM("image.ppm");

        CUDA_CHECK(cudaFree(d_image));
        CUDA_CHECK(cudaFree(d_gaussians));
        CUDA_CHECK(cudaFree(d_cov3Ds));
        CUDA_CHECK(cudaFree(d_cov2Ds));
        CUDA_CHECK(cudaFree(d_inv_cov));
        CUDA_CHECK(cudaFree(d_pix_mean));
        CUDA_CHECK(cudaFree(d_depth));
        CUDA_CHECK(cudaFree(d_tiles_touched));
        CUDA_CHECK(cudaFree(d_tiles_offset));
        CUDA_CHECK(cudaFree(d_keys_unsorted));
        CUDA_CHECK(cudaFree(d_keys_sorted));
        CUDA_CHECK(cudaFree(d_values_unsorted));
        CUDA_CHECK(cudaFree(d_values_sorted));
        CUDA_CHECK(cudaFree(d_tiles_range));
        CUDA_CHECK(cudaFree(d_proj_mat));
        CUDA_CHECK(cudaFree(d_view_mat));
        CUDA_CHECK(cudaFree(d_temp_storage_RS));
    }
}
