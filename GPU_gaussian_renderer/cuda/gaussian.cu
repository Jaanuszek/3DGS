#include "gaussian.cuh"
#include "helpers.cuh"
#include "ppm.hpp"
#include <glm/matrix.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace D_GS
{
    __global__ void preprocess(
        const float f_x, const float f_y,
        const uint32_t H, const uint32_t W,
        Gaussian* gaussians,
        float* cov3Ds,
        float3* cov2Ds,
        float3* inv_sigma,
        float2* pix_mean,
        float* depth,
        uint32_t* tiles_touched,
        const float *viewMat,
        const float *projMat,
        const int gc)
    {
        int idx = threadIdx.x + blockDim.x * blockIdx.x;

        if(idx >= gc)
            return;

        Gaussian gs = gaussians[idx];

        // 0. Multiply gaussian mean by proj and view matrix
        // 1.Check if point is in frustum if not return early
        // 2. compute 3D covariance
        // 3. Compute Jacobian
        // 4. Compute 2D covariance (in view space)
        // 5. Compute inverse sigma (to be able to compute final gaussian density)
        // 6. compute projected mean to pixel
        // 6.5 change projected point from homogenous to cartesian cords
        // 7. Store necessary data in global memory
        // 7.1 invSigma (inv 2D covariance mat)
        // 7.2 mean_pixel (as float2 -> x,y)
        // 8. Compute and save number of tiles touched by this particular gaussian

        // 0.
        // glm::vec4 pointCam = *viewMat * glm::vec4(gs.mean3d, 1.0f);
        // glm::vec4 pointProj = *projMat * pointCam;
        float4 pointCam = transform_point4(viewMat, gs.mean3d);
        float4 pointProj = transform_point4(projMat, pointCam);

        tiles_touched[idx] = 0;

        // 1.
        if(!in_frustum(gs.mean3d, viewMat, projMat))
            return;

        // 2.
        // * 6 because this cov3Ds pointer holds 6 floats
        // that desribes 3d covariance matrix
        float* cov3D = cov3Ds + idx * 6;
        computeCov3D(gs.scale, gs.rotation, cov3D);

        // 3, 4.
        float3 cov2D = computeCov2D(
            gs.mean3d, cov3D,
            viewMat, f_x, f_y
        );

        // 5.
        // it actually stores result in global memory
        float3* cov_inv = inv_sigma + idx;
        computeInvSigma(cov2D, *cov_inv);

        // 6.5
        // p_proj is in cartesian cords (3D not 4D)
        float3 p_proj = hom2Cart(pointProj);

        // 6.
        float2 mean_pix = make_float2(
          ndc2Pix(p_proj.x, W),
          ndc2Pix_inv(p_proj.y, H)
        );

        // 8.
        TileRange t_range = getRect(CONSTANT::AABB_DIST, cov2D, mean_pix);
        uint32_t t_touched = (t_range.t_max.x - t_range.t_min.x) * (t_range.t_max.y - t_range.t_min.y);
        if(t_touched == 0)
            return; // return before saving anything to memory since this gaussian will be irrelevant

        //7.
        cov2Ds[idx] = cov2D;
        depth[idx] = -pointCam.z; // it has to be positive value (due to float->uint32_t reinterpret)
        pix_mean[idx] = mean_pix;
        tiles_touched[idx] = t_touched;
    }

    __global__ void preprocess(
        const float f_x, const float f_y,
        const uint32_t H, const uint32_t W,
        Gaussian* gaussians,
        GaussianStaticView gaussianStatic,
        GaussianProjectedView gaussianProj,
        const float *viewMat,
        const float *projMat,
        const int gc)
    {
        int idx = threadIdx.x + blockDim.x * blockIdx.x;

        if(idx >= gc)
            return;

        // TODO change Gaussian structure to SoA
        Gaussian gs = gaussians[idx];
        gaussianStatic.color[idx] = gs.color;
        gaussianStatic.opacity[idx] = gs.opacity;


        // 0. Multiply gaussian mean by proj and view matrix
        // 1.Check if point is in frustum if not return early
        // 2. compute 3D covariance
        // 3. Compute Jacobian
        // 4. Compute 2D covariance (in view space)
        // 5. Compute inverse sigma (to be able to compute final gaussian density)
        // 6. compute projected mean to pixel
        // 6.5 change projected point from homogenous to cartesian cords
        // 7. Store necessary data in global memory
        // 7.1 invSigma (inv 2D covariance mat)
        // 7.2 mean_pixel (as float2 -> x,y)
        // 8. Compute and save number of tiles touched by this particular gaussian

        // 0.
        // glm::vec4 pointCam = *viewMat * glm::vec4(gs.mean3d, 1.0f);
        // glm::vec4 pointProj = *projMat * pointCam;
        float4 pointCam = transform_point4(viewMat, gs.mean3d);
        float4 pointProj = transform_point4(projMat, pointCam);

        // tiles_touched[idx] = 0;
        gaussianProj.tiles_touched[idx] = 0;

        // 1.
        if(!in_frustum(gs.mean3d, viewMat, projMat))
            return;

        // 2.
        // Swapping it from row-major to column-major memory layout
        // to have coalesced memory access
        // so instead of storing covariance like this:
        // G1 [a] [b] [c] G2 [a][b][c]
        // Now I will have
        // G1 G2
        // [a][a]
        // [b][b]
        // [c][c]
        computeCov3D_CM(gs.scale, gs.rotation, gaussianStatic.cov3D, idx, gaussianStatic.count);

        // 3, 4.
        float3 cov2D = computeCov2D_CM(
            gs.mean3d, gaussianStatic.cov3D,
            viewMat, f_x, f_y,
            idx, gaussianStatic.count
        );

        // 5.
        // it actually stores result in global memory
        float3* cov_inv = gaussianProj.inv_sigma + idx;
        computeInvSigma(cov2D, *cov_inv);

        // 6.5
        // p_proj is in cartesian cords (3D not 4D)
        float3 p_proj = hom2Cart(pointProj);

        // 6.
        float2 mean_pix = make_float2(
            ndc2Pix(p_proj.x, W),
            ndc2Pix_inv(p_proj.y, H)
        );

        // 8.
        TileRange t_range = getRect(CONSTANT::AABB_DIST, cov2D, mean_pix);
        uint32_t t_touched = (t_range.t_max.x - t_range.t_min.x) * (t_range.t_max.y - t_range.t_min.y);
        if(t_touched == 0)
            return; // return before saving anything to memory since this gaussian will be irrelevant

        //7.
        gaussianProj.cov2D[idx] = cov2D;
        gaussianProj.depth[idx] = -pointCam.z; // it has to be positive value (due to float->uint32_t reinterpret)
        gaussianProj.pix_mean[idx] = mean_pix;
        gaussianProj.tiles_touched[idx] = t_touched;
    }

    // gauss idx (value)  to tile_id + depth (key)
    __global__ void gaussToTile(
        const float dist,
        const float* depth,
        const float3* cov2D,
        const float2* mean_pix,
        const uint32_t* offsets,
        uint64_t* keys_unsorted, // (uint32_t)TILE_ID | (uint32_t)DEPTH
        uint32_t* values_unsorted, // idx
        const int gc
    )
    {
        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if(idx >= gc)
            return;

        float local_depth = depth[idx];

        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        TileRange tiles_range = getRect(dist, cov2D[idx], mean_pix[idx]);

        const uint32_t minX = max((uint32_t)0, tiles_range.t_min.x);
        const uint32_t maxX = min(CONSTANT::GRID_X_MAX, tiles_range.t_max.x);
        const uint32_t minY = max((uint32_t)0, tiles_range.t_min.y);
        const uint32_t maxY = min(CONSTANT::GRID_Y_MAX, tiles_range.t_max.y);

        for(int y = minY; y < maxY; y++)
        {
            for(int x = minX; x < maxX; x++)
            {
                uint64_t key = y * CONSTANT::GRID_X_MAX + x;
                key <<= 32; // shift 32 bites to left

                // float to uint reintepretation works only for positive values
                // I forgot if depth in my code is positive or not
                // in case of issues, go back here! <--------------------

                // key |= *((uint33_t*)&depth[idx]); // pointer reintepret float -> uint32_t
                key |= __float_as_uint(local_depth); // cuda intrinsic
                keys_unsorted[off] = key; // uncoalesced
                values_unsorted[off] = idx; // uncoalesced
                off++;
            }
        }
    }

    __global__ void gaussToTile(
        const float dist,
        GaussianProjectedView gs_projected,
        const uint32_t* offsets,
        uint64_t* keys_unsorted, // (uint32_t)TILE_ID | (uint32_t)DEPTH
        uint32_t* values_unsorted, // idx
        const int gc
    )
    {
        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if(idx >= gc)
            return;

        if(gs_projected.tiles_touched[idx] == 0)
            return;

        float local_depth = gs_projected.depth[idx];

        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        TileRange tiles_range = getRect(dist, gs_projected.cov2D[idx], gs_projected.pix_mean[idx]);

        const uint32_t minX = max((uint32_t)0, tiles_range.t_min.x);
        const uint32_t maxX = min(CONSTANT::GRID_X_MAX, tiles_range.t_max.x);
        const uint32_t minY = max((uint32_t)0, tiles_range.t_min.y);
        const uint32_t maxY = min(CONSTANT::GRID_Y_MAX, tiles_range.t_max.y);

        for(int y = minY; y < maxY; y++)
        {
            for(int x = minX; x < maxX; x++)
            {
                uint64_t key = y * CONSTANT::GRID_X_MAX + x;
                key <<= 32; // shift 32 bites to left

                // float to uint reintepretation works only for positive values
                // I forgot if depth in my code is positive or not
                // in case of issues, go back here! <--------------------

                // key |= *((uint32_t*)&depth[idx]); // pointer reintepret float -> uint32_t
                key |= __float_as_uint(local_depth); // cuda intrinsic
                keys_unsorted[off] = key; // uncoalesced
                values_unsorted[off] = idx; // uncoalesced
                off++;
            }
        }
    }

    // identify tile ranges
    // Get Info regarding what is the range of given Tile_ID
    // in key_sorted array.
    // f.e:
    // key_sorted = (uint32_t)[Tile_ID](uint32_t)[depth]
    // key_sorted = [ 20213, 20214, 20216, 21321, 21567]
    // Tile_ID_20 = {0,3}
    // Tile_ID_21 = {3, 4}
    //
    // ranges contains values [begin, end)
    __global__ void identifyTileRanges(uint64_t* key_sorted, uint2* ranges, int keys_size, int total_tiles)
    {
        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if(idx >= keys_size)
            return;

        uint32_t curr_key = key_sorted[idx] >> 32;
        if(curr_key >= total_tiles)
        {
            return;
        }
        // first record will always be equal to 0
        if(idx == 0)
        {
            ranges[curr_key].x = 0;
        }
        else
        {
            uint32_t prev_key = key_sorted[idx - 1] >> 32;
            // if curr key is different than prev, that means
            // we identified next TileID
            if(curr_key != prev_key)
            {
                ranges[prev_key].y = idx;
                ranges[curr_key].x = idx;
            }
        }

        if(idx == (keys_size - 1))
        {
            ranges[curr_key].y = keys_size;
        }

    }

    __global__ void render(
        int W, int H,
        const uint2* ranges,
        const Gaussian* gaussians,
        const float2* pix_mean,
        const float3* inv_cov,
        const uint32_t* values_sorted,
        pixel* image
    )
    {
        const int BLOCK_SIZE = CONSTANT::TILE_X * CONSTANT::TILE_Y;

        const int thread_x = blockDim.x * blockIdx.x + threadIdx.x;
        const int thread_y = blockDim.y * blockIdx.y + threadIdx.y;
        const int idx = thread_y * W + thread_x; // global idx of image

        uint2 pix_min = {
            blockIdx.x * CONSTANT::TILE_X,
            blockIdx.y * CONSTANT::TILE_Y
        };

        uint2 pix_max = {
            min(pix_min.x + CONSTANT::TILE_X, W),
            max(pix_min.y + CONSTANT::TILE_Y, H)
        };

        uint2 pix = {
            pix_min.x + threadIdx.x,
            pix_min.y + threadIdx.y
        };

        // if pix is out of pixel range, then return
        if(pix.x >= W || pix.y >= H)
        {
            return;
        }

        int tile_idx = blockIdx.y * gridDim.x + blockIdx.x;
        uint2 range = ranges[tile_idx];

        // how many gaussians are assigned to this tile
        int gaussAssigned = range.y - range.x;

        float2 p(pix.x + 0.5f, pix.y + 0.5f);
        float3 C = make_float3(0,0,0);
        float T = 1.0f;

        // for each pixel iterate through every gaussian assigned to this tile
        for(int g = range.x ; g < range.y; g++)
        {
            // gaussian ID -- Next step - shared memory
            const uint32_t g_id = values_sorted[g];
            const float2 g_mean = pix_mean[g_id];
            const float3 g_inv_cov = inv_cov[g_id];
            const Gaussian gauss = gaussians[g_id];

            glm::mat2 g_inv_cov_m = glm::mat2(
                g_inv_cov.x, g_inv_cov.y,
                g_inv_cov.y, g_inv_cov.z
            );

            float* inv_cov_m_p = glm::value_ptr(g_inv_cov_m);

            const float2 d = make_float2(
                p.x - g_mean.x,
                p.y - g_mean.y
            );

            float q = dot(d, mat2_mul_vec2(inv_cov_m_p, d));
            float density = expf(-0.5f * q);
            float alpha = min(0.99f, density * gauss.opacity);

            if(alpha < 1.0f / 255.0f)
                continue;

            const float cr = gauss.color.x;
            const float cg = gauss.color.y;
            const float cb = gauss.color.z;

            const float weight = T * alpha;

            C.x += cr * weight;
            C.y += cg * weight;
            C.z += cb * weight;

            T *= (1.0f - alpha);
            if(T < 0.0001f)
                break;
        }
        C = clamp_norm(C);

        image[idx].r = static_cast<uint8_t>(C.x * 255.0f);
        image[idx].g = static_cast<uint8_t>(C.y * 255.0f);
        image[idx].b = static_cast<uint8_t>(C.z * 255.0f);
    }

    __global__ void render(
        int W, int H,
        const uint2* ranges,
        GaussianStaticView gs_static,
        GaussianProjectedView gs_proj,
        const uint32_t* values_sorted,
        pixel* image, uint32_t total_tiles
    )
    {
        if(total_tiles == 0)
            return;
        const int BLOCK_SIZE = CONSTANT::TILE_X * CONSTANT::TILE_Y;

        const int thread_x = blockDim.x * blockIdx.x + threadIdx.x;
        const int thread_y = blockDim.y * blockIdx.y + threadIdx.y;
        const int idx = thread_y * W + thread_x; // global idx of image

        uint2 pix_min = {
            blockIdx.x * CONSTANT::TILE_X,
            blockIdx.y * CONSTANT::TILE_Y
        };

        uint2 pix_max = {
            min(pix_min.x + CONSTANT::TILE_X, W),
            max(pix_min.y + CONSTANT::TILE_Y, H)
        };

        uint2 pix = {
            pix_min.x + threadIdx.x,
            pix_min.y + threadIdx.y
        };

        // if pix is out of pixel range, then return
        if(pix.x >= W || pix.y >= H)
        {
            return;
        }

        int tile_idx = blockIdx.y * gridDim.x + blockIdx.x;
        // assert(tile_idx > total_tiles);
        uint2 range = ranges[tile_idx];

        // how many gaussians are assigned to this tile
        int gaussAssigned = range.y - range.x;

        float2 p(pix.x + 0.5f, pix.y + 0.5f);
        float3 C = make_float3(0,0,0);
        float T = 1.0f;

        // for each pixel iterate through every gaussian assigned to this tile
        for(uint32_t g = range.x ; g < range.y; g++)
        {
            if(g >= total_tiles)
                assert(false);

            const uint32_t g_id = values_sorted[g];
            const float2 g_mean = gs_proj.pix_mean[g_id];
            const float3 g_inv_cov = gs_proj.inv_sigma[g_id];

            glm::mat2 g_inv_cov_m = glm::mat2(
                g_inv_cov.x, g_inv_cov.y,
                g_inv_cov.y, g_inv_cov.z
            );

            float* inv_cov_m_p = glm::value_ptr(g_inv_cov_m);

            const float2 d = make_float2(
                p.x - g_mean.x,
                p.y - g_mean.y
            );

            float q = dot(d, mat2_mul_vec2(inv_cov_m_p, d));
            float density = expf(-0.5f * q);
            float alpha = min(0.99f, density * gs_static.opacity[g_id]);

            if(alpha < 1.0f / 255.0f)
            {
                continue;
            }

            const float cr = gs_static.color[g_id].x;
            const float cg = gs_static.color[g_id].y;
            const float cb = gs_static.color[g_id].z;
            const float weight = T * alpha;

            C.x += cr * weight;
            C.y += cg * weight;
            C.z += cb * weight;

            T *= (1.0f - alpha);
            if(T < 0.0001f)
                break;
        }
        C = clamp_norm(C);

        image[idx].r = static_cast<uint8_t>(C.x * 255.0f);
        image[idx].g = static_cast<uint8_t>(C.y * 255.0f);
        image[idx].b = static_cast<uint8_t>(C.z * 255.0f);
    }


    __device__ bool in_frustum(
        const float3& pos,
        const float* viewMat,
        const float* projMat
    )
    {
        // 0. Transfer gauss pos from world cords to clip space
        //      0.5 cameraSpace = pos * viewMat -> clipSpace = cameraSpace * projMat
        // 1. check if point lies in  frustum
        // 1.1 |xc| <= wc
        // 1.2 |yc| <= wc
        // 1.3 |zc| <= wc
        // 1.4 wc > 0

        // glm is column - major, therefore MAT * POINT is a proper order
        float4 pointCam = transform_point4(viewMat, pos);
        float4 pointProj = transform_point4(projMat, pointCam);

        bool isVisible = pointProj.w > 0.0f && // to not divide by zero in perspective division
            pointProj.z >= -pointProj.w && // near
            pointProj.z <= pointProj.w && // far
            pointProj.x >= -pointProj.w && pointProj.x <= pointProj.w &&
            pointProj.y >= -pointProj.w && pointProj.y <= pointProj.w;

        if(isVisible)
        {
            return true;
        }

        return false;
    }

    __device__ void computeCov3D(const float3& scale, const float4& rotation, float* cov3D)
    {
        glm::mat3 scale_m = glm::mat3(1.0f);
        scale_m[0][0] = scale.x;
        scale_m[1][1] = scale.y;
        scale_m[2][2] = scale.z;

        float4 q = rotation;
        const float w = q.x;
        const float x = q.y;
        const float y = q.z;
        const float z = q.w;

        // TODO normalize this quaternion
        glm::mat3 R = glm::mat3(
            1.0f - 2.0f * (y*y + z*z), 2.0f*(x*y + z*w), 2*(x*z - y*w),
            2.0f*(x*y - z*w), 1.0f-2.0f*(x*x + z*z), 2*(y*z+x*w),
            2.0f*(x*z + y*w), 2*(y*z - x*w), 1.0f - 2.0f*(x*x + y*y)
        );

        glm::mat3 Sigma = R * scale_m * glm::transpose(scale_m) * glm::transpose(R);

        cov3D[0] = Sigma[0][0];
        cov3D[1] = Sigma[0][1];
        cov3D[2] = Sigma[0][2];
        cov3D[3] = Sigma[1][1];
        cov3D[4] = Sigma[1][2];
        cov3D[5] = Sigma[2][2];
    }


    __device__ void computeCov3D_CM(
        const float3& scale,
        const float4& rotation,
        float* cov3D,
        size_t i,
        size_t N
    )
    {
        glm::mat3 scale_m = glm::mat3(1.0f);
        scale_m[0][0] = scale.x;
        scale_m[1][1] = scale.y;
        scale_m[2][2] = scale.z;

        float4 q = rotation;
        const float w = q.x;
        const float x = q.y;
        const float y = q.z;
        const float z = q.w;

        // TODO normalize this quaternion
        glm::mat3 R = glm::mat3(
            1.0f - 2.0f * (y*y + z*z), 2.0f*(x*y + z*w), 2*(x*z - y*w),
            2.0f*(x*y - z*w), 1.0f-2.0f*(x*x + z*z), 2*(y*z+x*w),
            2.0f*(x*z + y*w), 2*(y*z - x*w), 1.0f - 2.0f*(x*x + y*y)
        );

        glm::mat3 Sigma = R * scale_m * glm::transpose(scale_m) * glm::transpose(R);

        cov3D[0 * N + i] = Sigma[0][0];
        cov3D[1 * N + i] = Sigma[0][1];
        cov3D[2 * N + i] = Sigma[0][2];
        cov3D[3 * N + i] = Sigma[1][1];
        cov3D[4 * N + i] = Sigma[1][2];
        cov3D[5 * N + i] = Sigma[2][2];
    }

    __device__ float3 computeCov2D(const float3& mean, const float* cov3D, const float* view_m, float f_x, float f_y)
    {
        // I might add here bigger fov, so gaussian tat has center near camera
        // frustum can be rendered. See computeCov2D here https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d/cuda_rasterizer/forward.cu#L74
        float4 pointCam = transform_point4(view_m, mean);

        float z_2 = pointCam.z * pointCam.z;
        glm::mat3x2 J = glm::mat3x2(
          f_x / pointCam.z, 0.0f,
          0, f_y / pointCam.z,
          (-f_x * pointCam.x) / (z_2), (-f_y * pointCam.y) / (z_2)
        );

        // rotation part of view matrix
        // In case of issues check if this indexing is correct!
        glm::mat3 W = glm::mat3(
            view_m[0], view_m[1], view_m[2],
            view_m[4], view_m[5], view_m[6],
            view_m[8], view_m[9], view_m[10]
        );

        glm::mat3 cov3d_mat = glm::mat3(
            cov3D[0], cov3D[1], cov3D[2],
            cov3D[1], cov3D[3], cov3D[4],
            cov3D[2], cov3D[4], cov3D[5]
        );

        glm::mat3 T = W * cov3d_mat * glm::transpose(W);
        glm::mat2 cov2D = J * T * glm::transpose(J);

        return { float(cov2D[0][0]), float(cov2D[0][1]), float(cov2D[1][1]) };
    }

    __device__ float3 computeCov2D_CM(
        const float3& mean,
        const float* cov3D,
        const float* view_m,
        float f_x, float f_y,
        size_t i, size_t N)
    {
        // I might add here bigger fov, so gaussian tat has center near camera
        // frustum can be rendered. See computeCov2D here https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d/cuda_rasterizer/forward.cu#L74
        float4 pointCam = transform_point4(view_m, mean);

        float z_2 = pointCam.z * pointCam.z;
        glm::mat3x2 J = glm::mat3x2(
          f_x / pointCam.z, 0.0f,
          0, f_y / pointCam.z,
          (-f_x * pointCam.x) / (z_2), (-f_y * pointCam.y) / (z_2)
        );

        // rotation part of view matrix
        // In case of issues check if this indexing is correct!
        glm::mat3 W = glm::mat3(
            view_m[0], view_m[1], view_m[2],
            view_m[4], view_m[5], view_m[6],
            view_m[8], view_m[9], view_m[10]
        );

        glm::mat3 cov3d_mat = glm::mat3(
            cov3D[0 * N + i], cov3D[1 * N + i], cov3D[2 * N + i],
            cov3D[1 * N + i], cov3D[3 * N + i], cov3D[4 * N + i],
            cov3D[2 * N + i], cov3D[4 * N + i], cov3D[5 * N + i]
        );

        glm::mat3 T = W * cov3d_mat * glm::transpose(W);
        glm::mat2 cov2D = J * T * glm::transpose(J);

        return { float(cov2D[0][0]), float(cov2D[0][1]), float(cov2D[1][1]) };
    }

    __device__ void computeInvSigma(const float3& cov2D, float3& inv_sigma)
    {
        float a = cov2D.x; // [0][0]
        float b = cov2D.y; // [0][1]
        float c = cov2D.z; // [1][1]

        float det = a * c - b * b;
        if(det <= 1e-8f)
        {
            inv_sigma = make_float3(0.0f, 0.0f, 0.0f);
            return;
        }

        float det_inv = 1 / det;

        inv_sigma.x = det_inv * c;
        inv_sigma.y = -det_inv * b;
        inv_sigma.z = det_inv * a;
    }

    __device__ float3 hom2Cart(const float4& p_hom)
    {
        float p_w = 1.0f / p_hom.w;
        return make_float3(p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w);
    }

    __device__ float ndc2Pix(const float v, const float S)
    {
        return ((v + 1.0f) * S - 1.0f) * 0.5f;
    }

    __device__ float ndc2Pix_inv(const float v, const float S)
    {
        return ((1.0f - v) * S - 1.0f) * 0.5f;
    }

    __device__ TileRange getRect(float dist, float3 cov2D, float2 mean_pix)
    {
        float a = cov2D.x;
        float d = cov2D.z;

        float rx = dist * sqrt(a);
        float ry = dist * sqrt(d);

        const int min_x = static_cast<int>(
            floor((mean_pix.x - rx) / CONSTANT::TILE_X)
        );
        const int max_x = static_cast<int>(
            ceil((mean_pix.x + rx) / CONSTANT::TILE_X)
        );
        const int min_y = static_cast<int>(
            floor((mean_pix.y - ry) / CONSTANT::TILE_Y)
        );
        const int max_y = static_cast<int>(
            ceil((mean_pix.y + ry) / CONSTANT::TILE_Y)
        );

        int2 tile_min = make_int2(min_x, min_y);
        int2 tile_max = make_int2(max_x, max_y);
        int2 range_min = make_int2(0,0);
        int2 range_max = make_int2(CONSTANT::GRID_X_MAX, CONSTANT::GRID_Y_MAX);

        return TileRange{
            .t_min = clamp(tile_min, range_min, range_max),
            .t_max = clamp(tile_max, range_min, range_max)
        };
    }
}
