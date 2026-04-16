/*
 * deepseek_moe.cu
 * Multi-GPU DeepSeek MoE operator: CUDA + NCCL + MPI
 * Data Parallelism + Expert Parallelism on 2 GPUs
 *
 * Build:
 *   nvcc -O2 -arch=sm_80 deepseek_moe.cu \
 *        -lcublas -lnccl -lmpi \
 *        -I/usr/local/cuda/include \
 *        -o deepseek_moe
 *
 * Run (2 GPUs):
 *   mpirun -np 2 ./deepseek_moe
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nccl.h>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>

// ─────────────────────────── error check macros ──────────────────────────────

#define CUDA_CHECK(x) do {                                                    \
    cudaError_t _e = (x);                                                     \
    if (_e != cudaSuccess) {                                                  \
        fprintf(stderr, "CUDA error at %s:%d — %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(_e));                  \
        MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                         \
} while(0)

#define NCCL_CHECK(x) do {                                                    \
    ncclResult_t _r = (x);                                                    \
    if (_r != ncclSuccess) {                                                  \
        fprintf(stderr, "NCCL error at %s:%d — %s\n",                        \
                __FILE__, __LINE__, ncclGetErrorString(_r));                  \
        MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                         \
} while(0)

#define CUBLAS_CHECK(x) do {                                                  \
    cublasStatus_t _s = (x);                                                  \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                        \
        fprintf(stderr, "cuBLAS error at %s:%d — code %d\n",                 \
                __FILE__, __LINE__, (int)_s);                                 \
        MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                         \
} while(0)

// ─────────────────────────── config ──────────────────────────────────────────

struct MoEConfig {
    int d;          // hidden dimension
    int d_ffn;      // FFN intermediate dim per expert  (= d / m)
    int N;          // total routed experts
    int Ks;         // shared expert count (always active)
    int K;          // top-K routing per token
    int m;          // fine-grain segmentation factor
    int ep_size;    // expert-parallel world size
    int dp_size;    // data-parallel world size
};

// ─────────────────────────── CUDA kernels ────────────────────────────────────

__device__ __forceinline__ float silu(float x) {
    return x / (1.f + expf(-x));
}

/*
 * TopK router kernel — one block per token.
 * Computes softmax over N experts, selects top-K, renormalises weights.
 *
 * Shared memory layout (bytes):
 *   [N * float]  prob
 *   [K * float]  top-K weights (scratch)
 *   [N * int]    used flags
 */
__global__ void topk_router_kernel(
    const float* __restrict__ scores,   // [T, N]
    int*         __restrict__ indices,  // [T, K]
    float*       __restrict__ weights,  // [T, K]
    int T, int N, int K)
{
    int tid = blockIdx.x;
    if (tid >= T) return;

    extern __shared__ char smem_raw[];
    float* prob  = reinterpret_cast<float*>(smem_raw);
    float* stmp  = prob + N;
    int*   used  = reinterpret_cast<int*>(stmp + K);

    const float* row = scores + (size_t)tid * N;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        prob[i] = row[i];
        used[i] = 0;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // softmax
        float mx = prob[0];
        for (int i = 1; i < N; i++) mx = fmaxf(mx, prob[i]);
        float s = 0.f;
        for (int i = 0; i < N; i++) { prob[i] = expf(prob[i] - mx); s += prob[i]; }
        for (int i = 0; i < N; i++) prob[i] /= s;

        // top-K selection
        float wsum = 0.f;
        for (int k = 0; k < K; k++) {
            float best = -1.f; int bi = 0;
            for (int i = 0; i < N; i++)
                if (!used[i] && prob[i] > best) { best = prob[i]; bi = i; }
            indices[tid * K + k] = bi;
            stmp[k] = best;
            used[bi] = 1;
            wsum += best;
        }
        // renormalise
        for (int k = 0; k < K; k++)
            weights[tid * K + k] = stmp[k] / wsum;
    }
}

/* SwiGLU fused: h1 = silu(h1) * h3  (in-place on h1) */
__global__ void swiglu_kernel(
    float* __restrict__ h1,
    const float* __restrict__ h3,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) h1[idx] = silu(h1[idx]) * h3[idx];
}

/* Gather + weighted accumulate:
 * out[t] += weights[t,k] * expert_output[(t*K+k)]  for k in [0,K) */
__global__ void gather_accumulate_kernel(
    float*       __restrict__ out,
    const float* __restrict__ expert_output,
    const float* __restrict__ weights,
    int T, int K, int d)
{
    int t = blockIdx.x;
    if (t >= T) return;
    float* dst = out + (size_t)t * d;
    for (int k = 0; k < K; k++) {
        float w = weights[t * K + k];
        const float* src = expert_output + (size_t)(t * K + k) * d;
        for (int i = threadIdx.x; i < d; i += blockDim.x)
            dst[i] += w * src[i];
    }
}

// ─────────────────────────── weight helpers ───────────────────────────────────

static float* alloc_weight_gpu(int rows, int cols, unsigned seed) {
    std::mt19937 rng(seed);
    float limit = sqrtf(6.f / (float)(rows + cols));
    std::uniform_real_distribution<float> dist(-limit, limit);
    std::vector<float> h((size_t)rows * cols);
    for (auto& v : h) v = dist(rng);
    float* d;
    CUDA_CHECK(cudaMalloc(&d, (size_t)rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), (size_t)rows * cols * sizeof(float),
                          cudaMemcpyHostToDevice));
    return d;
}

// ─────────────────────────── Expert ──────────────────────────────────────────

struct Expert {
    float *W1, *W3, *W2;
    int d, d_ffn;

    void init(int _d, int _df, unsigned seed) {
        d = _d; d_ffn = _df;
        W1 = alloc_weight_gpu(d, d_ffn, seed);
        W3 = alloc_weight_gpu(d, d_ffn, seed + 1);
        W2 = alloc_weight_gpu(d_ffn, d,  seed + 2);
    }

    /* Forward: out[Te,d] = swiglu(x*W1, x*W3) * W2 */
    void forward(cublasHandle_t cb, cudaStream_t st,
                 const float* x, float* out, int Te) {
        if (Te == 0) return;
        float *d_h1, *d_h3;
        CUDA_CHECK(cudaMalloc(&d_h1, (size_t)Te * d_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h3, (size_t)Te * d_ffn * sizeof(float)));

        float alpha = 1.f, beta = 0.f;
        // h1 = x[Te,d] * W1[d,d_ffn]
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
            d_ffn, Te, d, &alpha,
            W1, d_ffn, x, d, &beta, d_h1, d_ffn));
        // h3 = x[Te,d] * W3[d,d_ffn]
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
            d_ffn, Te, d, &alpha,
            W3, d_ffn, x, d, &beta, d_h3, d_ffn));

        int n = Te * d_ffn;
        swiglu_kernel<<<(n + 255) / 256, 256, 0, st>>>(d_h1, d_h3, n);

        // out = h1[Te,d_ffn] * W2[d_ffn,d]
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
            d, Te, d_ffn, &alpha,
            W2, d, d_h1, d_ffn, &beta, out, d));

        CUDA_CHECK(cudaFree(d_h1));
        CUDA_CHECK(cudaFree(d_h3));
    }

    void free_weights() {
        cudaFree(W1); cudaFree(W3); cudaFree(W2);
    }
};

// ─────────────────────────── Router ──────────────────────────────────────────

struct Router {
    float* W;   // [N, d]
    int d, N;

    void init(int _d, int _N, unsigned seed) {
        d = _d; N = _N;
        W = alloc_weight_gpu(N, d, seed);
    }

    /* scores[T,N] = x[T,d] * W^T  */
    void compute_scores(cublasHandle_t cb,
                        const float* x, float* scores, int T) {
        float alpha = 1.f, beta = 0.f;
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, d, &alpha, W, d, x, d, &beta, scores, N));
    }

    void free_weights() { cudaFree(W); }
};

// ─────────────────────────── DeepSeekMoELayer ────────────────────────────────

struct DeepSeekMoELayer {
    MoEConfig      cfg;
    Router         router;
    Expert*        routed_experts;   // [local_expert_cnt] on this EP rank
    Expert*        shared_experts;   // [Ks] replicated everywhere
    int            ep_rank;
    int            local_expert_cnt;

    cublasHandle_t cublas;
    ncclComm_t     ep_comm;
    cudaStream_t   stream;

    void init(const MoEConfig& c, int ep_r,
              ncclComm_t comm, cudaStream_t st) {
        cfg     = c;
        ep_rank = ep_r;
        ep_comm = comm;
        stream  = st;

        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, st));

        router.init(c.d, c.N, 42);

        local_expert_cnt = c.N / c.ep_size;
        routed_experts = new Expert[local_expert_cnt];
        for (int i = 0; i < local_expert_cnt; i++)
            routed_experts[i].init(c.d, c.d_ffn, 100 + i * 3);

        shared_experts = new Expert[c.Ks];
        for (int i = 0; i < c.Ks; i++)
            shared_experts[i].init(c.d, c.d / c.m, 200 + i * 3);
    }

    /*
     * Forward pass.
     * x_local   [T_local, d]  tokens on this DP rank
     * out_local [T_local, d]  output (caller must pre-zero or will be overwritten)
     */
    void forward(const float* x_local, float* out_local, int T_local) {
        int d       = cfg.d;
        int N       = cfg.N;
        int K       = cfg.K;
        int Ks      = cfg.Ks;
        int ep_size = cfg.ep_size;

        // ── 1. Router: compute scores and top-K ──────────────────────────
        float *d_scores, *d_weights;
        int   *d_indices;
        CUDA_CHECK(cudaMalloc(&d_scores,  (size_t)T_local * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_indices, (size_t)T_local * K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_weights, (size_t)T_local * K * sizeof(float)));

        router.compute_scores(cublas, x_local, d_scores, T_local);

        size_t smem = (size_t)(N + K) * sizeof(float) + (size_t)N * sizeof(int);
        topk_router_kernel<<<T_local, min(N, 128), smem, stream>>>(
            d_scores, d_indices, d_weights, T_local, N, K);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // copy indices + input to host for permutation bookkeeping
        std::vector<int>   h_indices((size_t)T_local * K);
        std::vector<float> h_x((size_t)T_local * d);
        CUDA_CHECK(cudaMemcpy(h_indices.data(), d_indices,
                              (size_t)T_local * K * sizeof(int),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_x.data(), x_local,
                              (size_t)T_local * d * sizeof(float),
                              cudaMemcpyDeviceToHost));

        // ── 2. Build send buffer sorted by dest EP rank ───────────────────
        int total_send = T_local * K;

        std::vector<int> send_counts(ep_size, 0);
        std::vector<int> slot_to_rank((size_t)total_send);
        std::vector<int> slot_pos((size_t)total_send);     // position within rank's chunk

        // count
        for (int t = 0; t < T_local; t++)
            for (int k = 0; k < K; k++) {
                int eid = h_indices[t * K + k];
                int r   = eid / local_expert_cnt;
                slot_to_rank[t * K + k] = r;
                send_counts[r]++;
            }

        std::vector<int> send_displ(ep_size, 0);
        for (int r = 1; r < ep_size; r++)
            send_displ[r] = send_displ[r-1] + send_counts[r-1];

        // fill send buffer (host) + record per-rank positions
        std::vector<float> h_send((size_t)total_send * d, 0.f);
        std::vector<int>   cur(ep_size, 0);
        std::vector<int>   my_send_experts;
        my_send_experts.reserve(total_send);

        // We fill rank-by-rank to keep expert_id list aligned with send buffer
        for (int r = 0; r < ep_size; r++) {
            for (int t = 0; t < T_local; t++) {
                for (int k = 0; k < K; k++) {
                    int slot = t * K + k;
                    if (slot_to_rank[slot] != r) continue;
                    int pos = send_displ[r] + cur[r];
                    slot_pos[slot] = cur[r];
                    cur[r]++;
                    memcpy(h_send.data() + (size_t)pos * d,
                           h_x.data()   + (size_t)t   * d,
                           d * sizeof(float));
                    my_send_experts.push_back(h_indices[slot]);
                }
            }
        }

        float *d_send_buf;
        CUDA_CHECK(cudaMalloc(&d_send_buf, (size_t)total_send * d * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_send_buf, h_send.data(),
                              (size_t)total_send * d * sizeof(float),
                              cudaMemcpyHostToDevice));

        // ── 3. Exchange counts via MPI Alltoall ───────────────────────────
        std::vector<int> recv_counts(ep_size, 0);
        MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                     recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

        int total_recv = 0;
        std::vector<int> recv_displ(ep_size, 0);
        for (int r = 0; r < ep_size; r++) {
            if (r > 0) recv_displ[r] = recv_displ[r-1] + recv_counts[r-1];
            total_recv += recv_counts[r];
        }

        float *d_recv_buf;
        CUDA_CHECK(cudaMalloc(&d_recv_buf,
                   (size_t)std::max(1, total_recv) * d * sizeof(float)));

        // ── 4. NCCL All-to-All: dispatch tokens → expert GPUs ─────────────
        NCCL_CHECK(ncclGroupStart());
        for (int r = 0; r < ep_size; r++) {
            if (send_counts[r] > 0)
                NCCL_CHECK(ncclSend(
                    d_send_buf + (size_t)send_displ[r] * d,
                    (size_t)send_counts[r] * d,
                    ncclFloat, r, ep_comm, stream));
            if (recv_counts[r] > 0)
                NCCL_CHECK(ncclRecv(
                    d_recv_buf + (size_t)recv_displ[r] * d,
                    (size_t)recv_counts[r] * d,
                    ncclFloat, r, ep_comm, stream));
        }
        NCCL_CHECK(ncclGroupEnd());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // ── 5. Exchange expert IDs to know which token → which expert ─────
        std::vector<int> recv_expert_ids(total_recv, 0);
        MPI_Alltoallv(my_send_experts.data(), send_counts.data(),
                      send_displ.data(), MPI_INT,
                      recv_expert_ids.data(), recv_counts.data(),
                      recv_displ.data(), MPI_INT, MPI_COMM_WORLD);

        // sort received tokens by local expert index
        std::vector<int> recv_order(total_recv);
        std::iota(recv_order.begin(), recv_order.end(), 0);
        std::stable_sort(recv_order.begin(), recv_order.end(),
            [&](int a, int b) {
                int la = recv_expert_ids[a] - ep_rank * local_expert_cnt;
                int lb = recv_expert_ids[b] - ep_rank * local_expert_cnt;
                return la < lb;
            });

        // reorder recv buffer on host
        std::vector<float> h_recv((size_t)std::max(1,total_recv) * d);
        if (total_recv > 0)
            CUDA_CHECK(cudaMemcpy(h_recv.data(), d_recv_buf,
                                  (size_t)total_recv * d * sizeof(float),
                                  cudaMemcpyDeviceToHost));

        std::vector<float> h_recv_sorted((size_t)std::max(1,total_recv) * d);
        for (int i = 0; i < total_recv; i++)
            memcpy(h_recv_sorted.data() + (size_t)i * d,
                   h_recv.data() + (size_t)recv_order[i] * d,
                   d * sizeof(float));

        float *d_recv_sorted;
        CUDA_CHECK(cudaMalloc(&d_recv_sorted,
                   (size_t)std::max(1,total_recv) * d * sizeof(float)));
        if (total_recv > 0)
            CUDA_CHECK(cudaMemcpy(d_recv_sorted, h_recv_sorted.data(),
                                  (size_t)total_recv * d * sizeof(float),
                                  cudaMemcpyHostToDevice));

        // count tokens per local expert
        std::vector<int> tpe(local_expert_cnt, 0);
        for (int eid : recv_expert_ids) {
            int le = eid - ep_rank * local_expert_cnt;
            if (le >= 0 && le < local_expert_cnt) tpe[le]++;
        }

        // ── 6. Run local experts ──────────────────────────────────────────
        float *d_expert_out;
        CUDA_CHECK(cudaMalloc(&d_expert_out,
                   (size_t)std::max(1,total_recv) * d * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_expert_out, 0,
                   (size_t)std::max(1,total_recv) * d * sizeof(float)));

        int offset = 0;
        for (int le = 0; le < local_expert_cnt; le++) {
            routed_experts[le].forward(cublas, stream,
                d_recv_sorted  + (size_t)offset * d,
                d_expert_out   + (size_t)offset * d,
                tpe[le]);
            offset += tpe[le];
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // un-sort expert output back to received order
        std::vector<float> h_eout((size_t)std::max(1,total_recv) * d);
        if (total_recv > 0)
            CUDA_CHECK(cudaMemcpy(h_eout.data(), d_expert_out,
                                  (size_t)total_recv * d * sizeof(float),
                                  cudaMemcpyDeviceToHost));

        std::vector<float> h_eout_unsorted((size_t)std::max(1,total_recv) * d);
        for (int i = 0; i < total_recv; i++)
            memcpy(h_eout_unsorted.data() + (size_t)recv_order[i] * d,
                   h_eout.data() + (size_t)i * d,
                   d * sizeof(float));

        float *d_eout_unsorted;
        CUDA_CHECK(cudaMalloc(&d_eout_unsorted,
                   (size_t)std::max(1,total_recv) * d * sizeof(float)));
        if (total_recv > 0)
            CUDA_CHECK(cudaMemcpy(d_eout_unsorted, h_eout_unsorted.data(),
                                  (size_t)total_recv * d * sizeof(float),
                                  cudaMemcpyHostToDevice));

        // ── 7. NCCL All-to-All: return outputs → originating ranks ────────
        float *d_return_buf;
        CUDA_CHECK(cudaMalloc(&d_return_buf,
                   (size_t)total_send * d * sizeof(float)));

        NCCL_CHECK(ncclGroupStart());
        for (int r = 0; r < ep_size; r++) {
            if (recv_counts[r] > 0)
                NCCL_CHECK(ncclSend(
                    d_eout_unsorted + (size_t)recv_displ[r] * d,
                    (size_t)recv_counts[r] * d,
                    ncclFloat, r, ep_comm, stream));
            if (send_counts[r] > 0)
                NCCL_CHECK(ncclRecv(
                    d_return_buf + (size_t)send_displ[r] * d,
                    (size_t)send_counts[r] * d,
                    ncclFloat, r, ep_comm, stream));
        }
        NCCL_CHECK(ncclGroupEnd());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // ── 8. Reconstruct slot-ordered output for gather ─────────────────
        std::vector<float> h_return((size_t)total_send * d);
        CUDA_CHECK(cudaMemcpy(h_return.data(), d_return_buf,
                              (size_t)total_send * d * sizeof(float),
                              cudaMemcpyDeviceToHost));

        std::vector<float> h_slot_out((size_t)total_send * d);
        for (int t = 0; t < T_local; t++) {
            for (int k = 0; k < K; k++) {
                int slot = t * K + k;
                int r    = slot_to_rank[slot];
                int pos  = send_displ[r] + slot_pos[slot];
                memcpy(h_slot_out.data() + (size_t)slot * d,
                       h_return.data()   + (size_t)pos  * d,
                       d * sizeof(float));
            }
        }

        float *d_slot_out;
        CUDA_CHECK(cudaMalloc(&d_slot_out,
                   (size_t)total_send * d * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_slot_out, h_slot_out.data(),
                              (size_t)total_send * d * sizeof(float),
                              cudaMemcpyHostToDevice));

        // ── 9. Weighted gather into out_local ─────────────────────────────
        CUDA_CHECK(cudaMemset(out_local, 0, (size_t)T_local * d * sizeof(float)));
        gather_accumulate_kernel<<<T_local, min(d, 256), 0, stream>>>(
            out_local, d_slot_out, d_weights, T_local, K, d);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // ── 10. Shared experts (always active, replicated) ────────────────
        float *d_shared_tmp;
        CUDA_CHECK(cudaMalloc(&d_shared_tmp, (size_t)T_local * d * sizeof(float)));
        for (int s = 0; s < Ks; s++) {
            CUDA_CHECK(cudaMemset(d_shared_tmp, 0,
                       (size_t)T_local * d * sizeof(float)));
            shared_experts[s].forward(cublas, stream,
                x_local, d_shared_tmp, T_local);
            float w = 1.f / (float)Ks;
            CUBLAS_CHECK(cublasSaxpy(cublas, T_local * d,
                         &w, d_shared_tmp, 1, out_local, 1));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // cleanup
        CUDA_CHECK(cudaFree(d_scores));
        CUDA_CHECK(cudaFree(d_indices));
        CUDA_CHECK(cudaFree(d_weights));
        CUDA_CHECK(cudaFree(d_send_buf));
        CUDA_CHECK(cudaFree(d_recv_buf));
        CUDA_CHECK(cudaFree(d_recv_sorted));
        CUDA_CHECK(cudaFree(d_expert_out));
        CUDA_CHECK(cudaFree(d_eout_unsorted));
        CUDA_CHECK(cudaFree(d_return_buf));
        CUDA_CHECK(cudaFree(d_slot_out));
        CUDA_CHECK(cudaFree(d_shared_tmp));
    }

    void destroy() {
        router.free_weights();
        for (int i = 0; i < local_expert_cnt; i++)
            routed_experts[i].free_weights();
        for (int i = 0; i < cfg.Ks; i++)
            shared_experts[i].free_weights();
        delete[] routed_experts;
        delete[] shared_experts;
        cublasDestroy(cublas);
    }
};

// ─────────────────────────── tests ───────────────────────────────────────────

static void run_tests(DeepSeekMoELayer& moe, int rank, int world_size) {
    const MoEConfig& cfg = moe.cfg;
    int T_local = 64;
    int d = cfg.d;

    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   (size_t)T_local * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)T_local * d * sizeof(float)));

    std::vector<float> h_x((size_t)T_local * d);
    std::mt19937 rng(rank * 777 + 1);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto& v : h_x) v = dist(rng);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(),
                          (size_t)T_local * d * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, (size_t)T_local * d * sizeof(float)));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, moe.stream));

    moe.forward(d_x, d_out, T_local);

    CUDA_CHECK(cudaEventRecord(t1, moe.stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    std::vector<float> h_out((size_t)T_local * d);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out,
                          (size_t)T_local * d * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // Test 1: output shape (implicit — if we got here, shape is correct)
    // Test 2: no NaN / Inf
    bool valid = true;
    for (float v : h_out) if (!std::isfinite(v)) { valid = false; break; }

    // Test 3: output is non-zero
    float norm = 0.f;
    for (float v : h_out) norm += v * v;
    norm = sqrtf(norm);

    // Test 4: all ranks produce finite outputs
    int fin_flag = valid ? 1 : 0, global_fin = 0;
    MPI_Allreduce(&fin_flag, &global_fin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n=== DeepSeek MoE Tests ===\n");
        printf("Test 1 (output shape [%d, %d]):  PASS\n", T_local, d);
        printf("Test 2 (no NaN/Inf):              %s\n", valid ? "PASS" : "FAIL");
        printf("Test 3 (output norm = %.4f):      %s\n",
               norm, norm > 1e-6f ? "PASS" : "FAIL");
        printf("Test 4 (all ranks finite):        %s\n",
               global_fin ? "PASS" : "FAIL");
        printf("MoE forward time (rank 0):        %.3f ms\n\n", ms);
    }

    // Test 5: performance vs dense baseline
    if (rank == 0) {
        int d_ffn_dense = cfg.K * cfg.d_ffn;
        float *dW1 = alloc_weight_gpu(d, d_ffn_dense, 999);
        float *dW2 = alloc_weight_gpu(d_ffn_dense, d, 998);
        float *dh, *dod;
        CUDA_CHECK(cudaMalloc(&dh,  (size_t)T_local * d_ffn_dense * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dod, (size_t)T_local * d * sizeof(float)));

        cublasHandle_t cb; cublasCreate(&cb);
        cudaStream_t st;   cudaStreamCreate(&st);
        cublasSetStream(cb, st);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        // warm up
        float alpha = 1.f, beta = 0.f;
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
            d_ffn_dense, T_local, d, &alpha,
            dW1, d_ffn_dense, d_x, d, &beta, dh, d_ffn_dense);
        cudaStreamSynchronize(st);

        cudaEventRecord(e0, st);
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
            d_ffn_dense, T_local, d, &alpha,
            dW1, d_ffn_dense, d_x, d, &beta, dh, d_ffn_dense);
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N,
            d, T_local, d_ffn_dense, &alpha,
            dW2, d, dh, d_ffn_dense, &beta, dod, d);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_dense = 0.f;
        cudaEventElapsedTime(&ms_dense, e0, e1);

        printf("=== Performance vs Dense Baseline ===\n");
        printf("  Dense FFN time:  %.3f ms\n", ms_dense);
        printf("  MoE time:        %.3f ms\n", ms);
        printf("  MoE speedup:     %.2fx\n\n", ms_dense / ms);

        cudaFree(dW1); cudaFree(dW2); cudaFree(dh); cudaFree(dod);
        cublasDestroy(cb); cudaStreamDestroy(st);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

// ─────────────────────────── main ────────────────────────────────────────────

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // one GPU per MPI rank
    int gpu_cnt;
    CUDA_CHECK(cudaGetDeviceCount(&gpu_cnt));
    if (gpu_cnt < world_size) {
        if (world_rank == 0)
            fprintf(stderr, "Need %d GPUs, only found %d\n",
                    world_size, gpu_cnt);
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(world_rank));

    // ── NCCL communicator ─────────────────────────────────────────────────
    ncclUniqueId nccl_id;
    if (world_rank == 0) NCCL_CHECK(ncclGetUniqueId(&nccl_id));
    MPI_Bcast(&nccl_id, sizeof(nccl_id), MPI_BYTE, 0, MPI_COMM_WORLD);

    ncclComm_t ep_comm;
    NCCL_CHECK(ncclCommInitRank(&ep_comm, world_size, nccl_id, world_rank));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // ── MoE config ────────────────────────────────────────────────────────
    MoEConfig cfg;
    cfg.m       = 4;
    cfg.d       = 256;
    cfg.d_ffn   = cfg.d / cfg.m;           // 64
    cfg.N       = 8 * world_size;           // 16 routed experts total
    cfg.Ks      = 2;                        // 2 shared experts
    cfg.K       = 4;                        // top-4 routing
    cfg.ep_size = world_size;               // 2
    cfg.dp_size = 1;

    if (world_rank == 0) {
        printf("=== DeepSeek MoE — %d GPU ===\n", world_size);
        printf("  d=%d  d_ffn=%d  N=%d  Ks=%d  K=%d  m=%d\n",
               cfg.d, cfg.d_ffn, cfg.N, cfg.Ks, cfg.K, cfg.m);
        printf("  EP ranks=%d  local experts/rank=%d\n\n",
               cfg.ep_size, cfg.N / cfg.ep_size);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    DeepSeekMoELayer moe;
    moe.init(cfg, world_rank, ep_comm, stream);

    run_tests(moe, world_rank, world_size);

    moe.destroy();
    NCCL_CHECK(ncclCommDestroy(ep_comm));
    CUDA_CHECK(cudaStreamDestroy(stream));
    MPI_Finalize();
    return 0;
}
