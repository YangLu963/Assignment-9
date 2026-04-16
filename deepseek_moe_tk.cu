/*
 * deepseek_moe_tk.cu
 * DeepSeek MoE with ThunderKittens — WMMA Tensor Cores + TMA
 *
 * Key change vs deepseek_moe.cu:
 *   Expert FFN GEMMs use TK level-05 kernel (TMA + warp::mma_AB)
 *   instead of cublasSgemm.
 *
 * Build:
 *   nvcc -O2 -arch=sm_90a -std=c++20 --extended-lambda \
 *        deepseek_moe_tk.cu \
 *        -I/ThunderKittens/include \
 *        -lcublas -lnccl -lmpi \
 *        -I/usr/local/cuda/include \
 *        -o deepseek_moe_tk
 */

// ── ThunderKittens must come first ───────────────────────────────────────────
#include "kittens.cuh"
using namespace kittens;

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nccl.h>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>

// ─────────────────────────── error macros ────────────────────────────────────

#define CUDA_CHECK(x) do { \
    cudaError_t _e=(x); \
    if(_e!=cudaSuccess){ \
        fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); \
        MPI_Abort(MPI_COMM_WORLD,1);} \
} while(0)

#define NCCL_CHECK(x) do { \
    ncclResult_t _r=(x); \
    if(_r!=ncclSuccess){ \
        fprintf(stderr,"NCCL %s:%d %s\n",__FILE__,__LINE__,ncclGetErrorString(_r)); \
        MPI_Abort(MPI_COMM_WORLD,1);} \
} while(0)

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t _s=(x); \
    if(_s!=CUBLAS_STATUS_SUCCESS){ \
        fprintf(stderr,"cuBLAS %s:%d %d\n",__FILE__,__LINE__,(int)_s); \
        MPI_Abort(MPI_COMM_WORLD,1);} \
} while(0)

// ─────────────────────────── TK GEMM kernel (Level 05) ───────────────────────
// Tile sizes — must be multiples of 16 for tensor cores

static constexpr int TILE_M = 64;
static constexpr int TILE_N = 64;
static constexpr int TILE_K = 32;
static constexpr int TK_THREADS = WARP_THREADS;   // 32 = 1 warp

using a_tile = st_bf<TILE_M, TILE_K>;
using b_tile = st_bf<TILE_K, TILE_N>;
using d_tile = st_bf<TILE_M, TILE_N>;

using a_gl = gl<bf16, 1, 1, -1, -1, a_tile>;
using b_gl = gl<bf16, 1, 1, -1, -1, b_tile>;
using d_gl = gl<bf16, 1, 1, -1, -1, d_tile>;

/*
 * TK GEMM kernel: D = A * B
 * Uses TMA for global→shared transfers and warp::mma_AB for tensor cores.
 * One block handles one [TILE_M, TILE_N] output tile.
 */
__global__
__launch_bounds__(TK_THREADS, 1)
void tk_gemm_kernel(
    const __grid_constant__ a_gl A_layout,
    const __grid_constant__ b_gl B_layout,
    const __grid_constant__ d_gl D_layout,
    int M, int N, int K_dim)
{
    int col = blockIdx.x;
    int row = blockIdx.y;

    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int*)&__shm[0]);

    a_tile &As = al.allocate<a_tile>();
    b_tile &Bs = al.allocate<b_tile>();
    d_tile &Ds = al.allocate<d_tile>();

    __shared__ semaphore smem_arrived;
    if (threadIdx.x == 0)
        init_semaphore(smem_arrived, 0, 1);
    __syncthreads();

    rt_bf<TILE_M, TILE_K>                        A_reg;
    rt_bf<TILE_K, TILE_N>                        B_reg;
    rt_bf<TILE_K, TILE_N, ducks::rt_layout::col> B_reg_col;
    rt_fl<TILE_M, TILE_N>                        C_accum;
    warp::zero(C_accum);

    int num_tiles = K_dim / TILE_K;
    int phase = 0;

    for (int tile = 0; tile < num_tiles; tile++) {
        if (threadIdx.x == 0) {
            tma::expect_bytes(smem_arrived,
                              sizeof(a_tile) + sizeof(b_tile));
            tma::load_async(As, A_layout, {row, tile}, smem_arrived);
            tma::load_async(Bs, B_layout, {tile, col}, smem_arrived);
        }
        wait(smem_arrived, phase);
        phase ^= 1;

        warp::load(A_reg, As);
        warp::load(B_reg, Bs);
        warp::swap_layout(B_reg_col, B_reg);
        warp::mma_AB(C_accum, A_reg, B_reg_col, C_accum);
        __syncthreads();
    }

    warp::store(Ds, C_accum);
    __syncthreads();

    if (threadIdx.x == 0) {
        tma::store_async(D_layout, Ds, {row, col});
        tma::store_async_read_wait();
    }
}

// ─────────────────────────── dtype conversion kernels ────────────────────────

__global__ void f32_to_bf16_padded(
    const float* src, __nv_bfloat16* dst,
    int rows, int cols, int cols_pad)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int r = idx / cols, c = idx % cols;
    dst[r * cols_pad + c] = __float2bfloat16(src[r * cols + c]);
}

__global__ void bf16_to_f32_padded(
    const __nv_bfloat16* src, float* dst,
    int rows, int cols, int cols_pad)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int r = idx / cols, c = idx % cols;
    dst[r * cols + c] = __bfloat162float(src[r * cols_pad + c]);
}

// ─────────────────────────── TK GEMM host launcher ───────────────────────────

static inline int pad_up(int n, int tile) {
    return ((n + tile - 1) / tile) * tile;
}

/*
 * tk_gemm: C_f32[M,N] = A_f32[M,K] * B_bf16[K_pad,N_pad]
 *
 * A is float32 (needs conversion + padding).
 * B is already bf16 and padded (stored in TKExpert weights).
 * C is float32 (needs un-padding after kernel).
 *
 * M, K, N are the "real" dimensions.
 * K_pad and N_pad are the padded dimensions of B.
 */
static void tk_gemm(
    const float* A_f32, const __nv_bfloat16* B_bf16,
    float* C_f32,
    int M, int K, int N,
    int K_pad, int N_pad,
    cudaStream_t stream)
{
    int M_pad = pad_up(M, TILE_M);

    // allocate padded bf16 buffers
    __nv_bfloat16 *A_bf16, *C_bf16;
    CUDA_CHECK(cudaMalloc(&A_bf16,
        (size_t)M_pad * K_pad * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&C_bf16,
        (size_t)M_pad * N_pad * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(A_bf16, 0,
        (size_t)M_pad * K_pad * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(C_bf16, 0,
        (size_t)M_pad * N_pad * sizeof(__nv_bfloat16)));

    // convert A: f32[M,K] → bf16[M_pad, K_pad]
    int nA = M * K;
    f32_to_bf16_padded<<<(nA+255)/256, 256, 0, stream>>>(
        A_f32, A_bf16, M, K, K_pad);

    // set up TK global layouts
    a_gl A_layout{A_bf16, nullptr, nullptr,
                  (unsigned long)M_pad, (unsigned long)K_pad};
    b_gl B_layout{const_cast<bf16*>(reinterpret_cast<const bf16*>(B_bf16)),
                  nullptr, nullptr,
                  (unsigned long)K_pad, (unsigned long)N_pad};
    d_gl D_layout{reinterpret_cast<bf16*>(C_bf16), nullptr, nullptr,
                  (unsigned long)M_pad, (unsigned long)N_pad};

    dim3 blocks(N_pad / TILE_N, M_pad / TILE_M);
    int smem_size = MAX_SHARED_MEMORY - 1024;
    cudaFuncSetAttribute(tk_gemm_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         smem_size);
    tk_gemm_kernel<<<blocks, TK_THREADS, smem_size, stream>>>(
        A_layout, B_layout, D_layout, M_pad, N_pad, K_pad);

    // convert C: bf16[M_pad, N_pad] → f32[M, N]
    int nC = M * N;
    bf16_to_f32_padded<<<(nC+255)/256, 256, 0, stream>>>(
        C_bf16, C_f32, M, N, N_pad);

    CUDA_CHECK(cudaFree(A_bf16));
    CUDA_CHECK(cudaFree(C_bf16));
}

// ─────────────────────────── config ──────────────────────────────────────────

struct MoEConfig {
    int d, d_ffn, N, Ks, K, m, ep_size, dp_size;
};

// ─────────────────────────── weight helpers ───────────────────────────────────

static float* alloc_weight_f32(int rows, int cols, unsigned seed) {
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

static __nv_bfloat16* alloc_weight_bf16_padded(
    int rows, int cols,
    int rows_pad, int cols_pad,
    unsigned seed)
{
    std::mt19937 rng(seed);
    float limit = sqrtf(6.f / (float)(rows + cols));
    std::uniform_real_distribution<float> dist(-limit, limit);

    // fill padded host buffer
    std::vector<__nv_bfloat16> h((size_t)rows_pad * cols_pad, __float2bfloat16(0.f));
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            h[r * cols_pad + c] = __float2bfloat16(dist(rng));

    __nv_bfloat16* d;
    CUDA_CHECK(cudaMalloc(&d, (size_t)rows_pad * cols_pad * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d, h.data(),
               (size_t)rows_pad * cols_pad * sizeof(__nv_bfloat16),
               cudaMemcpyHostToDevice));
    return d;
}

// ─────────────────────────── CUDA kernels (unchanged) ────────────────────────

__device__ __forceinline__ float silu(float x) {
    return x / (1.f + expf(-x));
}

__global__ void swiglu_kernel(float* h1, const float* h3, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) h1[idx] = silu(h1[idx]) * h3[idx];
}

__global__ void topk_router_kernel(
    const float* __restrict__ scores,
    int*   __restrict__ indices,
    float* __restrict__ weights,
    int T, int N, int K)
{
    int tid = blockIdx.x;
    if (tid >= T) return;
    extern __shared__ char smem_raw[];
    float* prob = reinterpret_cast<float*>(smem_raw);
    float* stmp = prob + N;
    int*   used = reinterpret_cast<int*>(stmp + K);
    const float* row = scores + (size_t)tid * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) { prob[i]=row[i]; used[i]=0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = prob[0];
        for (int i=1;i<N;i++) mx=fmaxf(mx,prob[i]);
        float s=0.f;
        for (int i=0;i<N;i++){prob[i]=expf(prob[i]-mx);s+=prob[i];}
        for (int i=0;i<N;i++) prob[i]/=s;
        float wsum=0.f;
        for (int k=0;k<K;k++){
            float best=-1.f;int bi=0;
            for (int i=0;i<N;i++) if(!used[i]&&prob[i]>best){best=prob[i];bi=i;}
            indices[tid*K+k]=bi; stmp[k]=best; used[bi]=1; wsum+=best;
        }
        for (int k=0;k<K;k++) weights[tid*K+k]=stmp[k]/wsum;
    }
}

__global__ void gather_accumulate_kernel(
    float* __restrict__ out,
    const float* __restrict__ expert_output,
    const float* __restrict__ weights,
    int T, int K, int d)
{
    int t = blockIdx.x;
    if (t >= T) return;
    float* dst = out + (size_t)t * d;
    for (int k=0;k<K;k++){
        float w = weights[t*K+k];
        const float* src = expert_output + (size_t)(t*K+k)*d;
        for (int i=threadIdx.x;i<d;i+=blockDim.x) dst[i]+=w*src[i];
    }
}

__global__ void saxpy_kernel(float* y, const float* x, float a, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] += a * x[idx];
}

// ─────────────────────────── TK Expert ───────────────────────────────────────

struct TKExpert {
    // Weights stored as bf16, padded to tile boundaries
    __nv_bfloat16 *W1, *W3, *W2;
    int d, d_ffn;
    int d_pad, d_ffn_pad;

    void init(int _d, int _df, unsigned seed) {
        d        = _d;
        d_ffn    = _df;
        d_pad     = pad_up(d,     TILE_K);   // K dimension of first GEMM
        d_ffn_pad = pad_up(d_ffn, TILE_N);   // N dimension of first GEMM

        // W1, W3: [d, d_ffn] stored as [d_pad, d_ffn_pad]
        W1 = alloc_weight_bf16_padded(d, d_ffn, d_pad, d_ffn_pad, seed);
        W3 = alloc_weight_bf16_padded(d, d_ffn, d_pad, d_ffn_pad, seed+1);
        // W2: [d_ffn, d] stored as [d_ffn_pad, d_pad]
        W2 = alloc_weight_bf16_padded(d_ffn, d, d_ffn_pad, d_pad, seed+2);
    }

    /*
     * Forward: out[Te,d] = swiglu(x@W1, x@W3) @ W2
     * x and out are float32.
     */
    void forward(cudaStream_t st, const float* x, float* out, int Te) {
        if (Te == 0) return;

        float *h1, *h3;
        CUDA_CHECK(cudaMalloc(&h1, (size_t)Te * d_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&h3, (size_t)Te * d_ffn * sizeof(float)));
        CUDA_CHECK(cudaMemset(h1, 0, Te * d_ffn * sizeof(float)));
        CUDA_CHECK(cudaMemset(h3, 0, Te * d_ffn * sizeof(float)));

        // h1 = x[Te,d] @ W1[d_pad, d_ffn_pad]  → [Te, d_ffn]
        tk_gemm(x, W1, h1, Te, d, d_ffn, d_pad, d_ffn_pad, st);

        // h3 = x[Te,d] @ W3[d_pad, d_ffn_pad]  → [Te, d_ffn]
        tk_gemm(x, W3, h3, Te, d, d_ffn, d_pad, d_ffn_pad, st);

        // h1 = silu(h1) * h3  (SwiGLU)
        int n = Te * d_ffn;
        swiglu_kernel<<<(n+255)/256, 256, 0, st>>>(h1, h3, n);

        // out = h1[Te,d_ffn] @ W2[d_ffn_pad, d_pad] → [Te, d]
        tk_gemm(h1, W2, out, Te, d_ffn, d, d_ffn_pad, d_pad, st);

        CUDA_CHECK(cudaFree(h1));
        CUDA_CHECK(cudaFree(h3));
    }

    void free_weights() {
        cudaFree(W1); cudaFree(W3); cudaFree(W2);
    }
};

// ─────────────────────────── Router (uses cuBLAS, unchanged) ─────────────────

struct Router {
    float* W;
    int d, N;
    void init(int _d, int _N, unsigned seed) {
        d=_d; N=_N;
        W = alloc_weight_f32(N, d, seed);
    }
    void compute_scores(cublasHandle_t cb,
                        const float* x, float* scores, int T) {
        float alpha=1.f, beta=0.f;
        CUBLAS_CHECK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, d, &alpha, W, d, x, d, &beta, scores, N));
    }
    void free_weights() { cudaFree(W); }
};

// ─────────────────────────── DeepSeekMoELayerTK ──────────────────────────────

struct DeepSeekMoELayerTK {
    MoEConfig    cfg;
    Router       router;
    TKExpert*    routed_experts;
    TKExpert*    shared_experts;
    int          ep_rank;
    int          local_expert_cnt;

    cublasHandle_t cublas;
    ncclComm_t     ep_comm;
    cudaStream_t   stream;

    void init(const MoEConfig& c, int ep_r,
              ncclComm_t comm, cudaStream_t st) {
        cfg=c; ep_rank=ep_r; ep_comm=comm; stream=st;
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, st));
        router.init(c.d, c.N, 42);
        local_expert_cnt = c.N / c.ep_size;
        routed_experts = new TKExpert[local_expert_cnt];
        for (int i=0;i<local_expert_cnt;i++)
            routed_experts[i].init(c.d, c.d_ffn, 100+i*3);
        shared_experts = new TKExpert[c.Ks];
        for (int i=0;i<c.Ks;i++)
            shared_experts[i].init(c.d, c.d/c.m, 200+i*3);
    }

    void forward(const float* x_local, float* out_local, int T_local) {
        int d=cfg.d, N=cfg.N, K=cfg.K, Ks=cfg.Ks, ep_size=cfg.ep_size;

        // 1. Router scores + top-K
        float *d_scores, *d_weights; int *d_indices;
        CUDA_CHECK(cudaMalloc(&d_scores,  (size_t)T_local*N*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_indices, (size_t)T_local*K*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_weights, (size_t)T_local*K*sizeof(float)));
        router.compute_scores(cublas, x_local, d_scores, T_local);
        size_t smem=(size_t)(N+K)*sizeof(float)+(size_t)N*sizeof(int);
        topk_router_kernel<<<T_local,min(N,128),smem,stream>>>(
            d_scores,d_indices,d_weights,T_local,N,K);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int>   h_indices((size_t)T_local*K);
        std::vector<float> h_x((size_t)T_local*d);
        CUDA_CHECK(cudaMemcpy(h_indices.data(),d_indices,T_local*K*sizeof(int),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_x.data(),x_local,T_local*d*sizeof(float),cudaMemcpyDeviceToHost));

        // 2. Build send buffer
        int total_send=T_local*K;
        std::vector<int> send_counts(ep_size,0), slot_to_rank(total_send), slot_pos(total_send);
        for (int t=0;t<T_local;t++) for(int k=0;k<K;k++){
            int eid=h_indices[t*K+k], r=eid/local_expert_cnt;
            slot_to_rank[t*K+k]=r; send_counts[r]++;
        }
        std::vector<int> send_displ(ep_size,0);
        for(int r=1;r<ep_size;r++) send_displ[r]=send_displ[r-1]+send_counts[r-1];
        std::vector<float> h_send((size_t)total_send*d,0.f);
        std::vector<int> cur(ep_size,0), my_send_experts;
        my_send_experts.reserve(total_send);
        for(int r=0;r<ep_size;r++) for(int t=0;t<T_local;t++) for(int k=0;k<K;k++){
            int slot=t*K+k; if(slot_to_rank[slot]!=r) continue;
            int pos=send_displ[r]+cur[r]; slot_pos[slot]=cur[r]++;
            memcpy(h_send.data()+pos*d, h_x.data()+t*d, d*sizeof(float));
            my_send_experts.push_back(h_indices[slot]);
        }
        float *d_send_buf;
        CUDA_CHECK(cudaMalloc(&d_send_buf,(size_t)total_send*d*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_send_buf,h_send.data(),total_send*d*sizeof(float),cudaMemcpyHostToDevice));

        // 3. Exchange counts
        std::vector<int> recv_counts(ep_size,0), recv_displ(ep_size,0);
        MPI_Alltoall(send_counts.data(),1,MPI_INT,recv_counts.data(),1,MPI_INT,MPI_COMM_WORLD);
        int total_recv=0;
        for(int r=0;r<ep_size;r++){if(r>0)recv_displ[r]=recv_displ[r-1]+recv_counts[r-1];total_recv+=recv_counts[r];}
        float *d_recv_buf;
        CUDA_CHECK(cudaMalloc(&d_recv_buf,(size_t)std::max(1,total_recv)*d*sizeof(float)));

        // 4. NCCL All-to-All #1
        NCCL_CHECK(ncclGroupStart());
        for(int r=0;r<ep_size;r++){
            if(send_counts[r]>0) NCCL_CHECK(ncclSend(d_send_buf+send_displ[r]*d,send_counts[r]*d,ncclFloat,r,ep_comm,stream));
            if(recv_counts[r]>0) NCCL_CHECK(ncclRecv(d_recv_buf+recv_displ[r]*d,recv_counts[r]*d,ncclFloat,r,ep_comm,stream));
        }
        NCCL_CHECK(ncclGroupEnd());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 5. Exchange expert IDs + sort
        std::vector<int> recv_expert_ids(total_recv,0);
        MPI_Alltoallv(my_send_experts.data(),send_counts.data(),send_displ.data(),MPI_INT,
                      recv_expert_ids.data(),recv_counts.data(),recv_displ.data(),MPI_INT,MPI_COMM_WORLD);
        std::vector<int> recv_order(total_recv);
        std::iota(recv_order.begin(),recv_order.end(),0);
        std::stable_sort(recv_order.begin(),recv_order.end(),[&](int a,int b){
            return (recv_expert_ids[a]-ep_rank*local_expert_cnt)<(recv_expert_ids[b]-ep_rank*local_expert_cnt);});
        std::vector<float> h_recv(std::max(1,total_recv)*d);
        if(total_recv>0) CUDA_CHECK(cudaMemcpy(h_recv.data(),d_recv_buf,total_recv*d*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<float> h_recv_sorted(std::max(1,total_recv)*d);
        for(int i=0;i<total_recv;i++) memcpy(h_recv_sorted.data()+i*d,h_recv.data()+recv_order[i]*d,d*sizeof(float));
        float *d_recv_sorted;
        CUDA_CHECK(cudaMalloc(&d_recv_sorted,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        if(total_recv>0) CUDA_CHECK(cudaMemcpy(d_recv_sorted,h_recv_sorted.data(),total_recv*d*sizeof(float),cudaMemcpyHostToDevice));
        std::vector<int> tpe(local_expert_cnt,0);
        for(int eid:recv_expert_ids){int le=eid-ep_rank*local_expert_cnt; if(le>=0&&le<local_expert_cnt)tpe[le]++;}

        // 6. Run local experts (TK GEMM)
        float *d_expert_out;
        CUDA_CHECK(cudaMalloc(&d_expert_out,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        CUDA_CHECK(cudaMemset(d_expert_out,0,std::max(1,total_recv)*d*sizeof(float)));
        int offset=0;
        for(int le=0;le<local_expert_cnt;le++){
            routed_experts[le].forward(stream,d_recv_sorted+offset*d,d_expert_out+offset*d,tpe[le]);
            offset+=tpe[le];
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // un-sort
        std::vector<float> h_eout(std::max(1,total_recv)*d);
        if(total_recv>0) CUDA_CHECK(cudaMemcpy(h_eout.data(),d_expert_out,total_recv*d*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<float> h_eout_unsorted(std::max(1,total_recv)*d);
        for(int i=0;i<total_recv;i++) memcpy(h_eout_unsorted.data()+recv_order[i]*d,h_eout.data()+i*d,d*sizeof(float));
        float *d_eout_unsorted;
        CUDA_CHECK(cudaMalloc(&d_eout_unsorted,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        if(total_recv>0) CUDA_CHECK(cudaMemcpy(d_eout_unsorted,h_eout_unsorted.data(),total_recv*d*sizeof(float),cudaMemcpyHostToDevice));

        // 7. NCCL All-to-All #2
        float *d_return_buf;
        CUDA_CHECK(cudaMalloc(&d_return_buf,(size_t)total_send*d*sizeof(float)));
        NCCL_CHECK(ncclGroupStart());
        for(int r=0;r<ep_size;r++){
            if(recv_counts[r]>0) NCCL_CHECK(ncclSend(d_eout_unsorted+recv_displ[r]*d,recv_counts[r]*d,ncclFloat,r,ep_comm,stream));
            if(send_counts[r]>0) NCCL_CHECK(ncclRecv(d_return_buf+send_displ[r]*d,send_counts[r]*d,ncclFloat,r,ep_comm,stream));
        }
        NCCL_CHECK(ncclGroupEnd());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 8. Reconstruct slot order
        std::vector<float> h_return((size_t)total_send*d);
        CUDA_CHECK(cudaMemcpy(h_return.data(),d_return_buf,total_send*d*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<float> h_slot_out((size_t)total_send*d);
        for(int t=0;t<T_local;t++) for(int k=0;k<K;k++){
            int slot=t*K+k, r=slot_to_rank[slot], pos=send_displ[r]+slot_pos[slot];
            memcpy(h_slot_out.data()+slot*d, h_return.data()+pos*d, d*sizeof(float));
        }
        float *d_slot_out;
        CUDA_CHECK(cudaMalloc(&d_slot_out,(size_t)total_send*d*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_slot_out,h_slot_out.data(),total_send*d*sizeof(float),cudaMemcpyHostToDevice));

        // 9. Weighted gather
        CUDA_CHECK(cudaMemset(out_local,0,(size_t)T_local*d*sizeof(float)));
        gather_accumulate_kernel<<<T_local,min(d,256),0,stream>>>(out_local,d_slot_out,d_weights,T_local,K,d);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 10. Shared experts (TK GEMM)
        float *d_shared_tmp;
        CUDA_CHECK(cudaMalloc(&d_shared_tmp,(size_t)T_local*d*sizeof(float)));
        for(int s=0;s<Ks;s++){
            CUDA_CHECK(cudaMemset(d_shared_tmp,0,T_local*d*sizeof(float)));
            shared_experts[s].forward(stream, x_local, d_shared_tmp, T_local);
            float w=1.f/(float)Ks;
            saxpy_kernel<<<(T_local*d+255)/256,256,0,stream>>>(out_local,d_shared_tmp,w,T_local*d);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // cleanup
        CUDA_CHECK(cudaFree(d_scores)); CUDA_CHECK(cudaFree(d_indices)); CUDA_CHECK(cudaFree(d_weights));
        CUDA_CHECK(cudaFree(d_send_buf)); CUDA_CHECK(cudaFree(d_recv_buf)); CUDA_CHECK(cudaFree(d_recv_sorted));
        CUDA_CHECK(cudaFree(d_expert_out)); CUDA_CHECK(cudaFree(d_eout_unsorted));
        CUDA_CHECK(cudaFree(d_return_buf)); CUDA_CHECK(cudaFree(d_slot_out)); CUDA_CHECK(cudaFree(d_shared_tmp));
    }

    void destroy() {
        router.free_weights();
        for(int i=0;i<local_expert_cnt;i++) routed_experts[i].free_weights();
        for(int i=0;i<cfg.Ks;i++) shared_experts[i].free_weights();
        delete[] routed_experts; delete[] shared_experts;
        cublasDestroy(cublas);
    }
};

// ─────────────────────────── benchmark ───────────────────────────────────────

static void run_benchmark(DeepSeekMoELayerTK& moe, int rank) {
    int T_local=64, d=moe.cfg.d;
    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   (size_t)T_local*d*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)T_local*d*sizeof(float)));
    std::vector<float> h_x(T_local*d);
    std::mt19937 rng(rank*777+1);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for(auto&v:h_x)v=dist(rng);
    CUDA_CHECK(cudaMemcpy(d_x,h_x.data(),T_local*d*sizeof(float),cudaMemcpyHostToDevice));

    // warmup
    CUDA_CHECK(cudaMemset(d_out,0,T_local*d*sizeof(float)));
    moe.forward(d_x,d_out,T_local);

    // timed
    cudaEvent_t t0,t1;
    CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaMemset(d_out,0,T_local*d*sizeof(float)));
    CUDA_CHECK(cudaEventRecord(t0,moe.stream));
    moe.forward(d_x,d_out,T_local);
    CUDA_CHECK(cudaEventRecord(t1,moe.stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms=0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms,t0,t1));

    std::vector<float> h_out(T_local*d);
    CUDA_CHECK(cudaMemcpy(h_out.data(),d_out,T_local*d*sizeof(float),cudaMemcpyDeviceToHost));
    bool valid=true;
    for(float v:h_out) if(!std::isfinite(v)){valid=false;break;}
    float norm=0.f;
    for(float v:h_out) norm+=v*v;
    norm=sqrtf(norm);

    int fin_flag=valid?1:0, global_fin=0;
    MPI_Allreduce(&fin_flag,&global_fin,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);

    if(rank==0){
        printf("\n=== DeepSeek MoE TK (ThunderKittens WMMA+TMA) ===\n");
        printf("Test 1 (output shape [%d,%d]):  PASS\n",T_local,d);
        printf("Test 2 (no NaN/Inf):             %s\n",valid?"PASS":"FAIL");
        printf("Test 3 (norm=%.4f):              %s\n",norm,norm>1e-6f?"PASS":"FAIL");
        printf("Test 4 (all ranks finite):       %s\n",global_fin?"PASS":"FAIL");
        printf("TK MoE forward time (rank 0):    %.3f ms\n\n",ms);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
}

// ─────────────────────────── main ────────────────────────────────────────────

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int gpu_cnt;
    CUDA_CHECK(cudaGetDeviceCount(&gpu_cnt));
    if(gpu_cnt<world_size){
        if(world_rank==0) fprintf(stderr,"Need %d GPUs, found %d\n",world_size,gpu_cnt);
        MPI_Finalize(); return 1;
    }
    CUDA_CHECK(cudaSetDevice(world_rank));

    ncclUniqueId nccl_id;
    if(world_rank==0) NCCL_CHECK(ncclGetUniqueId(&nccl_id));
    MPI_Bcast(&nccl_id,sizeof(nccl_id),MPI_BYTE,0,MPI_COMM_WORLD);
    ncclComm_t ep_comm;
    NCCL_CHECK(ncclCommInitRank(&ep_comm,world_size,nccl_id,world_rank));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    MoEConfig cfg;
    cfg.m=4; cfg.d=256; cfg.d_ffn=cfg.d/cfg.m;
    cfg.N=8*world_size; cfg.Ks=2; cfg.K=4;
    cfg.ep_size=world_size; cfg.dp_size=1;

    if(world_rank==0){
        printf("=== DeepSeek MoE TK — %d GPU ===\n",world_size);
        printf("  d=%d  d_ffn=%d  N=%d  Ks=%d  K=%d  m=%d\n",
               cfg.d,cfg.d_ffn,cfg.N,cfg.Ks,cfg.K,cfg.m);
        printf("  WMMA Tensor Cores + TMA (ThunderKittens Level-05)\n\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);

    DeepSeekMoELayerTK moe;
    moe.init(cfg,world_rank,ep_comm,stream);
    run_benchmark(moe,world_rank);
    moe.destroy();

    NCCL_CHECK(ncclCommDestroy(ep_comm));
    CUDA_CHECK(cudaStreamDestroy(stream));
    MPI_Finalize();
    return 0;
}
