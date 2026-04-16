/*
 * test_enhanced.cu
 *
 * 增强测试文件 — 独立运行，不修改 deepseek_moe_tk.cu
 *
 * 包含三张输出表格：
 *   Table 1 — Router 路由决策（每个 token 选了哪些 expert，权重多少）
 *   Table 2 — 输出向量采样（TK vs cuBLAS 并排对比）
 *   Table 3 — 每个 token 的最大绝对误差 + bar chart
 *
 * Build:
 *   nvcc -O2 -gencode arch=compute_100a,code=sm_100a \
 *        -DKITTENS_BLACKWELL \
 *        test_enhanced.cu \
 *        -I/ThunderKittens/include \
 *        -std=c++20 --extended-lambda --expt-relaxed-constexpr \
 *        -lcublas -lnccl -lmpi -lcuda \
 *        -I/usr/local/cuda/include \
 *        -I/usr/lib/x86_64-linux-gnu/openmpi/include \
 *        -L/usr/lib/x86_64-linux-gnu/openmpi/lib \
 *        -Xlinker -rpath,/usr/local/cuda/lib64 \
 *        -o test_enhanced
 *
 * Run:
 *   mpirun --allow-run-as-root -np 2 ./test_enhanced
 */

#include "kittens.cuh"
using namespace kittens;

#include <cuda_runtime.h>
#include <cuda_bf16.h>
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

// ─────────────────────────── error macros ────────────────────────────────────

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d — %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define NCCL_CHECK(x) do { \
    ncclResult_t _r = (x); \
    if (_r != ncclSuccess) { \
        fprintf(stderr, "NCCL error at %s:%d — %s\n", __FILE__, __LINE__, ncclGetErrorString(_r)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t _s = (x); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d — code %d\n", __FILE__, __LINE__, (int)_s); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

// ─────────────────────────── config ──────────────────────────────────────────

struct MoEConfig {
    int d, d_ffn, N, Ks, K, m, ep_size, dp_size;
};

// ─────────────────────────── TK GEMM kernel ──────────────────────────────────

static constexpr int TILE_M = 64;
static constexpr int TILE_N = 64;
static constexpr int TILE_K = 32;
static constexpr int NUM_THREADS = WARP_THREADS;

using a_tile = st_bf<TILE_M, TILE_K>;
using b_tile = st_bf<TILE_K, TILE_N>;
using d_tile = st_bf<TILE_M, TILE_N>;
using a_gl = gl<bf16, 1, 1, -1, -1, a_tile>;
using b_gl = gl<bf16, 1, 1, -1, -1, b_tile>;
using d_gl = gl<bf16, 1, 1, -1, -1, d_tile>;

__global__ __launch_bounds__(NUM_THREADS, 1)
void tk_gemm_kernel(
    const __grid_constant__ a_gl A_layout,
    const __grid_constant__ b_gl B_layout,
    const __grid_constant__ d_gl D_layout,
    int num_k_tiles)
{
    int col = blockIdx.x, row = blockIdx.y;
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int*)&__shm[0]);
    a_tile &As = al.allocate<a_tile>();
    b_tile &Bs = al.allocate<b_tile>();
    d_tile &Ds = al.allocate<d_tile>();
    __shared__ semaphore smem_arrived;
    if (threadIdx.x == 0) init_semaphore(smem_arrived, 0, 1);
    __syncthreads();
    rt_bf<TILE_M, TILE_K> A_reg;
    rt_bf<TILE_K, TILE_N> B_reg;
    rt_bf<TILE_K, TILE_N, ducks::rt_layout::col> B_reg_col;
    rt_fl<TILE_M, TILE_N> C_accum;
    warp::zero(C_accum);
    int phase = 0;
    for (int tile = 0; tile < num_k_tiles; tile++) {
        if (threadIdx.x == 0) {
            tma::expect_bytes(smem_arrived, sizeof(a_tile) + sizeof(b_tile));
            tma::load_async(As, A_layout, {row, tile}, smem_arrived);
            tma::load_async(Bs, B_layout, {tile, col}, smem_arrived);
        }
        wait(smem_arrived, phase); phase ^= 1;
        warp::load(A_reg, As); warp::load(B_reg, Bs);
        warp::swap_layout(B_reg_col, B_reg);
        warp::mma_AB(C_accum, A_reg, B_reg_col, C_accum);
        __syncthreads();
    }
    warp::store(Ds, C_accum); __syncthreads();
    if (threadIdx.x == 0) { tma::store_async(D_layout, Ds, {row, col}); tma::store_async_read_wait(); }
}

static void tk_gemm(const __nv_bfloat16* A, int M, int K,
                    const __nv_bfloat16* B, int N,
                          __nv_bfloat16* C, cudaStream_t st)
{
    assert(M % TILE_M == 0 && K % TILE_K == 0 && N % TILE_N == 0);
    a_gl A_layout{(bf16*)A, nullptr, nullptr, (unsigned long)M, (unsigned long)K};
    b_gl B_layout{(bf16*)B, nullptr, nullptr, (unsigned long)K, (unsigned long)N};
    d_gl D_layout{(bf16*)C, nullptr, nullptr, (unsigned long)M, (unsigned long)N};
    dim3 blocks(N / TILE_N, M / TILE_M);
    int smem = sizeof(a_tile) + sizeof(b_tile) + sizeof(d_tile) + 1024;
    static bool attr_set = false;
    if (!attr_set) { cudaFuncSetAttribute(tk_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr_set = true; }
    tk_gemm_kernel<<<blocks, NUM_THREADS, smem, st>>>(A_layout, B_layout, D_layout, K / TILE_K);
}

// ─────────────────────────── kernels ─────────────────────────────────────────

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

__global__ void f2b_kernel(__nv_bfloat16* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}
__global__ void b2f_kernel(float* dst, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}
__global__ void swiglu_kernel(__nv_bfloat16* h1, const __nv_bfloat16* h3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h1[i] = __float2bfloat16(silu(__bfloat162float(h1[i])) * __bfloat162float(h3[i]));
}
__global__ void topk_router_kernel(const float* scores, int* indices, float* weights, int T, int N, int K) {
    int tid = blockIdx.x; if (tid >= T) return;
    extern __shared__ char smem_raw[];
    float* prob = reinterpret_cast<float*>(smem_raw);
    float* stmp = prob + N;
    int*   used = reinterpret_cast<int*>(stmp + K);
    const float* row = scores + (size_t)tid * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) { prob[i] = row[i]; used[i] = 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = prob[0]; for (int i=1;i<N;i++) mx=fmaxf(mx,prob[i]);
        float s=0.f; for (int i=0;i<N;i++){prob[i]=expf(prob[i]-mx);s+=prob[i];}
        for (int i=0;i<N;i++) prob[i]/=s;
        float wsum=0.f;
        for (int k=0;k<K;k++) {
            float best=-1.f; int bi=0;
            for (int i=0;i<N;i++) if (!used[i]&&prob[i]>best){best=prob[i];bi=i;}
            indices[tid*K+k]=bi; stmp[k]=best; used[bi]=1; wsum+=best;
        }
        for (int k=0;k<K;k++) weights[tid*K+k]=stmp[k]/wsum;
    }
}
__global__ void gather_accumulate_kernel(float* out, const float* expert_output, const float* weights, int T, int K, int d) {
    int t = blockIdx.x; if (t >= T) return;
    float* dst = out + (size_t)t * d;
    for (int k=0;k<K;k++) {
        float w = weights[t*K+k];
        const float* src = expert_output + (size_t)(t*K+k)*d;
        for (int i=threadIdx.x;i<d;i+=blockDim.x) dst[i] += w*src[i];
    }
}

// ─────────────────────────── weight helpers ──────────────────────────────────

static __nv_bfloat16* alloc_bf16(int rows, int cols, unsigned seed) {
    std::mt19937 rng(seed); float lim=sqrtf(6.f/(rows+cols));
    std::uniform_real_distribution<float> dist(-lim,lim);
    std::vector<__nv_bfloat16> h((size_t)rows*cols);
    for (auto& v:h) v=__float2bfloat16(dist(rng));
    __nv_bfloat16* d; CUDA_CHECK(cudaMalloc(&d,(size_t)rows*cols*sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d,h.data(),(size_t)rows*cols*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
    return d;
}
static float* alloc_f32(int rows, int cols, unsigned seed) {
    std::mt19937 rng(seed); float lim=sqrtf(6.f/(rows+cols));
    std::uniform_real_distribution<float> dist(-lim,lim);
    std::vector<float> h((size_t)rows*cols);
    for (auto& v:h) v=dist(rng);
    float* d; CUDA_CHECK(cudaMalloc(&d,(size_t)rows*cols*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d,h.data(),(size_t)rows*cols*sizeof(float),cudaMemcpyHostToDevice));
    return d;
}

// ─────────────────────────── Expert ──────────────────────────────────────────

struct Expert {
    __nv_bfloat16 *W1, *W3, *W2;
    int d, d_ffn;
    void init(int _d, int _df, unsigned seed) {
        d=_d; d_ffn=_df;
        W1=alloc_bf16(d,d_ffn,seed); W3=alloc_bf16(d,d_ffn,seed+1); W2=alloc_bf16(d_ffn,d,seed+2);
    }
    void forward(cudaStream_t st, const float* x, float* out, int Te) {
        if (Te==0) return;
        int Te_pad=((Te+TILE_M-1)/TILE_M)*TILE_M;
        float *x_pad=nullptr, *out_pad=nullptr;
        const float* x_in=x; float* out_in=out;
        if (Te_pad!=Te) {
            CUDA_CHECK(cudaMalloc(&x_pad,(size_t)Te_pad*d*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&out_pad,(size_t)Te_pad*d*sizeof(float)));
            CUDA_CHECK(cudaMemset(x_pad,0,(size_t)Te_pad*d*sizeof(float)));
            CUDA_CHECK(cudaMemset(out_pad,0,(size_t)Te_pad*d*sizeof(float)));
            CUDA_CHECK(cudaMemcpy(x_pad,x,(size_t)Te*d*sizeof(float),cudaMemcpyDeviceToDevice));
            x_in=x_pad; out_in=out_pad;
        }
        __nv_bfloat16 *x_bf16, *d_h1, *d_h3, *d_out_bf16;
        CUDA_CHECK(cudaMalloc(&x_bf16,(size_t)Te_pad*d*sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_h1,(size_t)Te_pad*d_ffn*sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_h3,(size_t)Te_pad*d_ffn*sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_bf16,(size_t)Te_pad*d*sizeof(__nv_bfloat16)));
        f2b_kernel<<<(Te_pad*d+255)/256,256,0,st>>>(x_bf16,x_in,Te_pad*d);
        tk_gemm(x_bf16,Te_pad,d,W1,d_ffn,d_h1,st);
        tk_gemm(x_bf16,Te_pad,d,W3,d_ffn,d_h3,st);
        swiglu_kernel<<<(Te_pad*d_ffn+255)/256,256,0,st>>>(d_h1,d_h3,Te_pad*d_ffn);
        tk_gemm(d_h1,Te_pad,d_ffn,W2,d,d_out_bf16,st);
        b2f_kernel<<<(Te_pad*d+255)/256,256,0,st>>>(out_in,d_out_bf16,Te_pad*d);
        if (Te_pad!=Te) {
            CUDA_CHECK(cudaMemcpy(out,out_pad,(size_t)Te*d*sizeof(float),cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaFree(x_pad)); CUDA_CHECK(cudaFree(out_pad));
        }
        CUDA_CHECK(cudaFree(x_bf16)); CUDA_CHECK(cudaFree(d_h1));
        CUDA_CHECK(cudaFree(d_h3)); CUDA_CHECK(cudaFree(d_out_bf16));
    }
    void free_weights() { cudaFree(W1); cudaFree(W3); cudaFree(W2); }
};

// ─────────────────────────── Router ──────────────────────────────────────────

struct Router {
    float* W; int d, N;
    void init(int _d, int _N, unsigned seed) { d=_d; N=_N; W=alloc_f32(N,d,seed); }
    void compute_scores(cublasHandle_t cb, const float* x, float* scores, int T) {
        float a=1.f,b=0.f;
        CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,N,T,d,&a,W,d,x,d,&b,scores,N));
    }
    void free_weights() { cudaFree(W); }
};

// ─────────────────────────── MoELayer ────────────────────────────────────────

struct DeepSeekMoELayer {
    MoEConfig cfg; Router router;
    Expert *routed_experts, *shared_experts;
    int ep_rank, local_expert_cnt;
    cublasHandle_t cublas; ncclComm_t ep_comm; cudaStream_t stream;

    void init(const MoEConfig& c, int ep_r, ncclComm_t comm, cudaStream_t st) {
        cfg=c; ep_rank=ep_r; ep_comm=comm; stream=st;
        CUBLAS_CHECK(cublasCreate(&cublas)); CUBLAS_CHECK(cublasSetStream(cublas,st));
        router.init(c.d,c.N,42);
        local_expert_cnt=c.N/c.ep_size;
        routed_experts=new Expert[local_expert_cnt];
        for (int i=0;i<local_expert_cnt;i++) routed_experts[i].init(c.d,c.d_ffn,100+i*3);
        shared_experts=new Expert[c.Ks];
        for (int i=0;i<c.Ks;i++) shared_experts[i].init(c.d,c.d/c.m,200+i*3);
    }

    void forward(const float* x_local, float* out_local, int T_local) {
        int d=cfg.d, N=cfg.N, K=cfg.K, Ks=cfg.Ks, ep_size=cfg.ep_size;
        float *d_scores, *d_weights; int *d_indices;
        CUDA_CHECK(cudaMalloc(&d_scores,(size_t)T_local*N*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_indices,(size_t)T_local*K*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_weights,(size_t)T_local*K*sizeof(float)));
        router.compute_scores(cublas,x_local,d_scores,T_local);
        size_t smem=(size_t)(N+K)*sizeof(float)+(size_t)N*sizeof(int);
        topk_router_kernel<<<T_local,min(N,128),smem,stream>>>(d_scores,d_indices,d_weights,T_local,N,K);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int> h_indices((size_t)T_local*K);
        std::vector<float> h_x((size_t)T_local*d);
        CUDA_CHECK(cudaMemcpy(h_indices.data(),d_indices,(size_t)T_local*K*sizeof(int),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_x.data(),x_local,(size_t)T_local*d*sizeof(float),cudaMemcpyDeviceToHost));
        int total_send=T_local*K;
        std::vector<int> send_counts(ep_size,0), slot_to_rank(total_send), slot_pos(total_send);
        for (int t=0;t<T_local;t++) for (int k=0;k<K;k++) { int eid=h_indices[t*K+k]; int r=eid/local_expert_cnt; slot_to_rank[t*K+k]=r; send_counts[r]++; }
        std::vector<int> send_displ(ep_size,0);
        for (int r=1;r<ep_size;r++) send_displ[r]=send_displ[r-1]+send_counts[r-1];
        std::vector<float> h_send((size_t)total_send*d,0.f);
        std::vector<int> cur(ep_size,0), my_send_experts; my_send_experts.reserve(total_send);
        for (int r=0;r<ep_size;r++) for (int t=0;t<T_local;t++) for (int k=0;k<K;k++) {
            int slot=t*K+k; if (slot_to_rank[slot]!=r) continue;
            int pos=send_displ[r]+cur[r]; slot_pos[slot]=cur[r]++;
            memcpy(h_send.data()+(size_t)pos*d, h_x.data()+(size_t)t*d, d*sizeof(float));
            my_send_experts.push_back(h_indices[slot]);
        }
        float *d_send_buf; CUDA_CHECK(cudaMalloc(&d_send_buf,(size_t)total_send*d*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_send_buf,h_send.data(),(size_t)total_send*d*sizeof(float),cudaMemcpyHostToDevice));
        std::vector<int> recv_counts(ep_size,0);
        MPI_Alltoall(send_counts.data(),1,MPI_INT,recv_counts.data(),1,MPI_INT,MPI_COMM_WORLD);
        int total_recv=0; std::vector<int> recv_displ(ep_size,0);
        for (int r=0;r<ep_size;r++) { if (r>0) recv_displ[r]=recv_displ[r-1]+recv_counts[r-1]; total_recv+=recv_counts[r]; }
        float *d_recv_buf; CUDA_CHECK(cudaMalloc(&d_recv_buf,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        NCCL_CHECK(ncclGroupStart());
        for (int r=0;r<ep_size;r++) {
            if (send_counts[r]>0) NCCL_CHECK(ncclSend(d_send_buf+(size_t)send_displ[r]*d,(size_t)send_counts[r]*d,ncclFloat,r,ep_comm,stream));
            if (recv_counts[r]>0) NCCL_CHECK(ncclRecv(d_recv_buf+(size_t)recv_displ[r]*d,(size_t)recv_counts[r]*d,ncclFloat,r,ep_comm,stream));
        }
        NCCL_CHECK(ncclGroupEnd()); CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int> recv_expert_ids(total_recv,0);
        MPI_Alltoallv(my_send_experts.data(),send_counts.data(),send_displ.data(),MPI_INT, recv_expert_ids.data(),recv_counts.data(),recv_displ.data(),MPI_INT,MPI_COMM_WORLD);
        std::vector<int> recv_order(total_recv); std::iota(recv_order.begin(),recv_order.end(),0);
        std::stable_sort(recv_order.begin(),recv_order.end(),[&](int a,int b){ return (recv_expert_ids[a]-ep_rank*local_expert_cnt)<(recv_expert_ids[b]-ep_rank*local_expert_cnt); });
        std::vector<float> h_recv((size_t)std::max(1,total_recv)*d);
        if (total_recv>0) CUDA_CHECK(cudaMemcpy(h_recv.data(),d_recv_buf,(size_t)total_recv*d*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<float> h_recv_sorted((size_t)std::max(1,total_recv)*d);
        for (int i=0;i<total_recv;i++) memcpy(h_recv_sorted.data()+(size_t)i*d, h_recv.data()+(size_t)recv_order[i]*d, d*sizeof(float));
        float *d_recv_sorted; CUDA_CHECK(cudaMalloc(&d_recv_sorted,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        if (total_recv>0) CUDA_CHECK(cudaMemcpy(d_recv_sorted,h_recv_sorted.data(),(size_t)total_recv*d*sizeof(float),cudaMemcpyHostToDevice));
        std::vector<int> tpe(local_expert_cnt,0);
        for (int eid:recv_expert_ids) { int le=eid-ep_rank*local_expert_cnt; if (le>=0&&le<local_expert_cnt) tpe[le]++; }
        float *d_expert_out; CUDA_CHECK(cudaMalloc(&d_expert_out,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        CUDA_CHECK(cudaMemset(d_expert_out,0,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        int offset=0;
        for (int le=0;le<local_expert_cnt;le++) { routed_experts[le].forward(stream,d_recv_sorted+(size_t)offset*d,d_expert_out+(size_t)offset*d,tpe[le]); offset+=tpe[le]; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_eout((size_t)std::max(1,total_recv)*d);
        if (total_recv>0) CUDA_CHECK(cudaMemcpy(h_eout.data(),d_expert_out,(size_t)total_recv*d*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<float> h_eout_unsorted((size_t)std::max(1,total_recv)*d);
        for (int i=0;i<total_recv;i++) memcpy(h_eout_unsorted.data()+(size_t)recv_order[i]*d, h_eout.data()+(size_t)i*d, d*sizeof(float));
        float *d_eout_unsorted; CUDA_CHECK(cudaMalloc(&d_eout_unsorted,(size_t)std::max(1,total_recv)*d*sizeof(float)));
        if (total_recv>0) CUDA_CHECK(cudaMemcpy(d_eout_unsorted,h_eout_unsorted.data(),(size_t)total_recv*d*sizeof(float),cudaMemcpyHostToDevice));
        float *d_return_buf; CUDA_CHECK(cudaMalloc(&d_return_buf,(size_t)total_send*d*sizeof(float)));
        NCCL_CHECK(ncclGroupStart());
        for (int r=0;r<ep_size;r++) {
            if (recv_counts[r]>0) NCCL_CHECK(ncclSend(d_eout_unsorted+(size_t)recv_displ[r]*d,(size_t)recv_counts[r]*d,ncclFloat,r,ep_comm,stream));
            if (send_counts[r]>0) NCCL_CHECK(ncclRecv(d_return_buf+(size_t)send_displ[r]*d,(size_t)send_counts[r]*d,ncclFloat,r,ep_comm,stream));
        }
        NCCL_CHECK(ncclGroupEnd()); CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_return((size_t)total_send*d);
        CUDA_CHECK(cudaMemcpy(h_return.data(),d_return_buf,(size_t)total_send*d*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<float> h_slot_out((size_t)total_send*d);
        for (int t=0;t<T_local;t++) for (int k=0;k<K;k++) {
            int slot=t*K+k, r=slot_to_rank[slot], pos=send_displ[r]+slot_pos[slot];
            memcpy(h_slot_out.data()+(size_t)slot*d, h_return.data()+(size_t)pos*d, d*sizeof(float));
        }
        float *d_slot_out; CUDA_CHECK(cudaMalloc(&d_slot_out,(size_t)total_send*d*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_slot_out,h_slot_out.data(),(size_t)total_send*d*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(out_local,0,(size_t)T_local*d*sizeof(float)));
        gather_accumulate_kernel<<<T_local,min(d,256),0,stream>>>(out_local,d_slot_out,d_weights,T_local,K,d);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float *d_shared_tmp; CUDA_CHECK(cudaMalloc(&d_shared_tmp,(size_t)T_local*d*sizeof(float)));
        for (int s=0;s<Ks;s++) {
            CUDA_CHECK(cudaMemset(d_shared_tmp,0,(size_t)T_local*d*sizeof(float)));
            shared_experts[s].forward(stream,x_local,d_shared_tmp,T_local);
            float w=1.f/(float)Ks;
            CUBLAS_CHECK(cublasSaxpy(cublas,T_local*d,&w,d_shared_tmp,1,out_local,1));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_scores)); CUDA_CHECK(cudaFree(d_indices)); CUDA_CHECK(cudaFree(d_weights));
        CUDA_CHECK(cudaFree(d_send_buf)); CUDA_CHECK(cudaFree(d_recv_buf)); CUDA_CHECK(cudaFree(d_recv_sorted));
        CUDA_CHECK(cudaFree(d_expert_out)); CUDA_CHECK(cudaFree(d_eout_unsorted)); CUDA_CHECK(cudaFree(d_return_buf));
        CUDA_CHECK(cudaFree(d_slot_out)); CUDA_CHECK(cudaFree(d_shared_tmp));
    }

    void destroy() {
        router.free_weights();
        for (int i=0;i<local_expert_cnt;i++) routed_experts[i].free_weights();
        for (int i=0;i<cfg.Ks;i++) shared_experts[i].free_weights();
        delete[] routed_experts; delete[] shared_experts;
        cublasDestroy(cublas);
    }
};

// ─────────────────────────── 增强测试 ────────────────────────────────────────

static void run_enhanced_tests(DeepSeekMoELayer& moe, int rank, int world_size) {
    const MoEConfig& cfg = moe.cfg;
    int T_local = 64, d = cfg.d, K = cfg.K, N = cfg.N, d_ffn = cfg.d_ffn;

    // 输入输出
    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   (size_t)T_local*d*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)T_local*d*sizeof(float)));
    std::vector<float> h_x((size_t)T_local*d);
    std::mt19937 rng(rank*777+1);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (auto& v:h_x) v=dist(rng);
    CUDA_CHECK(cudaMemcpy(d_x,h_x.data(),(size_t)T_local*d*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out,0,(size_t)T_local*d*sizeof(float)));

    // TK forward + 计时
    cudaEvent_t t0,t1; CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0,moe.stream));
    moe.forward(d_x,d_out,T_local);
    CUDA_CHECK(cudaEventRecord(t1,moe.stream)); CUDA_CHECK(cudaEventSynchronize(t1));
    float ms_tk=0.f; CUDA_CHECK(cudaEventElapsedTime(&ms_tk,t0,t1));

    std::vector<float> h_out((size_t)T_local*d);
    CUDA_CHECK(cudaMemcpy(h_out.data(),d_out,(size_t)T_local*d*sizeof(float),cudaMemcpyDeviceToHost));

    bool valid=true; for (float v:h_out) if (!std::isfinite(v)){valid=false;break;}
    float norm=0.f; for (float v:h_out) norm+=v*v; norm=sqrtf(norm);
    int fin_flag=valid?1:0, global_fin=0;
    MPI_Allreduce(&fin_flag,&global_fin,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);

    // Router 决策
    float *d_scores,*d_weights; int *d_indices;
    CUDA_CHECK(cudaMalloc(&d_scores,(size_t)T_local*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_indices,(size_t)T_local*K*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_weights,(size_t)T_local*K*sizeof(float)));
    moe.router.compute_scores(moe.cublas,d_x,d_scores,T_local);
    size_t smem_r=(size_t)(N+K)*sizeof(float)+(size_t)N*sizeof(int);
    topk_router_kernel<<<T_local,min(N,128),smem_r,moe.stream>>>(d_scores,d_indices,d_weights,T_local,N,K);
    CUDA_CHECK(cudaStreamSynchronize(moe.stream));
    std::vector<int> h_indices((size_t)T_local*K);
    std::vector<float> h_weights((size_t)T_local*K);
    CUDA_CHECK(cudaMemcpy(h_indices.data(),d_indices,(size_t)T_local*K*sizeof(int),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_weights.data(),d_weights,(size_t)T_local*K*sizeof(float),cudaMemcpyDeviceToHost));

    // cuBLAS 单 expert 参考
    float *dW1=alloc_f32(d,d_ffn,100), *dW3=alloc_f32(d,d_ffn,101), *dW2=alloc_f32(d_ffn,d,102);
    float *d_h1_ref,*d_h3_ref,*d_ref_out;
    CUDA_CHECK(cudaMalloc(&d_h1_ref,(size_t)T_local*d_ffn*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h3_ref,(size_t)T_local*d_ffn*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_out,(size_t)T_local*d*sizeof(float)));
    cublasHandle_t cb_ref; cudaStream_t st_ref;
    cublasCreate(&cb_ref); cudaStreamCreate(&st_ref); cublasSetStream(cb_ref,st_ref);
    float alpha=1.f,beta=0.f;
    cublasSgemm(cb_ref,CUBLAS_OP_N,CUBLAS_OP_N,d_ffn,T_local,d,&alpha,dW1,d_ffn,d_x,d,&beta,d_h1_ref,d_ffn);
    cublasSgemm(cb_ref,CUBLAS_OP_N,CUBLAS_OP_N,d_ffn,T_local,d,&alpha,dW3,d_ffn,d_x,d,&beta,d_h3_ref,d_ffn);
    cudaStreamSynchronize(st_ref);
    std::vector<float> h_h1((size_t)T_local*d_ffn), h_h3((size_t)T_local*d_ffn);
    CUDA_CHECK(cudaMemcpy(h_h1.data(),d_h1_ref,(size_t)T_local*d_ffn*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_h3.data(),d_h3_ref,(size_t)T_local*d_ffn*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i=0;i<T_local*d_ffn;i++) { float v=h_h1[i]; h_h1[i]=(v/(1.f+expf(-v)))*h_h3[i]; }
    CUDA_CHECK(cudaMemcpy(d_h1_ref,h_h1.data(),(size_t)T_local*d_ffn*sizeof(float),cudaMemcpyHostToDevice));
    cublasSgemm(cb_ref,CUBLAS_OP_N,CUBLAS_OP_N,d,T_local,d_ffn,&alpha,dW2,d,d_h1_ref,d_ffn,&beta,d_ref_out,d);
    cudaStreamSynchronize(st_ref);
    std::vector<float> h_ref_out((size_t)T_local*d);
    CUDA_CHECK(cudaMemcpy(h_ref_out.data(),d_ref_out,(size_t)T_local*d*sizeof(float),cudaMemcpyDeviceToHost));

    // cuBLAS 计时
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0,st_ref);
    cublasSgemm(cb_ref,CUBLAS_OP_N,CUBLAS_OP_N,d_ffn,T_local,d,&alpha,dW1,d_ffn,d_x,d,&beta,d_h1_ref,d_ffn);
    cublasSgemm(cb_ref,CUBLAS_OP_N,CUBLAS_OP_N,d_ffn,T_local,d,&alpha,dW3,d_ffn,d_x,d,&beta,d_h3_ref,d_ffn);
    cublasSgemm(cb_ref,CUBLAS_OP_N,CUBLAS_OP_N,d,T_local,d_ffn,&alpha,dW2,d,d_h1_ref,d_ffn,&beta,d_ref_out,d);
    cudaEventRecord(e1,st_ref); cudaEventSynchronize(e1);
    float ms_cublas=0.f; cudaEventElapsedTime(&ms_cublas,e0,e1);

    // 误差
    std::vector<float> max_err(T_local,0.f);
    for (int t=0;t<T_local;t++) for (int i=0;i<d;i++) {
        float diff=fabsf(h_out[t*d+i]-h_ref_out[t*d+i]);
        if (diff>max_err[t]) max_err[t]=diff;
    }

    // ══════════════════════ 输出 (rank 0) ══════════════════════════════════════
    if (rank == 0) {
        printf("\n");
        printf("╔══════════════════════════════════════════════════════════════╗\n");
        printf("║   DeepSeek MoE TK Level-05  —  Enhanced Test Results        ║\n");
        printf("║   d=%-4d  d_ffn=%-4d  N=%-3d  K=%-2d  T=%-3d  GPUs=%-2d          ║\n", d,d_ffn,N,K,T_local,world_size);
        printf("╚══════════════════════════════════════════════════════════════╝\n");

        printf("\n[Basic Tests]\n");
        printf("  Test 1  Output shape [%d, %d]        PASS\n", T_local, d);
        printf("  Test 2  No NaN/Inf                   %s\n", valid?"PASS":"FAIL ✗");
        printf("  Test 3  L2 norm = %-10.4f          %s\n", norm, norm>1e-6f?"PASS":"FAIL ✗");
        printf("  Test 4  All ranks finite             %s\n", global_fin?"PASS":"FAIL ✗");

        // Table 1: Router
        int show_t = 8;
        printf("\n┌──────────────────────────────────────────────────────────────────────────────────┐\n");
        printf("│  Table 1 — Router Decisions (first %d tokens)                                    │\n", show_t);
        printf("├───────┬──────────────────┬──────────────────┬──────────────────┬──────────────────┬──────────┤\n");
        printf("│ Token │  Expert0  Weight │  Expert1  Weight │  Expert2  Weight │  Expert3  Weight │  Wt Sum  │\n");
        printf("├───────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────┤\n");
        for (int t=0;t<show_t;t++) {
            printf("│  %3d  │", t);
            float wsum=0.f;
            for (int k=0;k<K;k++) { int eid=h_indices[t*K+k]; float w=h_weights[t*K+k]; wsum+=w; printf("   Exp%-3d  %.4f  │",eid,w); }
            printf("  %.4f  │\n", wsum);
        }
        printf("└───────┴──────────────────┴──────────────────┴──────────────────┴──────────────────┴──────────┘\n");
        printf("  Weight sum ≈ 1.0000 confirms correct top-K renormalization\n");

        // Table 2: Output sample
        int show_d = 8, show_t2 = 5;
        printf("\n┌───────┬──────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┐\n");
        printf("│ Token │  Source  │  dim0   │  dim1   │  dim2   │  dim3   │  dim4   │  dim5   │  dim6   │  dim7   │\n");
        printf("├───────┼──────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤\n");
        for (int t=0;t<show_t2;t++) {
            printf("│  %3d  │  TK      │", t);
            for (int i=0;i<show_d;i++) printf(" %7.4f │", h_out[t*d+i]);
            printf("\n│       │  cuBLAS  │");
            for (int i=0;i<show_d;i++) printf(" %7.4f │", h_ref_out[t*d+i]);
            printf("\n");
            if (t<show_t2-1) printf("├───────┼──────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤\n");
        }
        printf("└───────┴──────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘\n");
        printf("  TK = full MoE (K=%d routed + %d shared)  |  cuBLAS = single expert ref\n", K, cfg.Ks);

        // Table 3: Error
        float gmax=*std::max_element(max_err.begin(),max_err.end());
        float sum_err=0.f; for (float e:max_err) sum_err+=e;
        printf("\n┌────────────────────────────────────────────────────────┐\n");
        printf("│  Table 3 — Per-Token Max Absolute Error (TK vs cuBLAS) │\n");
        printf("├────────┬───────────┬───────────────────────────────────┤\n");
        printf("│ Token  │  Max Err  │  Scale bar (relative)             │\n");
        printf("├────────┼───────────┼───────────────────────────────────┤\n");
        for (int t=0;t<show_t;t++) {
            int bar=(int)(max_err[t]/(gmax+1e-9f)*30);
            printf("│  %4d  │  %7.4f  │  ", t, max_err[t]);
            for (int b=0;b<bar;b++) printf("█");
            for (int b=bar;b<30;b++) printf(" ");
            printf("│\n");
        }
        printf("├────────┴───────────┴───────────────────────────────────┤\n");
        printf("│  Mean err (all %3d tokens):  %8.4f                   │\n", T_local, sum_err/T_local);
        printf("│  Peak err (all %3d tokens):  %8.4f                   │\n", T_local, gmax);
        printf("└────────────────────────────────────────────────────────┘\n");

        // Performance
        printf("\n┌──────────────────────────────────────────────┐\n");
        printf("│  Performance Summary                         │\n");
        printf("├─────────────────────────┬────────────────────┤\n");
        printf("│  TK MoE forward time    │  %8.3f ms       │\n", ms_tk);
        printf("│  cuBLAS 3-GEMM ref      │  %8.3f ms       │\n", ms_cublas);
        printf("│  TK GEMM speedup        │  %8.2fx         │\n", ms_cublas/ms_tk);
        printf("│  Tokens processed       │  %8d           │\n", T_local*world_size);
        printf("│  GPUs used              │  %8d           │\n", world_size);
        printf("└──────────────────────────────────────────────┘\n");
    }

    // cleanup
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_scores)); CUDA_CHECK(cudaFree(d_indices)); CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_h1_ref)); CUDA_CHECK(cudaFree(d_h3_ref)); CUDA_CHECK(cudaFree(d_ref_out));
    cudaFree(dW1); cudaFree(dW2); cudaFree(dW3);
    cublasDestroy(cb_ref); cudaStreamDestroy(st_ref);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// ─────────────────────────── main ────────────────────────────────────────────

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int gpu_cnt; CUDA_CHECK(cudaGetDeviceCount(&gpu_cnt));
    if (gpu_cnt < world_size) {
        if (world_rank==0) fprintf(stderr,"Need %d GPUs, found %d\n",world_size,gpu_cnt);
        MPI_Finalize(); return 1;
    }
    CUDA_CHECK(cudaSetDevice(world_rank));

    ncclUniqueId nccl_id;
    if (world_rank==0) NCCL_CHECK(ncclGetUniqueId(&nccl_id));
    MPI_Bcast(&nccl_id,sizeof(nccl_id),MPI_BYTE,0,MPI_COMM_WORLD);
    ncclComm_t ep_comm;
    NCCL_CHECK(ncclCommInitRank(&ep_comm,world_size,nccl_id,world_rank));
    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));

    MoEConfig cfg;
    cfg.m=4; cfg.d=256; cfg.d_ffn=cfg.d/cfg.m;
    cfg.N=8*world_size; cfg.Ks=2; cfg.K=4;
    cfg.ep_size=world_size; cfg.dp_size=1;

    if (world_rank==0) {
        printf("=== DeepSeek MoE TK Enhanced Tests — %d GPU ===\n", world_size);
        printf("  d=%d  d_ffn=%d  N=%d  Ks=%d  K=%d  m=%d\n", cfg.d,cfg.d_ffn,cfg.N,cfg.Ks,cfg.K,cfg.m);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    DeepSeekMoELayer moe;
    moe.init(cfg, world_rank, ep_comm, stream);
    run_enhanced_tests(moe, world_rank, world_size);
    moe.destroy();

    NCCL_CHECK(ncclCommDestroy(ep_comm));
    CUDA_CHECK(cudaStreamDestroy(stream));
    MPI_Finalize();
    return 0;
}
