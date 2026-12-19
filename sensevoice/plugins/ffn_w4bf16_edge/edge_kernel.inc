// Edge-style CTA shape and four-stage asynchronous packed-tile pipeline.
// New BF16/FP32 WMMA adaptation; same PoC packed-byte weight layout.
// cuda_pipeline_primitives.h is included by the translation unit.
#ifndef EDGE_SELECTED_N
#define EDGE_SELECTED_N 64
#endif

template<int BN>
__device__ __forceinline__ void prefetch_stage(
    const __nv_bfloat16* A, const int8_t* Q, const __nv_bfloat16* S,
    __nv_bfloat16* sa, int8_t* sq, __nv_bfloat16* ss,
    int row0, int col0, int tile, int M, int N, int K) {
    const int tid = threadIdx.x;
    // Every copy is 16-byte aligned. Masked M rows use cp.async zero-fill.
    for (int v = tid; v < 64*64/8; v += 128) {
        int r=v/8, c=(v%8)*8;
        bool valid = row0+r<M && tile*64<K;
        const auto* src = valid ? A+(row0+r)*K+tile*64+c : A;
        __pipeline_memcpy_async(sa+r*72+c, src, 16, valid ? 0 : 16);
    }
    for (int v = tid; v < 64*(BN/2)/16; v += 128) {
        int r=v/(BN/32), c=(v%(BN/32))*16;
        bool valid = tile*64<K;
        const auto* src = valid ? Q+(tile*64+r)*(N/2)+col0/2+c : Q;
        __pipeline_memcpy_async(sq+r*(BN/2)+c, src, 16, valid ? 0 : 16);
    }
    for (int v = tid; v < BN/8; v += 128) {
        bool valid = tile*64<K;
        const auto* src = valid ? S+((tile*64)/128)*N+col0+v*8 : S;
        __pipeline_memcpy_async(ss+v*8, src, 16, valid ? 0 : 16);
    }
    __pipeline_commit();
}

template<int BN, int STAGES>
__global__ void edge_kernel(const __nv_bfloat16* A, const int8_t* Q,
                           const __nv_bfloat16* S, __nv_bfloat16* C,
                           int M, int N, int K) {
#if __CUDA_ARCH__ >= 800
    constexpr int WN=BN/4; // four N-partitioned warps; each owns all 64 rows
    constexpr int NC=WN/16;
    // Pipeline buffers hold packed B, never a full reconstructed global weight.
    // The epilogue aliases pipeline memory only AFTER all cp.async have drained.
    extern __shared__ __align__(32) unsigned char mem[];
    auto* sa=reinterpret_cast<__nv_bfloat16*>(mem);
    auto* sq=reinterpret_cast<int8_t*>(sa+STAGES*64*72);
    auto* ss=reinterpret_cast<__nv_bfloat16*>(sq+STAGES*64*(BN/2));
    auto* sb=reinterpret_cast<__nv_bfloat16*>(ss+STAGES*BN);
    const int tid=threadIdx.x, warp=tid/32;
    const int row0=blockIdx.y*64, col0=blockIdx.x*BN;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[4][NC];
    #pragma unroll
    for(int i=0;i<4;++i)
        #pragma unroll
        for(int j=0;j<NC;++j) wmma::fill_fragment(acc[i][j],0.0f);

    if constexpr(STAGES==4) {
        #pragma unroll
        for(int t=0;t<3;++t)
            prefetch_stage<BN>(A,Q,S,sa+t*4608,sq+t*64*(BN/2),ss+t*BN,row0,col0,t,M,N,K);
    }
    for(int t=0;t<K/64;++t) {
        int stage=t%STAGES;
        if constexpr(STAGES==4) {
            // Three stages preloaded; the fourth is issued before consuming t.
            int future=t+3, dst=future%4;
            prefetch_stage<BN>(A,Q,S,sa+dst*4608,sq+dst*64*(BN/2),ss+dst*BN,row0,col0,future,M,N,K);
            __pipeline_wait_prior(3);
        } else {
            prefetch_stage<BN>(A,Q,S,sa,sq,ss,row0,col0,t,M,N,K);
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        // Cooperative packed-byte decode; round q*BF16 scale back to BF16.
        for(int i=tid;i<64*BN;i+=128) {
            int r=i/BN, c=i%BN;
            unsigned byte=static_cast<uint8_t>(sq[stage*64*(BN/2)+r*(BN/2)+c/2]);
            int q=((byte>>((c&1)*4))&15); q=(q^8)-8;
            sb[r*(BN+8)+c]=__float2bfloat16_rn(float(q)*__bfloat162float(ss[stage*BN+c]));
        }
        __syncthreads();
        #pragma unroll
        for(int kk=0;kk<64;kk+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> af[4];
            wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::row_major> bf[NC];
            #pragma unroll
            for(int i=0;i<4;++i) wmma::load_matrix_sync(af[i],sa+stage*4608+i*16*72+kk,72);
            #pragma unroll
            for(int j=0;j<NC;++j) wmma::load_matrix_sync(bf[j],sb+kk*(BN+8)+warp*WN+j*16,BN+8);
            #pragma unroll
            for(int i=0;i<4;++i)
                #pragma unroll
                for(int j=0;j<NC;++j) wmma::mma_sync(acc[i][j],af[i],bf[j],acc[i][j]);
        }
        __syncthreads(); // readers finished before packed stage/sb reuse
    }
    __pipeline_wait_prior(0);
    __syncthreads();
    auto* sc=reinterpret_cast<float*>(mem);
    #pragma unroll
    for(int i=0;i<4;++i)
        #pragma unroll
        for(int j=0;j<NC;++j)
            wmma::store_matrix_sync(sc+i*16*BN+warp*WN+j*16,acc[i][j],BN,wmma::mem_row_major);
    __syncthreads();
    for(int i=tid;i<64*BN;i+=128) {
        int r=i/BN,c=i%BN;
        if(row0+r<M) C[(row0+r)*N+col0+c]=__float2bfloat16_rn(sc[i]);
    }
#endif
}

template<int BN,int STAGES>
int launch_variant(const void* a,const void* q,const void* s,void* c,int m,int n,int k,cudaStream_t stream) {
    constexpr int pipeline=STAGES*(64*72*2+64*(BN/2)+BN*2)+64*(BN+8)*2;
    constexpr int output=64*BN*4;
    constexpr int smem=pipeline>output?pipeline:output;
    auto kernel=edge_kernel<BN,STAGES>;
    static const cudaError_t configured=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
    if(configured!=cudaSuccess) return 2;
    kernel<<<dim3(n/BN,(m+63)/64),128,smem,stream>>>(
        static_cast<const __nv_bfloat16*>(a),static_cast<const int8_t*>(q),
        static_cast<const __nv_bfloat16*>(s),static_cast<__nv_bfloat16*>(c),m,n,k);
    return cudaPeekAtLastError()==cudaSuccess?0:1;
}
int launch(const void* a,const void* q,const void* s,void* c,int m,int n,int k,cudaStream_t stream) {
    if(m<=0 || !((k==512&&n==2048)||(k==2048&&n==512))) return 1;
    return launch_variant<EDGE_SELECTED_N,4>(a,q,s,c,m,n,k,stream);
}
