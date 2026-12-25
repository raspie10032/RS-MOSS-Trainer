// Specialization of the open source FlashAttention 2.8.3.post2 backward.
// Only dK/dV and the softmax derivative dot product. dQ is a separate Triton kernel.
#define FLASH_NAMESPACE rs_fa2_det
#include "flash_bwd_launch_template.h"
#include "build/dkv.h"
using namespace rs_fa2_det;
using T = Flash_bwd_kernel_traits<128,64,64,8,4,2,2,true,false,cutlass::bfloat16_t>;
constexpr int Threads = T::kNThreads, Smem = T::kSmemSize1colblock;
#define CHECK(x) do {cudaError_t err = (x); if (err!=cudaSuccess) return int(err);} while(0)
__global__ void dkv_only(KERNEL_PARAM_MODIFIER const Flash_bwd_params p) {
    rs_fa2_det::dkv::dkv_1colblock<T,false,false,false,false,false,true,false,false,false,true>(p,0,blockIdx.z,blockIdx.x);
}
extern "C" int setup(int *info) {
    CHECK(cudaFuncSetAttribute(dkv_only, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    info[0]=Smem;
    info[1]=Threads;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(info+2,dkv_only,Threads,Smem));
    info[3]=0;
    return 0;
}
extern "C" int bwd(void** args, const long long *strides, int n, int nk, int heads, float scale, int mode, cudaStream_t stream){
    // Guard arithmetic used by FlashAttention and launch dimensions, independent of resolution.
    if (n<=0 || nk<=0 || heads<1 || heads>64) return -2;
    if ((((long long)n+127)/128*128)*heads*128 > 2147483647LL ||
        (((long long)nk+127)/128*128)*heads*128 > 2147483647LL) return -2;
    Flash_bwd_params p{};
    p.q_ptr=args[0];p.k_ptr=args[1];p.v_ptr=args[2];p.do_ptr=args[3];p.o_ptr=args[4];
    p.softmax_lse_ptr=args[5];p.dq_ptr=args[6];p.dk_ptr=args[7];p.dv_ptr=args[8];
    p.dq_accum_ptr=args[9];p.dsoftmax_sum=args[10];
    #define STR(a,i) p.a##_head_stride=strides[2*i];p.a##_row_stride=strides[2*i+1]
    STR(q,0); STR(k,1); STR(v,2); STR(do,3); STR(o,4); STR(dq,6); STR(dk,7); STR(dv,8);
    p.h=p.h_k=heads;p.h_h_k_ratio=1;p.b=1;p.d=p.d_rounded=128;
    p.seqlen_q=p.total_q=n; p.seqlen_k=nk;
    const int nr=(n+127)/128*128;
    p.seqlen_q_rounded=nr; p.seqlen_k_rounded=(nk+127)/128*128;
    p.scale_softmax=p.scale_softmax_rp_dropout=scale;
    p.scale_softmax_log2=scale*M_LOG2E;
    p.p_dropout=p.rp_dropout=1.f;p.p_dropout_in_uint8_t=255;
    p.window_size_left=p.window_size_right=-1;p.is_bf16=true;p.deterministic=true;
    p.is_seqlens_k_cumulative=true;
    p.dq_accum_split_stride=nr*heads*128;
    dim3 grid((n+63)/64,1,heads), keys((nk+63)/64,1,heads);
    if (mode!=3 && mode!=4) return -1;
    // No dQ write or split scratch in this kernel.
    p.deterministic=false;
    flash_bwd_dot_do_o_kernel<false,T><<<grid,Threads,0,stream>>>(p);
    CHECK(cudaGetLastError());
    if (mode==4) return 0;  // only launch the dot product for the shared dS path
    dkv_only<<<keys,Threads,Smem,stream>>>(p);
    CHECK(cudaGetLastError());
    return 0;
}
