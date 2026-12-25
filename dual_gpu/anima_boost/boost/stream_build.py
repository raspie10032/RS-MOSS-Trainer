"""Specialize only the temporary FlashAttention header for the separate dS producer.
Q and dO move in lockstep. The current (read) bank and next (write) bank are disjoint.
"""


def pipeline(s, once):
    s = once(
        s,
        "sdO.data() + size(sdO), typename Kernel_traits::SmemLayoutKV",
        "sdO.data() + 2 * size(sdO), typename Kernel_traits::SmemLayoutKV",
    )
    s = once(
        s,
        "tQsQ.data() = tQsQ.data() + size(sQ);",
        """tQsQ.data() = tQsQ.data() + size(sQ);
        tdOsdO.data() = tdOsdO.data() + size(sdO);
        tdPsdO.data() = tdPsdO.data() + size(sdO);
        tdVsdOt.data() = tdVsdOt.data() + size(sdO);""",
    )
    # Stage next pair into the opposite bank just after the barrier. Both input
    # descriptors must remain on the current bank through the two dK/dV GEMMs.
    copy = s.index("        if (Double_buffer && m_block > m_block_min) {")
    end = s.index("        Tensor dS_reshaped", copy)
    s = s[:copy] + s[end:]
    sync = s.index("        __syncthreads(); // Need syncthreads since")
    end = s.index("        FLASH_NAMESPACE::gemm(acc_dk,", sync)
    lse = s.index("        if (m_block > m_block_min) {\n            gLSE.data()", sync)
    lse_end = s.index("        if (!Is_last)", lse)
    s = s[:sync] + s[lse:lse_end] + s[end:]
    s = once(
        s,
        "        Tensor dP_sum = make_fragment_like(lse);",
        """        static_assert(Double_buffer && !Is_first && !Is_last && Seq_parallel);
        const int rs_shift = (m_block & 1) ? -int(size(sQ)) : int(size(sQ));
        if (m_block > m_block_min) {
            tQsQ.data() = tQsQ.data() + rs_shift;
            tdOsdO.data() = tdOsdO.data() + rs_shift;
            tQgQ.data() = tQgQ.data() + -int(kBlockM * params.q_row_stride);
            tdOgdO.data() = tdOgdO.data() + -int(kBlockM * params.do_row_stride);
            FLASH_NAMESPACE::copy<true, true>(gmem_tiled_copy_QKV, tQgQ, tQsQ, tQcQ, tQpQ);
            FLASH_NAMESPACE::copy<true, true>(gmem_tiled_copy_dO, tdOgdO, tdOsdO, tQcQ, tQpQ);
            FLASH_NAMESPACE::cp_async_fence();
        }
        Tensor dP_sum = make_fragment_like(lse);""",
    )
    s = once(
        s,
        "tdKsQt.data() = tdKsQt.data() + (m_block % 2 == 0 ? size(sQ) : -size(sQ));",
        """if (m_block > m_block_min) {
                tdKsQt.data() = tdKsQt.data() + rs_shift;
                tSsQ.data() = tSsQ.data() + rs_shift;
                tdVsdOt.data() = tdVsdOt.data() + rs_shift;
                tdPsdO.data() = tdPsdO.data() + rs_shift;
            }""",
    )
    return s


def specialize_ada(work, once):
    # Adapt only the temporary copy of FlashAttention and the launcher.
    # Ada allocates 16 KiB more shared memory to double-buffer dO with Q.
    hdr = work / "build/dkv.h"
    needle = "cute::copy(smem_tiled_copy_PdS, tdSadS, tdSsdS);\n        __syncthreads();"
    hdr.write_text(
        once(
            hdr.read_text(),
            needle,
            needle
            + r"""
    // sdS is already in logical order after the cross-warp scatter.
    // Write whole 16-byte segments, including the last padded tile.
    static_assert(kBlockM==64 && kBlockN==64 && Kernel_traits::kNThreads==256);
    const int rs_n = params.seqlen_q_rounded;
    Element *rs_ds = reinterpret_cast<Element *>(params.dq_accum_ptr)
                  + blockIdx.z*rs_n*rs_n + m_block*kBlockM*rs_n + n_block*kBlockN;
    #pragma unroll
    for (int i=0; i<64; i+=32) {
        int row=i+tidx/8, col=(tidx%8)*8;
        *reinterpret_cast<uint4 *>(rs_ds+row*rs_n+col)=*reinterpret_cast<uint4 *>(&sdS(row,col));
    }
""",
        )
    )
    code = (work / "kv.cu").read_text()
    code = once(
        code,
        "dkv_only(KERNEL_PARAM_MODIFIER const Flash_bwd_params p)",
        "dkv_only(KERNEL_PARAM_MODIFIER const Flash_bwd_params p, int start)",
    )
    code = once(code, "(p,0,blockIdx.z,blockIdx.x);", "(p,0,blockIdx.z+start,blockIdx.x);")
    code = once(code, "int mode, cudaStream_t", "int mode, int group, cudaStream_t")
    code = once(
        code,
        "if (mode!=3 && mode!=4) return -1;",
        "if (mode < 0 || group < 1 || mode > heads-group || n != nk || (long long)nr * nr * group >= 2147483648LL) return -1;",
    )
    code = (
        code[: code.index("    flash_bwd_dot_do_o_kernel")]
        + """
grid.z=group;
dkv_only<<<grid,Threads,Smem,stream>>>(p,mode);
CHECK(cudaGetLastError());
return 0;
}
"""
    )
    hdr.write_text(pipeline(hdr.read_text(), once))
    code = once(code, "Smem = T::kSmemSize1colblock;", "Smem = T::kSmemSize1colblock + 16384;")
    (work / "kv.cu").write_text(code)
