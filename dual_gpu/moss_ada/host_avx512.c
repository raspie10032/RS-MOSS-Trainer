#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

// One vector per iteration. Keep the reference rounding boundaries.
void adam_pack(float *w, float *m, float *v, const float *g, uint16_t *out,
               size_t n, int threads, float clip, float decay, float rate, float bias) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < n; i += 16) {
        __m512 x = _mm512_loadu_ps(g+i) * clip;
        __m512 a = _mm512_loadu_ps(m+i);
        __m512 b = _mm512_loadu_ps(v+i);
        __m512 p = _mm512_loadu_ps(w+i) * decay;
        a = _mm512_fmadd_ps(x-a, _mm512_set1_ps(.1f), a);
        b = _mm512_fmadd_ps(x*.001f, x, b*.999f);
        p = p - (a*rate) / (_mm512_sqrt_ps(b)/bias + 1e-8f);
        _mm512_storeu_ps(m+i, a);
        _mm512_storeu_ps(v+i, b);
        _mm512_storeu_ps(w+i, p);
        if (out) {
            // Integer RNE also preserves FP32 subnormals, unlike vcvtneps2bf16.
            __m512i u = _mm512_castps_si512(p);
            __m512i odd = _mm512_srli_epi32(u,16) & _mm512_set1_epi32(1);
            u = _mm512_add_epi32(u, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff)));
            _mm512_mask_cvtepi32_storeu_epi16(out+i, 0xffff, _mm512_srli_epi32(u,16));
        }
    }
}
