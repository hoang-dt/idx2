// Zen 2 gather cost: vpgatherdd ymm / vpgatherdq ymm vs 8 scalar loads, table in L1 / L2, independent chains.
// g++ -O2 -mavx2 gather.cpp -o gather && ./gather
#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <x86intrin.h>

int main()
{
  for (size_t Kb : { 16, 256, 2048 })
  {
    const size_t N = Kb * 1024 / 4;
    std::vector<uint32_t> T(N);
    for (size_t I = 0; I < N; ++I)
      T[I] = uint32_t((I * 2654435761u) % N);
    const int Iters = 1 << 22;
    const __m256i Mask = _mm256_set1_epi32(int(N - 1));
    // 4 independent index chains (throughput)
    __m256i A = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8), B = _mm256_add_epi32(A, _mm256_set1_epi32(100)),
            C = _mm256_add_epi32(A, _mm256_set1_epi32(200)), D = _mm256_add_epi32(A, _mm256_set1_epi32(300));
    uint64_t T0 = __rdtsc();
    for (int I = 0; I < Iters; ++I)
    {
      A = _mm256_and_si256(_mm256_i32gather_epi32((const int*)T.data(), A, 4), Mask);
      B = _mm256_and_si256(_mm256_i32gather_epi32((const int*)T.data(), B, 4), Mask);
      C = _mm256_and_si256(_mm256_i32gather_epi32((const int*)T.data(), C, 4), Mask);
      D = _mm256_and_si256(_mm256_i32gather_epi32((const int*)T.data(), D, 4), Mask);
    }
    uint64_t T1 = __rdtsc();
    volatile int Sink = _mm256_extract_epi32(_mm256_add_epi32(_mm256_add_epi32(A, B), _mm256_add_epi32(C, D)), 0);
    // scalar: 4 x 8 independent load chains
    uint32_t S[32];
    for (int K = 0; K < 32; ++K)
      S[K] = K;
    uint64_t T2 = __rdtsc();
    for (int I = 0; I < Iters; ++I)
      for (int K = 0; K < 32; ++K)
        S[K] = T[S[K]] & uint32_t(N - 1);
    uint64_t T3 = __rdtsc();
    uint32_t Acc = 0;
    for (int K = 0; K < 32; ++K)
      Acc += S[K];
    Sink = Sink + int(Acc);
    // 64-bit gather (4 lanes)
    __m128i Ix = _mm_setr_epi32(1, 2, 3, 4), Iy = _mm_setr_epi32(9, 10, 11, 12);
    const __m128i M4 = _mm_set1_epi32(int(N / 2 - 1));
    uint64_t T4 = __rdtsc();
    for (int I = 0; I < Iters; ++I)
    {
      __m256i G = _mm256_i32gather_epi64((const long long*)T.data(), Ix, 8);
      __m256i H = _mm256_i32gather_epi64((const long long*)T.data(), Iy, 8);
      Ix = _mm_and_si128(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(G, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))), M4);
      Iy = _mm_and_si128(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(H, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))), M4);
    }
    uint64_t T5 = __rdtsc();
    Sink = Sink + _mm_extract_epi32(_mm_add_epi32(Ix, Iy), 0);
    printf("table %5zu KB: vpgatherdd ymm %.2f tsc/gather (%.2f per element), scalar %.2f tsc/load, vpgatherdq "
           "ymm %.2f tsc/gather\n",
           Kb, double(T1 - T0) / (4.0 * Iters), double(T1 - T0) / (32.0 * Iters), double(T3 - T2) / (32.0 * Iters),
           double(T5 - T4) / (2.0 * Iters));
  }
  return 0;
}
