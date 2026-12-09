// Memory bandwidth on marie: read (sum), write (store), copy, in-place read-modify-write, over 1 GB arrays,
// pre-touched, best of 5. g++ -O3 -march=native -fopenmp bw.cpp -o bw ; OMP_NUM_THREADS=16 OMP_PROC_BIND=... ./bw
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double Now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv)
{
  const size_t N = size_t(argc > 1 ? atof(argv[1]) : 1024) * (1 << 20) / 4; // floats
  float* A = (float*)aligned_alloc(64, N * 4);
  float* B = (float*)aligned_alloc(64, N * 4);
#pragma omp parallel for schedule(static)
  for (size_t I = 0; I < N; ++I)
    A[I] = B[I] = float(I & 1023);
  const double GB = N * 4 / 1e9;
  auto Best = [&](const char* Name, double Bytes, auto F) {
    double Bt = 1e9;
    for (int R = 0; R < 5; ++R)
    {
      double T0 = Now();
      F();
      Bt = std::min(Bt, Now() - T0);
    }
    printf("%-22s %7.1f GB/s  (%6.1f ms)\n", Name, Bytes / Bt, Bt * 1e3);
  };
  volatile float Sink = 0;
  Best("read", GB, [&] {
    float S = 0;
#pragma omp parallel for schedule(static) reduction(+ : S)
    for (size_t I = 0; I < N; I += 8)
    {
      __m256 V = _mm256_load_ps(A + I);
      S += V[0];
    }
    Sink = S;
  });
  Best("read (all lanes)", GB, [&] {
    __m256 S = _mm256_setzero_ps();
    float T = 0;
#pragma omp parallel reduction(+ : T)
    {
      __m256 Sl = _mm256_setzero_ps();
#pragma omp for schedule(static)
      for (size_t I = 0; I < N; I += 8)
        Sl = _mm256_add_ps(Sl, _mm256_load_ps(A + I));
      T += Sl[0] + Sl[7];
    }
    Sink = T;
    (void)S;
  });
  Best("write (store)", GB, [&] {
#pragma omp parallel for schedule(static)
    for (size_t I = 0; I < N; I += 8)
      _mm256_store_ps(B + I, _mm256_set1_ps(1.f));
  });
  Best("write (stream)", GB, [&] {
#pragma omp parallel for schedule(static)
    for (size_t I = 0; I < N; I += 8)
      _mm256_stream_ps(B + I, _mm256_set1_ps(1.f));
  });
  Best("copy (store)", 2 * GB, [&] {
#pragma omp parallel for schedule(static)
    for (size_t I = 0; I < N; I += 8)
      _mm256_store_ps(B + I, _mm256_load_ps(A + I));
  });
  Best("copy (stream)", 2 * GB, [&] {
#pragma omp parallel for schedule(static)
    for (size_t I = 0; I < N; I += 8)
      _mm256_stream_ps(B + I, _mm256_load_ps(A + I));
  });
  Best("in place r+w", 2 * GB, [&] {
#pragma omp parallel for schedule(static)
    for (size_t I = 0; I < N; I += 8)
      _mm256_store_ps(A + I, _mm256_mul_ps(_mm256_load_ps(A + I), _mm256_set1_ps(1.0001f)));
  });
  // fresh allocation + first touch (page faults), as a library that mallocs its output
  Best("malloc+touch", GB, [&] {
    float* C = (float*)malloc(N * 4);
#pragma omp parallel for schedule(static)
    for (size_t I = 0; I < N; I += 1024)
      C[I] = 1.f;
    Sink = C[N / 2];
    free(C);
  });
  return 0;
}
