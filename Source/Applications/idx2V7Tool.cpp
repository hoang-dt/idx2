/* Stream v7 (progressive off, CPU): compress, decompress, check.
  idx2V7Tool c <in.raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]
      compress (tolerance = rel tol x value range), decompress, print size, PSNR, times (best of reps) as JSON
  idx2V7Tool d <in.bin> <out.raw> [threads]   decompress a stream to a raw file
  idx2V7Tool lift nx ny nz f32|f64 [reps] [threads]   time the v7 lifting kernels (XY planes, Z) on random data */

#include "../Core/idx2V7Codec.h"
#include "../Core/idx2V7Lift.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__)
#include <x86intrin.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* a buffer of N bytes, on 2 MB pages if Huge (madvise before the first touch; experiment IDX2V7_HUGE), zeroed */
struct big_buf
{
  uint8_t* P = nullptr;
  size_t N = 0;
  bool Mapped = false;
  big_buf(size_t N0, bool Huge) : N(N0)
  {
#if defined(__linux__)
    if (Huge)
    {
      const size_t A = size_t(2) << 20;
      void* Q = mmap(nullptr, (N + A - 1) / A * A, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (Q != MAP_FAILED)
      {
        madvise(Q, (N + A - 1) / A * A, MADV_HUGEPAGE);
        P = (uint8_t*)Q;
        Mapped = true;
      }
    }
#endif
    if (!P)
      P = (uint8_t*)malloc(N ? N : 1);
    memset(P, 0, N);
  }
  ~big_buf()
  {
#if defined(__linux__)
    if (Mapped)
    {
      const size_t A = size_t(2) << 20;
      munmap(P, (N + A - 1) / A * A);
      return;
    }
#endif
    free(P);
  }
  uint8_t* data() { return P; }
  size_t size() const { return N; }
};

static int
HugeMode()
{
  return getenv("IDX2V7_HUGE") ? atoi(getenv("IDX2V7_HUGE")) : 0;
}

static bool
ReadFile(const char* F, std::vector<uint8_t>* B)
{
  FILE* Fp = fopen(F, "rb");
  if (!Fp)
    return false;
  fseek(Fp, 0, SEEK_END);
  const long N = ftell(Fp);
  fseek(Fp, 0, SEEK_SET);
  B->resize(size_t(N));
  const bool Ok = fread(B->data(), 1, B->size(), Fp) == B->size();
  fclose(Fp);
  return Ok;
}

static bool
WriteFile(const char* F, const void* D, size_t N)
{
  FILE* Fp = fopen(F, "wb");
  if (!Fp)
    return false;
  const bool Ok = fwrite(D, 1, N, Fp) == N;
  fclose(Fp);
  return Ok;
}

static double
NowS()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> static void
Compare(const T* A, const T* B, size_t N, double* MaxErr, double* Psnr)
{
  double Lo = A[0], Hi = A[0], Se = 0, Me = 0;
  for (size_t I = 0; I < N; ++I)
  {
    Lo = std::min(Lo, double(A[I]));
    Hi = std::max(Hi, double(A[I]));
    const double E = double(A[I]) - double(B[I]);
    Se += E * E;
    Me = std::max(Me, std::fabs(E));
  }
  *MaxErr = Me;
  *Psnr = 20 * std::log10((Hi - Lo) / std::sqrt(Se / double(N)));
}

template <typename Real> static int
LiftBench(int NX, int NY, int NZ, int Reps, int NT)
{
  const int64_t NV = int64_t(NX) * NY * NZ, PS = int64_t(NX) * NY;
  std::vector<Real> A(static_cast<size_t>(NV)), Src(static_cast<size_t>(NV));
  uint32_t R = 12345;
  for (int64_t I = 0; I < NV; ++I)
  {
    R = R * 1664525u + 1013904223u;
    Src[size_t(I)] = Real(double(R >> 8) / 16777216.0 * 100.0 + 1000.0);
  }
  memcpy(A.data(), Src.data(), size_t(NV) * sizeof(Real));
  const char* Env = getenv("LB_ZCH");
  const int64_t Ch = Env ? atoll(Env) : 4096;
  const int64_t NCh = (PS + Ch - 1) / Ch;
  double Best[4] = { 1e30, 1e30, 1e30, 1e30 };
  const int Ph = getenv("LB_PHASE") ? atoi(getenv("LB_PHASE")) : 15; // (bits: forward XY, forward Z, inverse XY, inverse Z)
  for (int Rp = 0; Rp < Reps; ++Rp)
  {
    double T[5];
    if (Ph != 15)
      memcpy(A.data(), Src.data(), size_t(NV) * sizeof(Real));
    T[0] = NowS();
    if (Ph & 1)
    {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int Z = 0; Z < NZ; ++Z)
        idx2v7::Lift97XY<Real>(true, A.data(), NX, NY, NX, PS, Z, Z + 1, Src.data(), sizeof(Real) == 8, 1000.0, 0);
    }
    T[1] = NowS();
    if (Ph & 2)
    {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int64_t C = 0; C < NCh; ++C)
        idx2v7::Lift97Z<Real>(true, A.data(), NZ, PS, C * Ch, std::min(PS, (C + 1) * Ch), 0);
    }
    T[2] = NowS();
    if (Ph & 4)
    {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int Z = 0; Z < NZ; ++Z)
        idx2v7::Lift97XY<Real>(false, A.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
    }
    T[3] = NowS();
    if (Ph & 8)
    {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int64_t C = 0; C < NCh; ++C)
        idx2v7::Lift97Z<Real>(false, A.data(), NZ, PS, C * Ch, std::min(PS, (C + 1) * Ch), 1000.0);
    }
    T[4] = NowS();
    for (int K = 0; K < 4; ++K)
      Best[K] = std::min(Best[K], T[K + 1] - T[K]);
  }
  double Me = 0;
  for (int64_t I = 0; I < NV; ++I)
    Me = std::max(Me, std::fabs(double(A[size_t(I)]) - double(Src[size_t(I)])));
  const double Mb = double(NV) * sizeof(Real) / 1e6;
  printf("{\"lift\":\"%dx%dx%d\",\"type\":\"%s\",\"threads\":%d,\"fxy_ms\":%.2f,\"fz_ms\":%.2f,\"ixy_ms\":%.2f,"
         "\"iz_ms\":%.2f,\"fxy_mbs\":%.0f,\"fz_mbs\":%.0f,\"ixy_mbs\":%.0f,\"iz_mbs\":%.0f,\"maxerr\":%.3g}\n",
         NX, NY, NZ, sizeof(Real) == 8 ? "f64" : "f32", NT, Best[0] * 1e3, Best[1] * 1e3, Best[2] * 1e3, Best[3] * 1e3,
         Mb / Best[0], Mb / Best[1], Mb / Best[2], Mb / Best[3], Me);
  return 0;
}

/* sepz nx ny nz passes [reps] [threads]: the separable multi-pass Z lifting (forward, inverse) of a random array */
static int
SepZBench(int NX, int NY, int NZ, int NP, int Reps, int NT)
{
  const int64_t NV = int64_t(NX) * NY * NZ, PS = int64_t(NX) * NY;
  std::vector<float> A(static_cast<size_t>(NV)), Src(static_cast<size_t>(NV));
  uint32_t R = 12345;
  for (int64_t I = 0; I < NV; ++I)
  {
    R = R * 1664525u + 1013904223u;
    Src[size_t(I)] = float(double(R >> 8) / 16777216.0 * 100.0 + 1000.0);
  }
  memcpy(A.data(), Src.data(), size_t(NV) * sizeof(float));
  const int64_t Ch = 4 * int64_t(idx2v7::SepChunk(NZ, 4));
  const int64_t NCh = (PS + Ch - 1) / Ch;
  double Best[2] = { 1e30, 1e30 };
  const int Ph = getenv("LB_PHASE") ? atoi(getenv("LB_PHASE")) : 3; // (bits: forward, inverse)
  for (int Rp = 0; Rp < Reps; ++Rp)
  {
    double T[3];
    T[0] = NowS();
    if (Ph & 1)
    {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int64_t C = 0; C < NCh; ++C)
        idx2v7::Lift97ZSep<float>(true, A.data(), NZ, PS, NP, C * Ch, std::min(PS, (C + 1) * Ch), Src.data(), false, 1000.0, 0);
    }
    T[1] = NowS();
    if (Ph & 2)
    {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int64_t C = 0; C < NCh; ++C)
        idx2v7::Lift97ZSep<float>(false, A.data(), NZ, PS, NP, C * Ch, std::min(PS, (C + 1) * Ch), nullptr, false, 0, 1000.0);
    }
    T[2] = NowS();
    for (int K = 0; K < 2; ++K)
      Best[K] = std::min(Best[K], T[K + 1] - T[K]);
  }
  double Me = 0;
  for (int64_t I = 0; I < NV; ++I)
    Me = std::max(Me, std::fabs(double(A[size_t(I)]) - double(Src[size_t(I)])));
  printf("{\"sepz\":\"%dx%dx%d\",\"passes\":%d,\"threads\":%d,\"fwd_ms\":%.2f,\"inv_ms\":%.2f,\"maxerr\":%.3g}\n", NX, NY, NZ, NP,
         NT, Best[0] * 1e3, Best[1] * 1e3, Me);
  return 0;
}

int
main(int Argc, char** Argv)
{
  if (Argc >= 6 && !strcmp(Argv[1], "sepz"))
    return SepZBench(atoi(Argv[2]), atoi(Argv[3]), atoi(Argv[4]), atoi(Argv[5]), Argc > 6 ? atoi(Argv[6]) : 5,
                     Argc > 7 ? atoi(Argv[7]) : 1);
  if (Argc >= 5 && !strcmp(Argv[1], "comm"))
  { // comm nx ny nz [passes]: forward XY then separable Z vs separable Z then XY (max abs difference)
    const int NX = atoi(Argv[2]), NY = atoi(Argv[3]), NZ = atoi(Argv[4]), NP = Argc > 5 ? atoi(Argv[5]) : 4;
    const int64_t NV = int64_t(NX) * NY * NZ, PS = int64_t(NX) * NY;
    std::vector<float> A(static_cast<size_t>(NV)), B(static_cast<size_t>(NV));
    uint32_t R = 7;
    for (int64_t I = 0; I < NV; ++I)
    {
      R = R * 1664525u + 1013904223u;
      A[size_t(I)] = float(double(R >> 8) / 16777216.0 * 2.0 - 1.0);
    }
    B = A;
    for (int Z = 0; Z < NZ; ++Z)
      idx2v7::Lift97XY<float>(true, A.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
    idx2v7::Lift97ZSep<float>(true, A.data(), NZ, PS, NP, 0, PS, nullptr, false, 0, 0);
    idx2v7::Lift97ZSep<float>(true, B.data(), NZ, PS, NP, 0, PS, nullptr, false, 0, 0);
    for (int Z = 0; Z < NZ; ++Z)
      idx2v7::Lift97XY<float>(true, B.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
    double Me = 0, Mx = 0;
    for (int64_t I = 0; I < NV; ++I)
    {
      Me = std::max(Me, std::fabs(double(A[size_t(I)]) - double(B[size_t(I)])));
      Mx = std::max(Mx, std::fabs(double(A[size_t(I)])));
    }
    printf("comm %dx%dx%d passes %d: max |XY.Z - Z.XY| %.3g (max |value| %.3g)\n", NX, NY, NZ, NP, Me, Mx);
    /* the inverse: per-level style (Z inverse then XY inverse) on A must give the input back */
    idx2v7::Lift97ZSep<float>(false, A.data(), NZ, PS, NP, 0, PS, nullptr, false, 0, 0);
    for (int Z = 0; Z < NZ; ++Z)
      idx2v7::Lift97XY<float>(false, A.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
    uint32_t R2 = 7;
    double Me2 = 0;
    for (int64_t I = 0; I < NV; ++I)
    {
      R2 = R2 * 1664525u + 1013904223u;
      Me2 = std::max(Me2, std::fabs(double(A[size_t(I)]) - double(float(double(R2 >> 8) / 16777216.0 * 2.0 - 1.0))));
    }
    printf("inverse Z then XY: max error %.3g\n", Me2);
    /* two levels: forward Z (whole), XY level 0, low pass (even x, y) -> level 1 array, XY level 1; inverse (a) old:
    XY1, insert, XY0, Z; (b) per level: Z of level 1, XY1, Z of level 0's array, insert, XY0 */
    {
      const int NX1 = (NX + 1) / 2, NY1 = (NY + 1) / 2;
      const int64_t PS1 = int64_t(NX1) * NY1, NV1 = PS1 * NZ;
      std::vector<float> V(static_cast<size_t>(NV)), L0(static_cast<size_t>(NV)), L1(static_cast<size_t>(NV1));
      uint32_t R3 = 11;
      for (int64_t I = 0; I < NV; ++I)
      {
        R3 = R3 * 1664525u + 1013904223u;
        V[size_t(I)] = float(double(R3 >> 8) / 16777216.0 * 2.0 - 1.0);
      }
      L0 = V;
      idx2v7::Lift97ZSep<float>(true, L0.data(), NZ, PS, NP, 0, PS, nullptr, false, 0, 0);
      for (int Z = 0; Z < NZ; ++Z)
        idx2v7::Lift97XY<float>(true, L0.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
      for (int Z = 0; Z < NZ; ++Z)
        for (int Y = 0; Y < NY1; ++Y)
          for (int X = 0; X < NX1; ++X)
            L1[size_t((int64_t(Z) * NY1 + Y) * NX1 + X)] = L0[size_t(int64_t(Z) * PS + int64_t(2 * Y) * NX + 2 * X)];
      for (int Z = 0; Z < NZ; ++Z)
        idx2v7::Lift97XY<float>(true, L1.data(), NX1, NY1, NX1, PS1, Z, Z + 1, nullptr, false, 0, 0);
      auto Insert = [&](std::vector<float>& D0, const std::vector<float>& D1) {
        for (int Z = 0; Z < NZ; ++Z)
          for (int Y = 0; Y < NY1; ++Y)
            for (int X = 0; X < NX1; ++X)
              D0[size_t(int64_t(Z) * PS + int64_t(2 * Y) * NX + 2 * X)] = D1[size_t((int64_t(Z) * NY1 + Y) * NX1 + X)];
      };
      auto Err = [&](const std::vector<float>& O) {
        double E = 0;
        for (int64_t I = 0; I < NV; ++I)
          E = std::max(E, std::fabs(double(O[size_t(I)]) - double(V[size_t(I)])));
        return E;
      };
      { // (a)
        std::vector<float> A0 = L0, A1 = L1;
        for (int Z = 0; Z < NZ; ++Z)
          idx2v7::Lift97XY<float>(false, A1.data(), NX1, NY1, NX1, PS1, Z, Z + 1, nullptr, false, 0, 0);
        Insert(A0, A1);
        for (int Z = 0; Z < NZ; ++Z)
          idx2v7::Lift97XY<float>(false, A0.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
        idx2v7::Lift97ZSep<float>(false, A0.data(), NZ, PS, NP, 0, PS, nullptr, false, 0, 0);
        printf("2 levels (a) XY1 insert XY0 Z: max error %.3g\n", Err(A0));
      }
      { // (b)
        std::vector<float> A0 = L0, A1 = L1;
        idx2v7::Lift97ZSep<float>(false, A1.data(), NZ, PS1, NP, 0, PS1, nullptr, false, 0, 0);
        for (int Z = 0; Z < NZ; ++Z)
          idx2v7::Lift97XY<float>(false, A1.data(), NX1, NY1, NX1, PS1, Z, Z + 1, nullptr, false, 0, 0);
        idx2v7::Lift97ZSep<float>(false, A0.data(), NZ, PS, NP, 0, PS, nullptr, false, 0, 0);
        Insert(A0, A1);
        for (int Z = 0; Z < NZ; ++Z)
          idx2v7::Lift97XY<float>(false, A0.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
        printf("2 levels (b) per-level Z: max error %.3g\n", Err(A0));
      }
    }
    return 0;
  }
  if (Argc >= 6 && !strcmp(Argv[1], "lift"))
  {
    const int NX = atoi(Argv[2]), NY = atoi(Argv[3]), NZ = atoi(Argv[4]);
    const int Reps = Argc > 6 ? std::max(1, atoi(Argv[6])) : 3, NT = Argc > 7 ? std::max(1, atoi(Argv[7])) : 1;
    return !strcmp(Argv[5], "f64") ? LiftBench<double>(NX, NY, NZ, Reps, NT) : LiftBench<float>(NX, NY, NZ, Reps, NT);
  }
  if (Argc >= 8 && !strcmp(Argv[1], "c"))
  {
    const int Dims[3] = { atoi(Argv[3]), atoi(Argv[4]), atoi(Argv[5]) };
    const bool F64 = !strcmp(Argv[6], "f64");
    const double Rel = atof(Argv[7]);
    const char* OutF = Argc > 8 && Argv[8][0] ? Argv[8] : nullptr;
    idx2v7::cpu_options O;
    O.NThreads = Argc > 9 ? atoi(Argv[9]) : 1;
    const int Reps = Argc > 10 ? std::max(1, atoi(Argv[10])) : 1;
    std::vector<uint8_t> In;
    if (!ReadFile(Argv[2], &In))
    {
      fprintf(stderr, "cannot read %s\n", Argv[2]);
      return 1;
    }
    const size_t N = size_t(Dims[0]) * Dims[1] * Dims[2];
    double Lo = 0, Hi = 0;
    for (size_t I = 0; I < N; ++I)
    {
      const double V = F64 ? ((const double*)In.data())[I] : double(((const float*)In.data())[I]);
      Lo = I ? std::min(Lo, V) : V;
      Hi = I ? std::max(Hi, V) : V;
    }
    const double Tol = Rel * (Hi - Lo);
    std::vector<uint8_t> S;
    std::string Err;
    double Te = 1e30, Td = 1e30;
    big_buf InH((HugeMode() & 2) ? In.size() : 0, true);
    if (HugeMode() & 2)
      memcpy(InH.data(), In.data(), In.size());
    const uint8_t* InP = (HugeMode() & 2) ? InH.data() : In.data();
    for (int R = 0; R < Reps; ++R)
    {
      const double T0 = NowS();
      if (!idx2v7::Compress(InP, Dims, F64, Tol, O, &S, &Err))
      {
        printf("{\"codec\":\"idx2-v7-cpu\",\"rel_eb\":%g,\"error\":\"%s\"}\n", Rel, Err.c_str());
        return 1;
      }
      Te = std::min(Te, NowS() - T0);
    }
    if (OutF)
      WriteFile(OutF, S.data(), S.size());
    big_buf Dec(In.size(), (HugeMode() & 1) != 0);
    for (int R = 0; R < Reps; ++R)
    {
      const double T0 = NowS();
      if (!idx2v7::Decompress(S.data(), S.size(), Dec.data(), O.NThreads, &Err))
      {
        printf("{\"codec\":\"idx2-v7-cpu\",\"rel_eb\":%g,\"error\":\"decompress %s\"}\n", Rel, Err.c_str());
        return 1;
      }
      Td = std::min(Td, NowS() - T0);
    }
    double Me, Ps;
    if (F64)
      Compare((const double*)In.data(), (const double*)Dec.data(), N, &Me, &Ps);
    else
      Compare((const float*)In.data(), (const float*)Dec.data(), N, &Me, &Ps);
    const double Mb = double(In.size()) / 1e6;
    printf("{\"codec\":\"idx2-v7-cpu\",\"rel_eb\":%g,\"tol\":%.9g,\"bytes\":%zu,\"bpv\":%.6f,\"psnr\":%.4f,\"maxerr\":%.6g,"
           "\"threads\":%d,\"enc_s\":%.6f,\"dec_s\":%.6f,\"enc_mbs\":%.1f,\"dec_mbs\":%.1f}\n",
           Rel, Tol, S.size(), 8.0 * S.size() / N, Ps, Me, O.NThreads, Te, Td, Mb / Te, Mb / Td);
    return 0;
  }
  if (Argc >= 3 && !strcmp(Argv[1], "dr"))
  { // dr <in.bin> [threads] [reps]: decode repeatedly into one buffer, best time
    std::vector<uint8_t> S;
    if (!ReadFile(Argv[2], &S))
      return 1;
    int Dims[3];
    bool F64 = false;
    if (!idx2v7::Peek(S.data(), S.size(), Dims, &F64))
      return 1;
    const int NT = Argc > 3 ? atoi(Argv[3]) : 1, Reps = Argc > 4 ? std::max(1, atoi(Argv[4])) : 5;
    std::vector<uint8_t> Out(size_t(Dims[0]) * Dims[1] * Dims[2] * (F64 ? 8 : 4));
    std::string Err;
    double Td = 1e30;
    for (int R = 0; R < Reps; ++R)
    {
      const double T0 = NowS();
      if (!idx2v7::Decompress(S.data(), S.size(), Out.data(), NT, &Err))
      {
        fprintf(stderr, "%s\n", Err.c_str());
        return 1;
      }
      Td = std::min(Td, NowS() - T0);
    }
    printf("{\"dec_s\":%.6f,\"dec_mbs\":%.1f,\"threads\":%d}\n", Td, double(Out.size()) / 1e6 / Td, NT);
    return 0;
  }
  if (Argc >= 4 && !strcmp(Argv[1], "d"))
  {
    std::vector<uint8_t> S;
    if (!ReadFile(Argv[2], &S))
      return 1;
    int Dims[3];
    bool F64 = false;
    if (!idx2v7::Peek(S.data(), S.size(), Dims, &F64))
    {
      fprintf(stderr, "not a v7 stream\n");
      return 1;
    }
    std::vector<uint8_t> Out(size_t(Dims[0]) * Dims[1] * Dims[2] * (F64 ? 8 : 4));
    std::string Err;
    if (!idx2v7::Decompress(S.data(), S.size(), Out.data(), Argc > 4 ? atoi(Argv[4]) : 1, &Err))
    {
      fprintf(stderr, "%s\n", Err.c_str());
      return 1;
    }
    return WriteFile(Argv[3], Out.data(), Out.size()) ? 0 : 1;
  }
  fprintf(stderr, "usage: idx2V7Tool c <in.raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]\n"
                  "       idx2V7Tool d <in.bin> <out.raw> [threads]\n");
  return 1;
}
