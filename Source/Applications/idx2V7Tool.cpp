/* Stream v7 (progressive off, CPU): compress, decompress, check.
  idx2V7Tool c <in.raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]
      compress (tolerance = rel tol x value range), decompress, print size, PSNR, times (best of reps) as JSON
  idx2V7Tool d <in.bin> <out.raw> [threads]   decompress a stream to a raw file
  idx2V7Tool dr <in.bin> [threads] [reps]   decompress repeatedly (best time)
  idx2V7Tool p <in.bin> <out.raw|-> fx fy fz lx ly lz dx dy dz [threads] [reps]   decompress a part (the box
      [f, l], inclusive, sampled every 2^d along each axis; idx2App's --first / --last / --downsampling) repeatedly:
      its grid and the best time as JSON, the samples to out.raw unless "-"
  idx2V7Tool ps <in.bin> fx fy fz lx ly lz dx dy dz n sx sy sz [threads]   a sequence of n parts in one process, part k
      the box shifted by k (sx, sy, sz) (a viewer's moves): the first part's time, the others' mean and the last's
  idx2V7Tool lift nx ny nz f32|f64 [reps] [threads] [phase mask]   time the v7 lifting kernels (XY planes, Z) on random data */

#include "../Core/idx2V7Codec.h"
#include "../Core/idx2V7Lift.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
LiftBench(int NX, int NY, int NZ, int Reps, int NT, int Ph = 15)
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
  const int64_t Ch = 4096; // (lanes per Z task, as the codec)
  const int64_t NCh = (PS + Ch - 1) / Ch;
  double Best[4] = { 1e30, 1e30, 1e30, 1e30 };
  for (int Rp = 0; Rp < Reps; ++Rp)
  {
    double T[5];
    T[0] = NowS();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1 && (Ph & 1))
    for (int Z = 0; Z < ((Ph & 1) ? NZ : 0); ++Z)
      idx2v7::Lift97XY<Real>(true, A.data(), NX, NY, NX, PS, Z, Z + 1, Src.data(), sizeof(Real) == 8, 1000.0, 0);
    T[1] = NowS();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1 && (Ph & 2))
    for (int64_t C = 0; C < ((Ph & 2) ? NCh : 0); ++C)
      idx2v7::Lift97Z<Real>(true, A.data(), NZ, PS, C * Ch, std::min(PS, (C + 1) * Ch), 0);
    T[2] = NowS();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1 && (Ph & 4))
    for (int Z = 0; Z < ((Ph & 4) ? NZ : 0); ++Z)
      idx2v7::Lift97XY<Real>(false, A.data(), NX, NY, NX, PS, Z, Z + 1, nullptr, false, 0, 0);
    T[3] = NowS();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1 && (Ph & 8))
    for (int64_t C = 0; C < ((Ph & 8) ? NCh : 0); ++C)
      idx2v7::Lift97Z<Real>(false, A.data(), NZ, PS, C * Ch, std::min(PS, (C + 1) * Ch), 1000.0);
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

/* the inverse separable Z sweep (Lift97ZSep, as the decoder's final sweep: chunks of lanes, NPasses passes) alone, best
of Reps, per chunk size (0 = the codec's SepChunk); then an in-place read-modify-write pass over the same array (the
memory ceiling of one pass) */
static int
ZSepBench(int NX, int NY, int NZ, int NPasses, int Reps, int NT, const std::vector<int>& Chunks)
{
  const int64_t PS = int64_t(NX) * NY, NV = PS * NZ;
  std::vector<float> A(static_cast<size_t>(NV));
  uint32_t R = 12345;
  for (int64_t I = 0; I < NV; ++I)
  {
    R = R * 1664525u + 1013904223u;
    A[size_t(I)] = float(double(R >> 8) / 16777216.0 * 100.0 - 50.0);
  }
  const double Mb = double(NV) * 4 / 1e6;
  for (int Ck : Chunks)
  {
    const int64_t Ch = Ck > 0 ? Ck : idx2v7::SepChunk(NZ, 4);
    const int64_t Task = NT > 1 ? std::max<int64_t>(Ch, 4096 / Ch * Ch) : PS;
    const int64_t NTk = (PS + Task - 1) / Task;
    double Best = 1e30;
    for (int Rp = 0; Rp < Reps; ++Rp)
    {
      const double T0 = NowS();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int64_t C = 0; C < NTk; ++C)
        idx2v7::Lift97ZSep<float>(false, A.data(), NZ, PS, NPasses, C * Task, std::min(PS, (C + 1) * Task), nullptr, false,
                                  0, 0, int(Ch));
      Best = std::min(Best, NowS() - T0);
    }
    printf("{\"zsep\":\"%dx%dx%d\",\"passes\":%d,\"threads\":%d,\"chunk\":%d,\"ms\":%.2f,\"mbs\":%.0f}\n", NX, NY, NZ, NPasses,
           NT, int(Ch), Best * 1e3, Mb / Best);
  }
  double Best = 1e30;
  for (int Rp = 0; Rp < Reps; ++Rp)
  {
    const double T0 = NowS();
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
    for (int64_t I = 0; I < NV; ++I)
      A[size_t(I)] = A[size_t(I)] * 0.999f;
    Best = std::min(Best, NowS() - T0);
  }
  printf("{\"rmw\":\"%dx%dx%d\",\"threads\":%d,\"ms\":%.2f,\"mbs\":%.0f}\n", NX, NY, NZ, NT, Best * 1e3, Mb / Best);
  return 0;
}

int
main(int Argc, char** Argv)
{
  if (Argc >= 6 && !strcmp(Argv[1], "zsep"))
  { // zsep nx ny nz passes [reps] [threads] [chunk,chunk,...]
    const int NX = atoi(Argv[2]), NY = atoi(Argv[3]), NZ = atoi(Argv[4]), NP = atoi(Argv[5]);
    const int Reps = Argc > 6 ? std::max(1, atoi(Argv[6])) : 3, NT = Argc > 7 ? std::max(1, atoi(Argv[7])) : 1;
    std::vector<int> Ch;
    for (const char* P = Argc > 8 ? Argv[8] : "0"; *P;)
    {
      Ch.push_back(atoi(P));
      while (*P && *P != ',')
        ++P;
      if (*P == ',')
        ++P;
    }
    return ZSepBench(NX, NY, NZ, NP, Reps, NT, Ch);
  }
  if (Argc >= 6 && !strcmp(Argv[1], "lift"))
  {
    const int NX = atoi(Argv[2]), NY = atoi(Argv[3]), NZ = atoi(Argv[4]);
    const int Reps = Argc > 6 ? std::max(1, atoi(Argv[6])) : 3, NT = Argc > 7 ? std::max(1, atoi(Argv[7])) : 1;
    const int Ph = Argc > 8 ? atoi(Argv[8]) : 15; // (phases: 1 forward XY, 2 forward Z, 4 inverse XY, 8 inverse Z)
    return !strcmp(Argv[5], "f64") ? LiftBench<double>(NX, NY, NZ, Reps, NT, Ph) : LiftBench<float>(NX, NY, NZ, Reps, NT, Ph);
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
    for (int R = 0; R < Reps; ++R)
    {
      const double T0 = NowS();
      if (!idx2v7::Compress(In.data(), Dims, F64, Tol, O, &S, &Err))
      {
        printf("{\"codec\":\"idx2-v7-cpu\",\"rel_eb\":%g,\"error\":\"%s\"}\n", Rel, Err.c_str());
        return 1;
      }
      Te = std::min(Te, NowS() - T0);
    }
    if (OutF)
      WriteFile(OutF, S.data(), S.size());
    std::vector<uint8_t> Dec(In.size());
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
    {
      fprintf(stderr, "%s\n", idx2v7::StreamError(S.data(), S.size()).c_str());
      return 1;
    }
    const int NT = Argc > 3 ? atoi(Argv[3]) : 1, Reps = Argc > 4 ? std::max(1, atoi(Argv[4])) : 5;
    /* (the output: a std::vector, as idx2Bench: malloc's alignment, 16 bytes past a 64-byte line for large sizes) */
    std::vector<uint8_t> Out(size_t(Dims[0]) * Dims[1] * Dims[2] * (F64 ? 8 : 4));
    uint8_t* OutP = Out.data();
    std::string Err;
    double Td = 1e30;
    for (int R = 0; R < Reps; ++R)
    {
      const double T0 = NowS();
      if (!idx2v7::Decompress(S.data(), S.size(), OutP, NT, &Err))
      {
        fprintf(stderr, "%s\n", Err.c_str());
        return 1;
      }
      Td = std::min(Td, NowS() - T0);
    }
    printf("{\"dec_s\":%.6f,\"dec_mbs\":%.1f,\"threads\":%d,\"out_ofs\":%d}\n", Td,
           double(size_t(Dims[0]) * Dims[1] * Dims[2] * (F64 ? 8 : 4)) / 1e6 / Td, NT, int((uintptr_t)OutP & 63));
    return 0;
  }
  if (Argc >= 13 && !strcmp(Argv[1], "p"))
  {
    std::vector<uint8_t> S;
    if (!ReadFile(Argv[2], &S))
      return 1;
    int Dims[3];
    bool F64 = false;
    if (!idx2v7::Peek(S.data(), S.size(), Dims, &F64))
    {
      fprintf(stderr, "%s\n", idx2v7::StreamError(S.data(), S.size()).c_str());
      return 1;
    }
    idx2v7::part P;
    for (int A = 0; A < 3; ++A)
    {
      P.First[A] = atoi(Argv[4 + A]);
      P.Last[A] = atoi(Argv[7 + A]);
      P.Down[A] = atoi(Argv[10 + A]);
    }
    const int NT = Argc > 13 ? atoi(Argv[13]) : 1, Reps = Argc > 14 ? std::max(1, atoi(Argv[14])) : 1;
    int From[3], N[3], St[3];
    std::string Err;
    if (!idx2v7::PartGrid(S.data(), S.size(), P, From, N, St, &Err))
    {
      fprintf(stderr, "%s\n", Err.c_str());
      return 1;
    }
    std::vector<uint8_t> Out(size_t(N[0]) * N[1] * N[2] * (F64 ? 8 : 4));
    double Td = 1e30;
    for (int R = 0; R < Reps; ++R)
    {
      if (R > 0) // (NaN: a later decode, e.g. from the decoder's caches, writes every sample again; not timed)
        memset(Out.data(), 0xFF, Out.size());
      const double T0 = NowS();
      if (!idx2v7::DecompressPart(S.data(), S.size(), P, Out.data(), NT, &Err))
      {
        fprintf(stderr, "%s\n", Err.c_str());
        return 1;
      }
      Td = std::min(Td, NowS() - T0);
    }
    printf("{\"from\":[%d,%d,%d],\"dims\":[%d,%d,%d],\"strd\":[%d,%d,%d],\"dec_s\":%.6f,\"threads\":%d}\n", From[0], From[1],
           From[2], N[0], N[1], N[2], St[0], St[1], St[2], Td, NT);
    return strcmp(Argv[3], "-") ? (WriteFile(Argv[3], Out.data(), Out.size()) ? 0 : 1) : 0;
  }
  if (Argc >= 16 && !strcmp(Argv[1], "ps"))
  { // ps <in.bin> fx fy fz lx ly lz dx dy dz n sx sy sz [threads]
    std::vector<uint8_t> S;
    if (!ReadFile(Argv[2], &S))
      return 1;
    int Dims[3];
    bool F64 = false;
    if (!idx2v7::Peek(S.data(), S.size(), Dims, &F64))
    {
      fprintf(stderr, "%s\n", idx2v7::StreamError(S.data(), S.size()).c_str());
      return 1;
    }
    const int N = std::max(1, atoi(Argv[12])), NT = Argc > 16 ? atoi(Argv[16]) : 1;
    double T0s = 0, Sum = 0, Last = 0;
    int Done = 0;
    std::vector<uint8_t> Out;
    for (int K = 0; K < N; ++K)
    {
      idx2v7::part P;
      bool In = true;
      for (int A = 0; A < 3; ++A)
      {
        const int Sh = K * atoi(Argv[13 + A]);
        P.First[A] = atoi(Argv[3 + A]) + Sh;
        P.Last[A] = atoi(Argv[6 + A]) + Sh;
        P.Down[A] = atoi(Argv[9 + A]);
        In = In && P.Last[A] < Dims[A];
      }
      if (!In)
        break;
      int From[3], Nd[3], St[3];
      std::string Err;
      if (!idx2v7::PartGrid(S.data(), S.size(), P, From, Nd, St, &Err))
      {
        fprintf(stderr, "%s\n", Err.c_str());
        return 1;
      }
      Out.resize(size_t(Nd[0]) * Nd[1] * Nd[2] * (F64 ? 8 : 4));
      const double T0 = NowS();
      if (!idx2v7::DecompressPart(S.data(), S.size(), P, Out.data(), NT, &Err))
      {
        fprintf(stderr, "%s\n", Err.c_str());
        return 1;
      }
      const double T = NowS() - T0;
      if (K == 0)
        T0s = T;
      else
        Sum += T;
      Last = T;
      ++Done;
    }
    printf("{\"parts\":%d,\"first_s\":%.6f,\"mean_s\":%.6f,\"last_s\":%.6f,\"threads\":%d}\n", Done, T0s,
           Done > 1 ? Sum / (Done - 1) : 0.0, Last, NT);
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
      fprintf(stderr, "%s\n", idx2v7::StreamError(S.data(), S.size()).c_str());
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
                  "       idx2V7Tool d <in.bin> <out.raw> [threads]\n"
                  "       idx2V7Tool dr <in.bin> [threads] [reps]\n"
                  "       idx2V7Tool p <in.bin> <out.raw|-> fx fy fz lx ly lz dx dy dz [threads] [reps]\n"
                  "       idx2V7Tool ps <in.bin> fx fy fz lx ly lz dx dy dz n sx sy sz [threads]\n"
                  "       idx2V7Tool lift nx ny nz f32|f64 [reps] [threads]\n");
  return 1;
}
