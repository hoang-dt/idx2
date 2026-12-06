/* Stream v6 (progressive off) on the CPU: compress / decompress / compare.
  idx2V6Tool c <in.raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]
      compress (tolerance = rel tol x value range), decompress, print size, PSNR, times (best of reps) as JSON
  idx2V6Tool e <in.raw> nx ny nz f32|f64 <abs tol> <out.bin> [threads]   compress a file to a file
  idx2V6Tool d <in.bin> <out.raw> [threads]   decompress a stream (from the CPU or the GPU codec)
  idx2V6Tool cmp <a.raw> <b.raw> f32|f64      max |a - b| and the PSNR of b against a */

#include "../Core/idx2V6Codec.h"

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

int
main(int Argc, char** Argv)
{
  if (Argc >= 8 && !strcmp(Argv[1], "c"))
  {
    const int Dims[3] = { atoi(Argv[3]), atoi(Argv[4]), atoi(Argv[5]) };
    const bool F64 = !strcmp(Argv[6], "f64");
    const double Rel = atof(Argv[7]);
    const char* OutF = Argc > 8 && Argv[8][0] ? Argv[8] : nullptr;
    idx2v6::cpu_options O;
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
      if (!idx2v6::Compress(In.data(), Dims, F64, Tol, O, &S, &Err))
      {
        printf("{\"codec\":\"idx2-v6-cpu\",\"rel_eb\":%g,\"error\":\"%s\"}\n", Rel, Err.c_str());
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
      if (!idx2v6::Decompress(S.data(), S.size(), Dec.data(), O.NThreads, &Err))
      {
        printf("{\"codec\":\"idx2-v6-cpu\",\"rel_eb\":%g,\"error\":\"decompress %s\"}\n", Rel, Err.c_str());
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
    printf("{\"codec\":\"idx2-v6-cpu\",\"rel_eb\":%g,\"tol\":%.9g,\"bytes\":%zu,\"bpv\":%.6f,\"psnr\":%.4f,\"maxerr\":%.6g,"
           "\"threads\":%d,\"enc_s\":%.6f,\"dec_s\":%.6f,\"enc_mbs\":%.1f,\"dec_mbs\":%.1f}\n",
           Rel, Tol, S.size(), 8.0 * S.size() / N, Ps, Me, O.NThreads, Te, Td, Mb / Te, Mb / Td);
    return 0;
  }
  if (Argc >= 9 && !strcmp(Argv[1], "e"))
  { // encode a file to a file (whole-process timing, like idx2App)
    const int Dims[3] = { atoi(Argv[3]), atoi(Argv[4]), atoi(Argv[5]) };
    const bool F64 = !strcmp(Argv[6], "f64");
    idx2v6::cpu_options O;
    O.NThreads = Argc > 9 ? atoi(Argv[9]) : 1;
    std::vector<uint8_t> In, S;
    if (!ReadFile(Argv[2], &In))
      return 1;
    std::string Err;
    if (!idx2v6::Compress(In.data(), Dims, F64, atof(Argv[7]), O, &S, &Err))
    {
      fprintf(stderr, "compress: %s\n", Err.c_str());
      return 1;
    }
    return WriteFile(Argv[8], S.data(), S.size()) ? 0 : 1;
  }
  if (Argc >= 4 && !strcmp(Argv[1], "d"))
  {
    std::vector<uint8_t> S;
    if (!ReadFile(Argv[2], &S))
    {
      fprintf(stderr, "cannot read %s\n", Argv[2]);
      return 1;
    }
    int Dims[3];
    bool F64;
    if (!idx2v6::Peek(S.data(), S.size(), Dims, &F64))
    {
      fprintf(stderr, "not a v6 stream\n");
      return 1;
    }
    std::vector<uint8_t> Dec(size_t(Dims[0]) * Dims[1] * Dims[2] * (F64 ? 8 : 4));
    std::string Err;
    const double T0 = NowS();
    if (!idx2v6::Decompress(S.data(), S.size(), Dec.data(), Argc > 4 ? atoi(Argv[4]) : 1, &Err))
    {
      fprintf(stderr, "decompress: %s\n", Err.c_str());
      return 1;
    }
    printf("decoded %d x %d x %d %s in %.3f s\n", Dims[0], Dims[1], Dims[2], F64 ? "f64" : "f32", NowS() - T0);
    return WriteFile(Argv[3], Dec.data(), Dec.size()) ? 0 : 1;
  }
  if (Argc >= 5 && !strcmp(Argv[1], "cmp"))
  {
    std::vector<uint8_t> A, B;
    if (!ReadFile(Argv[2], &A) || !ReadFile(Argv[3], &B) || A.size() != B.size())
    {
      fprintf(stderr, "cannot read / sizes differ\n");
      return 1;
    }
    double Me, Ps;
    if (!strcmp(Argv[4], "f64"))
      Compare((const double*)A.data(), (const double*)B.data(), A.size() / 8, &Me, &Ps);
    else
      Compare((const float*)A.data(), (const float*)B.data(), A.size() / 4, &Me, &Ps);
    printf("max |a - b| %.6g, psnr %.4f dB\n", Me, Ps);
    return 0;
  }
  fprintf(stderr, "usage: idx2V6Tool c <in.raw> nx ny nz f32|f64 <rel tol> [out.bin] [threads] [reps]\n"
                  "       idx2V6Tool e <in.raw> nx ny nz f32|f64 <abs tol> <out.bin> [threads]\n"
                  "       idx2V6Tool d <in.bin> <out.raw> [threads]\n"
                  "       idx2V6Tool cmp <a.raw> <b.raw> f32|f64\n");
  return 1;
}
