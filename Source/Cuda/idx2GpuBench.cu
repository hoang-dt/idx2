// Rate-distortion and timing harness for the idx2 GPU codec, with the same rules as bench/gpu/cusz_bench.cu:
// data resident on the GPU, compress = Compress() (includes the value-range reduction and the size
// read-backs), decompress = Decompress() with the header on the host; best of <reps> after a warm-up.
// Usage: idx2GpuBench <file> <nx> <ny> <nz> <f32|f64> <reps> <sep: -1|mask> <rel tol> [<rel tol> ...]
//        env IDX2GPU_DUMP=<prefix>: write the decoded array of each tolerance to <prefix>.<k>.raw
//        env IDX2GPU_DUMP_STREAM=<prefix>: write each stream to <prefix>.<k>.bin
//        idx2GpuBench d <stream.bin> <out.raw> [reps]: decode a stream file (from the CPU or the GPU codec)
#include "idx2Gpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double
Now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> static int
Run(const char* File, int Nx, int Ny, int Nz, int Reps, int Sep, const std::vector<double>& Rels)
{
  const size_t N = size_t(Nx) * Ny * Nz;
  std::vector<T> H(N), Hd(N);
  FILE* F = fopen(File, "rb");
  if (!F || fread(H.data(), sizeof(T), N, F) != N)
  {
    fprintf(stderr, "cannot read %s\n", File);
    return 1;
  }
  fclose(F);
  double Lo = H[0], Hi = H[0];
  for (size_t I = 0; I < N; ++I)
  {
    Lo = std::min(Lo, double(H[I]));
    Hi = std::max(Hi, double(H[I]));
  }
  const double Range = Hi - Lo;
  T *DIn, *DOut;
  cudaMalloc(&DIn, N * sizeof(T));
  cudaMalloc(&DOut, N * sizeof(T));
  cudaMemcpy(DIn, H.data(), N * sizeof(T), cudaMemcpyHostToDevice);
  cudaStream_t S;
  cudaStreamCreate(&S);
  idx2gpu::codec C;
  int Dims[3] = { Nx, Ny, Nz };
  if (!C.Init(Dims, sizeof(T) == 8, Sep))
  {
    fprintf(stderr, "init failed: %s\n", C.Error().c_str());
    return 1;
  }
  const char* Dump = getenv("IDX2GPU_DUMP");
  int Idx = 0;
  for (double Rel : Rels)
  {
    const double Tol = Rel * Range;
    const uint8_t* DComp = nullptr;
    size_t Bytes = 0;
    std::vector<double> Tc, Td;
    for (int R = 0; R < Reps + 1; ++R)
    {
      cudaDeviceSynchronize();
      double T0 = Now();
      Bytes = C.Compress(DIn, Tol, S, &DComp);
      cudaStreamSynchronize(S);
      double T1 = Now();
      if (!Bytes)
        break;
      if (R > 0)
        Tc.push_back(T1 - T0);
    }
    if (!Bytes)
    {
      printf("{\"codec\":\"idx2-gpu\",\"rel_eb\":%g,\"error\":\"%s\"}\n", Rel, C.Error().c_str());
      fflush(stdout);
      continue;
    }
    idx2gpu::stream_header Hdr = C.Header();
    std::string Stats = C.Stats();
    uint8_t* DArch;
    cudaMalloc(&DArch, Bytes);
    cudaMemcpy(DArch, DComp, Bytes, cudaMemcpyDeviceToDevice);
    if (const char* Ds = getenv("IDX2GPU_DUMP_STREAM"))
    { // debug: the compressed stream
      std::vector<uint8_t> Hs(Bytes);
      cudaMemcpy(Hs.data(), DComp, Bytes, cudaMemcpyDeviceToHost);
      std::string Fn = std::string(Ds) + "." + std::to_string(Idx) + ".bin";
      if (FILE* Fo = fopen(Fn.c_str(), "wb"))
      {
        fwrite(Hs.data(), 1, Bytes, Fo);
        fclose(Fo);
      }
    }
    bool Ok = true;
    for (int R = 0; R < Reps + 1 && Ok; ++R)
    {
      cudaMemset(DOut, 0, N * sizeof(T));
      cudaDeviceSynchronize();
      double T0 = Now();
      Ok = C.Decompress(DArch, Bytes, DOut, S, &Hdr);
      cudaStreamSynchronize(S);
      double T1 = Now();
      if (R > 0)
        Td.push_back(T1 - T0);
    }
    cudaError_t E = cudaGetLastError();
    if (!Ok || E != cudaSuccess)
    {
      printf("{\"codec\":\"idx2-gpu\",\"rel_eb\":%g,\"error\":\"decompress %s %s\"}\n", Rel, C.Error().c_str(),
             cudaGetErrorString(E));
      fflush(stdout);
      cudaFree(DArch);
      continue;
    }
    cudaMemcpy(Hd.data(), DOut, N * sizeof(T), cudaMemcpyDeviceToHost);
    cudaFree(DArch);
    if (Dump)
    {
      std::string Fn = std::string(Dump) + "." + std::to_string(Idx) + ".raw";
      FILE* Fo = fopen(Fn.c_str(), "wb");
      if (Fo)
      {
        fwrite(Hd.data(), sizeof(T), N, Fo);
        fclose(Fo);
      }
    }
    double Se = 0, Me = 0;
    for (size_t I = 0; I < N; ++I)
    {
      double Er = double(Hd[I]) - double(H[I]);
      Se += Er * Er;
      Me = std::max(Me, std::fabs(Er));
    }
    double Rmse = std::sqrt(Se / N), Psnr = 20 * std::log10(Range / Rmse);
    std::sort(Tc.begin(), Tc.end());
    std::sort(Td.begin(), Td.end());
    double Mb = N * sizeof(T) / 1e6;
    printf("{\"codec\":\"idx2-gpu\",\"rel_eb\":%g,\"tol\":%.9g,\"bytes\":%zu,\"bpv\":%.6f,\"psnr\":%.4f,\"maxerr\":%.6g,"
           "\"range\":%.9g,\"enc_s\":%.6f,\"dec_s\":%.6f,\"enc_gbs\":%.3f,\"dec_gbs\":%.3f,\"stats\":\"%s\"}\n",
           Rel, Tol, Bytes, 8.0 * Bytes / N, Psnr, Me, Range, Tc[0], Td[0], Mb / Tc[0] / 1e3, Mb / Td[0] / 1e3,
           Stats.c_str());
    fflush(stdout);
    ++Idx;
  }
  return 0;
}

/* idx2GpuBench d <stream.bin> <out.raw> [reps]: decode a stream file (e.g. written by the CPU codec) on the GPU */
static int
DecodeFile(const char* In, const char* Out, int Reps)
{
  FILE* F = fopen(In, "rb");
  if (!F)
    return 1;
  fseek(F, 0, SEEK_END);
  const size_t Bytes = size_t(ftell(F));
  fseek(F, 0, SEEK_SET);
  std::vector<uint8_t> Hs(Bytes);
  const bool Rd = fread(Hs.data(), 1, Bytes, F) == Bytes;
  fclose(F);
  idx2gpu::stream_header Hdr;
  if (!Rd || Bytes < sizeof(Hdr))
    return 1;
  memcpy(&Hdr, Hs.data(), sizeof(Hdr));
  const size_t N = size_t(Hdr.Dims[0]) * Hdr.Dims[1] * Hdr.Dims[2], Es = Hdr.F64Input ? 8 : 4;
  uint8_t *DArch, *DOut;
  cudaMalloc(&DArch, Bytes);
  cudaMalloc(&DOut, N * Es);
  cudaMemcpy(DArch, Hs.data(), Bytes, cudaMemcpyHostToDevice);
  cudaStream_t S;
  cudaStreamCreate(&S);
  idx2gpu::codec C;
  std::vector<double> Td;
  bool Ok = true;
  for (int R = 0; R < Reps + 1 && Ok; ++R)
  {
    cudaDeviceSynchronize();
    const double T0 = Now();
    Ok = C.Decompress(DArch, Bytes, DOut, S, &Hdr);
    cudaStreamSynchronize(S);
    if (R > 0 || Reps == 0)
      Td.push_back(Now() - T0);
  }
  const cudaError_t E = cudaGetLastError();
  if (!Ok || E != cudaSuccess)
  {
    fprintf(stderr, "decompress failed: %s %s\n", C.Error().c_str(), cudaGetErrorString(E));
    return 1;
  }
  std::vector<uint8_t> Hd(N * Es);
  cudaMemcpy(Hd.data(), DOut, N * Es, cudaMemcpyDeviceToHost);
  FILE* Fo = fopen(Out, "wb");
  if (!Fo || fwrite(Hd.data(), 1, Hd.size(), Fo) != Hd.size())
    return 1;
  fclose(Fo);
  std::sort(Td.begin(), Td.end());
  printf("{\"codec\":\"idx2-gpu\",\"decode\":\"%s\",\"version\":%d,\"bytes\":%zu,\"dec_s\":%.6f,\"dec_gbs\":%.3f}\n", In,
         int(Hdr.Version), Bytes, Td[0], N * Es / 1e9 / Td[0]);
  cudaFree(DArch);
  cudaFree(DOut);
  return 0;
}

int
main(int Argc, char** Argv)
{
  if (Argc >= 4 && std::string(Argv[1]) == "d")
    return DecodeFile(Argv[2], Argv[3], Argc > 4 ? atoi(Argv[4]) : 0);
  if (Argc < 9)
  {
    fprintf(stderr, "usage: idx2GpuBench file nx ny nz f32|f64 reps sep reltol [reltol...]\n");
    return 1;
  }
  int Nx = atoi(Argv[2]), Ny = atoi(Argv[3]), Nz = atoi(Argv[4]);
  int Reps = atoi(Argv[6]), Sep = atoi(Argv[7]);
  std::vector<double> Rels;
  for (int I = 8; I < Argc; ++I)
    Rels.push_back(atof(Argv[I]));
  if (std::string(Argv[5]) == "f64")
    return Run<double>(Argv[1], Nx, Ny, Nz, Reps, Sep, Rels);
  return Run<float>(Argv[1], Nx, Ny, Nz, Reps, Sep, Rels);
}
