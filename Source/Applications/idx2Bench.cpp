/* idx2Bench: sizes, PSNR and encode / decode times with the data in memory (no file system calls in the timed
sections). The raw input is read into memory first (and copied to the GPU for the GPU modes); the encoders write
to memory (progressive on: the v1.2 files go to an in-memory file store, see FOpen in Core/InputOutput.h) and the
decoders read from it and write the samples to memory.

  idx2Bench <raw file named <name>-<field>-[nx-ny-nz]-Float32|Float64.raw> [--modes cpu12,cpu6,gpu12,gpu6]
            [--ks 4,6,...] (tolerance = value range x 2^-k) [--threads 1,16] [--reps 3] [--tag name]

Modes (those of this build): cpu12 = CPU, progressive on (v1.2 files); cpu6 = CPU, progressive off (stream v6);
gpu12 = GPU, progressive on (v1.2 files, coded on the GPU); gpu6 = GPU, progressive off (stream v6). Timing: a warm-up run, then <reps> runs (best and median reported).
- cpu12 encode: idx2_file setup + Encode (files into the store); decode: Init (metadata from the store) + Decode
  into a host array (the significance model is read again for each decode).
- cpu6: idx2v6::Compress into a host vector; Decompress into a host array.
- cpu7: the same with stream v7 (idx2v7).
- gpu6: codec::Compress (device input, the stream stays on the device); Decompress (device stream to a device
  array). The codec is set up once (Init, not timed).
- gpu12 encode: idx2_file setup + the separable-axes trial (host, on a crop of the host copy) + EncodeV12 (device
  input; the records are written as v1.2 files into the store by the host); decode: Init + DecodeV12 (the chunks
  from the store, assembled on the host, decoded into a device array). The host parts may use 16 threads.
Sizes: the stored bytes (v1.2: every file, the metadata file without its statistics text).
Output: one line per (mode, threads, k): "@@ {json}". */

#include "../idx2.h"
#include "../Core/MemFiles.h"
#include "../Core/idx2V6Codec.h"
#include "../Core/idx2V7Codec.h"
#if IDX2_HAVE_GPU
#include "../Cuda/idx2Gpu.h"
#include "../Cuda/idx2GpuV12.h"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

using namespace idx2;

static double
NowMs()
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<int>
ParseList(const char* S)
{
  std::vector<int> V;
  for (const char* C = S; *C;)
  {
    V.push_back(atoi(C));
    while (*C && *C != ',')
      ++C;
    if (*C == ',')
      ++C;
  }
  return V;
}

/* the input */
struct field
{
  metadata Meta;
  std::vector<uint8_t> Host;
  size_t N = 0;
  bool F64 = false;
  double Lo = 0, Hi = 0;
  int Dims[3] = {};
};

static double
Psnr(const field& F, const void* Out)
{
  double Se = 0;
  for (size_t I = 0; I < F.N; ++I)
  {
    const double A = F.F64 ? ((const double*)F.Host.data())[I] : ((const float*)F.Host.data())[I];
    const double B = F.F64 ? ((const double*)Out)[I] : ((const float*)Out)[I];
    Se += (A - B) * (A - B);
  }
  const double Mse = Se / double(F.N);
  return Mse > 0 ? 20 * log10(F.Hi - F.Lo) - 10 * log10(Mse) : 999;
}

/* the size of the store (the metadata file without its statistics text) */
static size_t
StoreBytes(mem_files* M)
{
  std::lock_guard<std::mutex> Lock(M->Mutex);
  size_t N = 0;
  for (const auto& Fl : M->Files)
  {
    size_t B = Fl.second.size();
    if (Fl.first.size() > 5 && Fl.first.compare(Fl.first.size() - 5, 5, ".idx2") == 0)
    {
      static const char Mark[] = "---------------- Statistics";
      const std::string S(Fl.second.begin(), Fl.second.end());
      const size_t P = S.find(Mark);
      if (P != std::string::npos)
      {
        size_t E = P;
        while (E > 0 && (S[E - 1] == '\n' || S[E - 1] == '\r'))
          --E;
        B = E + 1; // (up to and with the last newline of the metadata)
      }
    }
    N += B;
  }
  return N;
}

/* the progressive-on file set (as idx2App's SetParams) */
static error<idx2_err_code>
SetParams(idx2_file* Idx2, params* P)
{
  SetName(Idx2, P->Meta.Name);
  SetField(Idx2, P->Meta.Field);
  SetDimensions(Idx2, P->Meta.Dims3);
  SetDataType(Idx2, P->Meta.DType);
  SetBrickSize(Idx2, P->BrickDims3);
  SetBricksPerChunk(Idx2, P->BricksPerChunk);
  SetChunksPerFile(Idx2, P->ChunksPerFile);
  SetBitPlanesPerChunk(Idx2, P->BitPlanesPerChunk);
  SetNumLevels(Idx2, (i8)P->NLevels);
  SetTolerance(Idx2, P->Tolerance);
  SetFilesPerDirectory(Idx2, P->FilesPerDir);
  SetDir(Idx2, P->OutDir);
  return Finalize(Idx2, P);
}

static const char* const StoreDir = "mem";

static params
EncodeParams(const field& F, double Tol, int Threads)
{
  params P;
  P.Action = action::Encode;
  P.Meta = F.Meta;
  P.Tolerance = Tol;
  P.OutDir = StoreDir;
  P.NThreads = Threads;
  return P;
}

static params
DecodeParams(const field& F, int Threads, std::string* MetaFile)
{
  params P;
  P.Action = action::Decode;
  *MetaFile = std::string(StoreDir) + "/" + F.Meta.Name + "/" + F.Meta.Field + ".idx2";
  P.InputFile = MetaFile->c_str();
  P.InDir = StoreDir;
  P.OutMode = params::out_mode::RegularGridMem;
  P.NThreads = Threads;
  return P;
}

/* the timings of one (mode, threads, k) */
struct result
{
  std::vector<double> Enc, Dec; // (ms; [0] = the warm-up)
  size_t Bytes = 0;
  double Psnr = 0;
  std::string Err;
};

static void
Print(const char* Tag, const char* Mode, const field& F, int Threads, int K, double Tol, const result& R)
{
  auto Stats = [](const std::vector<double>& V, double* Best, double* Med) {
    std::vector<double> T(V.begin() + (V.size() > 1 ? 1 : 0), V.end());
    std::sort(T.begin(), T.end());
    *Best = T.empty() ? 0 : T[0];
    *Med = T.empty() ? 0 : (T.size() % 2 ? T[T.size() / 2] : 0.5 * (T[T.size() / 2 - 1] + T[T.size() / 2]));
  };
  auto List = [](const std::vector<double>& V) {
    std::string S = "[";
    for (size_t I = 0; I < V.size(); ++I)
    {
      char B[32];
      snprintf(B, sizeof(B), "%s%.3f", I ? "," : "", V[I]);
      S += B;
    }
    return S + "]";
  };
  double Eb = 0, Em = 0, Db = 0, Dm = 0;
  Stats(R.Enc, &Eb, &Em);
  Stats(R.Dec, &Db, &Dm);
  printf("@@ {\"tag\":\"%s\",\"mode\":\"%s\",\"field\":\"%s-%s\",\"dims\":[%d,%d,%d],\"f64\":%d,\"threads\":%d,\"k\":%d,"
         "\"tol\":%.9g,\"range\":%.9g,\"raw_bytes\":%zu,\"bytes\":%zu,\"psnr\":%.4f,\"enc_ms\":%.3f,\"enc_med_ms\":%.3f,"
         "\"dec_ms\":%.3f,\"dec_med_ms\":%.3f,\"enc_all\":%s,\"dec_all\":%s,\"error\":\"%s\"}\n",
         Tag, Mode, F.Meta.Name, F.Meta.Field, F.Dims[0], F.Dims[1], F.Dims[2], F.F64 ? 1 : 0, Threads, K, Tol,
         F.Hi - F.Lo, F.Host.size(), R.Bytes, R.Psnr, Eb, Em, Db, Dm, List(R.Enc).c_str(), List(R.Dec).c_str(),
         R.Err.c_str());
  fflush(stdout);
}

/* ---------------- CPU, progressive on (v1.2 files) ---------------- */

static result
RunCpu12(const field& F, double Tol, int Threads, int Reps, mem_files* Store)
{
  result R;
  volume Vol(buffer((const byte*)F.Host.data(), i64(F.Host.size())), F.Meta.Dims3, F.Meta.DType);
  for (int I = 0; I <= Reps; ++I)
  {
    Store->Clear();
    params P = EncodeParams(F, Tol, Threads);
    idx2_file Idx2;
    brick_copier Copier(&Vol);
    const double T0 = NowMs();
    bool Ok = !ErrorExists(SetParams(&Idx2, &P)) && !ErrorExists(Encode(&Idx2, P, Copier));
    const double T1 = NowMs();
    Dealloc(&Idx2);
    if (!Ok)
    {
      R.Err = "encode failed";
      return R;
    }
    R.Enc.push_back(T1 - T0);
  }
  R.Bytes = StoreBytes(Store);
  std::vector<uint8_t> Out(F.Host.size(), 0);
  for (int I = 0; I <= Reps; ++I)
  {
    ClearSigModels();
    std::string MetaFile;
    params P = DecodeParams(F, Threads, &MetaFile);
    idx2_file Idx2;
    buffer OutBuf((const byte*)Out.data(), i64(Out.size()));
    const double T0 = NowMs();
    bool Ok = !ErrorExists(Init(&Idx2, P)) && !ErrorExists(Decode(Idx2, P, &OutBuf));
    const double T1 = NowMs();
    Dealloc(&Idx2);
    if (!Ok)
    {
      R.Err = "decode failed";
      return R;
    }
    R.Dec.push_back(T1 - T0);
  }
  R.Psnr = Psnr(F, Out.data());
  return R;
}

/* ---------------- CPU, progressive off (stream v6) ---------------- */

static result
RunCpu6(const field& F, double Tol, int Threads, int Reps)
{
  result R;
  idx2v6::cpu_options O;
  O.NThreads = Threads;
  std::vector<uint8_t> S;
  for (int I = 0; I <= Reps; ++I)
  {
    std::string Err;
    const double T0 = NowMs();
    const bool Ok = idx2v6::Compress(F.Host.data(), F.Dims, F.F64, Tol, O, &S, &Err);
    const double T1 = NowMs();
    if (!Ok)
    {
      R.Err = "compress: " + Err;
      return R;
    }
    R.Enc.push_back(T1 - T0);
  }
  R.Bytes = S.size();
  std::vector<uint8_t> Out(F.Host.size(), 0);
  for (int I = 0; I <= Reps; ++I)
  {
    std::string Err;
    const double T0 = NowMs();
    const bool Ok = idx2v6::Decompress(S.data(), S.size(), Out.data(), Threads, &Err);
    const double T1 = NowMs();
    if (!Ok)
    {
      R.Err = "decompress: " + Err;
      return R;
    }
    R.Dec.push_back(T1 - T0);
  }
  R.Psnr = Psnr(F, Out.data());
  return R;
}

/* ---------------- CPU, progressive off (stream v7) ---------------- */

static result
RunCpu7(const field& F, double Tol, int Threads, int Reps)
{
  result R;
  idx2v7::cpu_options O;
  O.NThreads = Threads;
  std::vector<uint8_t> S;
  for (int I = 0; I <= Reps; ++I)
  {
    std::string Err;
    const double T0 = NowMs();
    const bool Ok = idx2v7::Compress(F.Host.data(), F.Dims, F.F64, Tol, O, &S, &Err);
    const double T1 = NowMs();
    if (!Ok)
    {
      R.Err = "compress: " + Err;
      return R;
    }
    R.Enc.push_back(T1 - T0);
  }
  R.Bytes = S.size();
  std::vector<uint8_t> Out(F.Host.size(), 0);
  for (int I = 0; I <= Reps; ++I)
  {
    std::string Err;
    const double T0 = NowMs();
    const bool Ok = idx2v7::Decompress(S.data(), S.size(), Out.data(), Threads, &Err);
    const double T1 = NowMs();
    if (!Ok)
    {
      R.Err = "decompress: " + Err;
      return R;
    }
    R.Dec.push_back(T1 - T0);
  }
  R.Psnr = Psnr(F, Out.data());
  return R;
}

#if IDX2_HAVE_GPU
/* ---------------- GPU, progressive off (the GPU codec's stream) ---------------- */

static result
RunGpu6(const field& F, double Tol, int Reps, const void* DIn, void* DOut, idx2gpu::codec& C, cudaStream_t S)
{
  result R;
  const uint8_t* DComp = nullptr;
  size_t Bytes = 0;
  for (int I = 0; I <= Reps; ++I)
  {
    cudaDeviceSynchronize();
    const double T0 = NowMs();
    Bytes = C.Compress(DIn, Tol, S, &DComp);
    cudaStreamSynchronize(S);
    const double T1 = NowMs();
    if (!Bytes)
    {
      R.Err = "compress: " + C.Error();
      return R;
    }
    R.Enc.push_back(T1 - T0);
  }
  R.Bytes = Bytes;
  uint8_t* DArch = nullptr;
  cudaMalloc(&DArch, Bytes);
  cudaMemcpy(DArch, DComp, Bytes, cudaMemcpyDeviceToDevice);
  for (int I = 0; I <= Reps; ++I)
  {
    cudaMemset(DOut, 0, F.Host.size());
    cudaDeviceSynchronize();
    const double T0 = NowMs();
    const bool Ok = C.Decompress(DArch, Bytes, DOut, S);
    cudaStreamSynchronize(S);
    const double T1 = NowMs();
    if (!Ok || cudaGetLastError() != cudaSuccess)
    {
      R.Err = "decompress: " + C.Error();
      cudaFree(DArch);
      return R;
    }
    R.Dec.push_back(T1 - T0);
  }
  cudaFree(DArch);
  std::vector<uint8_t> Out(F.Host.size());
  cudaMemcpy(Out.data(), DOut, Out.size(), cudaMemcpyDeviceToHost);
  R.Psnr = Psnr(F, Out.data());
  return R;
}

/* ---------------- GPU, progressive on (v1.2 files) ---------------- */

static const int GpuHostThreads = 16;

/* idx2App's EncodeGpuV12: the separable axes by the CPU's trial, bricks of 16 along them, EncodeV12 */
static bool
EncodeGpu12(const field& F, double Tol, const void* DIn, idx2gpu::codec& C, cudaStream_t S, std::string* Err)
{
  params P = EncodeParams(F, Tol, GpuHostThreads);
  idx2_file Idx2;
  if (ErrorExists(SetParams(&Idx2, &P)))
  {
    *Err = "setup";
    return false;
  }
  {
    volume Vol(buffer((const byte*)F.Host.data(), i64(F.Host.size())), F.Meta.Dims3, F.Meta.DType);
    brick_copier Copier(&Vol);
    SetLiftThreads(P.NThreads);
    if (ErrorExists(ChooseSeparableAxes(&Idx2, P, Copier)))
    {
      Dealloc(&Idx2);
      *Err = "separable axes";
      return false;
    }
  }
  if (Idx2.SeparableAxes)
  {
    bool Change = false;
    for (int A = 0; A < 3; ++A)
      if ((Idx2.SeparableAxes & (1 << A)) && Idx2.BrickDims3[A] > 16)
      {
        P.BrickDims3[A] = 16;
        Change = true;
      }
    if (Change)
    {
      P.SeparableAxes = Idx2.SeparableAxes;
      Dealloc(&Idx2);
      Idx2 = idx2_file();
      if (ErrorExists(SetParams(&Idx2, &P)))
      {
        *Err = "setup";
        return false;
      }
    }
  }
  const bool Ok = idx2gpu::EncodeV12(C, DIn, &Idx2, P, S, Err);
  Dealloc(&Idx2);
  return Ok;
}

static result
RunGpu12(const field& F, double Tol, int Reps, const void* DIn, void* DOut, idx2gpu::codec& C, cudaStream_t S,
         mem_files* Store)
{
  result R;
  for (int I = 0; I <= Reps; ++I)
  {
    Store->Clear();
    std::string Err;
    cudaDeviceSynchronize();
    const double T0 = NowMs();
    const bool Ok = EncodeGpu12(F, Tol, DIn, C, S, &Err);
    cudaStreamSynchronize(S);
    const double T1 = NowMs();
    if (!Ok)
    {
      R.Err = "encode: " + Err;
      return R;
    }
    R.Enc.push_back(T1 - T0);
  }
  R.Bytes = StoreBytes(Store);
  for (int I = 0; I <= Reps; ++I)
  {
    ClearSigModels();
    cudaMemset(DOut, 0, F.Host.size());
    cudaDeviceSynchronize();
    std::string MetaFile, Err;
    params P = DecodeParams(F, GpuHostThreads, &MetaFile);
    idx2_file Idx2;
    const double T0 = NowMs();
    bool Ok = !ErrorExists(Init(&Idx2, P)) && idx2gpu::DecodeV12(C, Idx2, P, DOut, S, &Err, nullptr, nullptr);
    cudaStreamSynchronize(S);
    const double T1 = NowMs();
    Dealloc(&Idx2);
    if (!Ok)
    {
      R.Err = "decode: " + Err;
      return R;
    }
    R.Dec.push_back(T1 - T0);
  }
  std::vector<uint8_t> Out(F.Host.size());
  cudaMemcpy(Out.data(), DOut, Out.size(), cudaMemcpyDeviceToHost);
  R.Psnr = Psnr(F, Out.data());
  return R;
}

#endif

int
main(int Argc, const char* Argv[])
{
  if (Argc < 2)
  {
    fprintf(stderr, "usage: idx2Bench <raw file> [--modes cpu12,cpu6,gpu12,gpu6] [--ks 4,6,...] [--threads 1,16] "
                    "[--reps 3] [--tag name]\n");
    return 1;
  }
  std::string Modes = "cpu12,cpu6,gpu12,gpu6", Tag = "idx2";
  std::vector<int> Ks = { 4, 6, 8, 10, 12, 14, 16, 18, 20 }, Threads = { 1, 16 };
  int Reps = 3;
  for (int I = 2; I + 1 < Argc; I += 2)
  {
    if (!strcmp(Argv[I], "--modes"))
      Modes = Argv[I + 1];
    else if (!strcmp(Argv[I], "--ks"))
      Ks = ParseList(Argv[I + 1]);
    else if (!strcmp(Argv[I], "--threads"))
      Threads = ParseList(Argv[I + 1]);
    else if (!strcmp(Argv[I], "--reps"))
      Reps = atoi(Argv[I + 1]);
    else if (!strcmp(Argv[I], "--tag"))
      Tag = Argv[I + 1];
  }
  auto Has = [&](const char* M) { return ("," + Modes + ",").find(std::string(",") + M + ",") != std::string::npos; };

  field F;
  if (ErrorExists(StrToMetaData(Argv[1], &F.Meta)))
  {
    fprintf(stderr, "cannot parse the name, field, dims and type from %s\n", Argv[1]);
    return 1;
  }
  F.F64 = F.Meta.DType == dtype::float64;
  F.Dims[0] = F.Meta.Dims3.X;
  F.Dims[1] = F.Meta.Dims3.Y;
  F.Dims[2] = F.Meta.Dims3.Z;
  F.N = size_t(F.Dims[0]) * F.Dims[1] * F.Dims[2];
  F.Host.resize(F.N * (F.F64 ? 8 : 4));
  {
    FILE* Fp = fopen(Argv[1], "rb");
    const bool Ok = Fp && fread(F.Host.data(), 1, F.Host.size(), Fp) == F.Host.size();
    if (Fp)
      fclose(Fp);
    if (!Ok)
    {
      fprintf(stderr, "cannot read %s\n", Argv[1]);
      return 1;
    }
  }
  F.Lo = 1e300;
  F.Hi = -1e300;
  for (size_t I = 0; I < F.N; ++I)
  {
    const double V = F.F64 ? ((const double*)F.Host.data())[I] : ((const float*)F.Host.data())[I];
    F.Lo = std::min(F.Lo, V);
    F.Hi = std::max(F.Hi, V);
  }

  mem_files Store;
  if (!SetMemFiles(&Store))
  {
    fprintf(stderr, "in-memory files are not supported on this platform\n");
    return 1;
  }

#if IDX2_HAVE_GPU
  const bool Gpu = Has("gpu6") || Has("gpu12");
  void* DIn = nullptr;
  void* DOut = nullptr;
  cudaStream_t S = nullptr;
  if (Gpu)
  {
    cudaDeviceProp Prop;
    cudaGetDeviceProperties(&Prop, 0);
    fprintf(stderr, "GPU: %s\n", Prop.name);
    if (cudaMalloc(&DIn, F.Host.size()) != cudaSuccess || cudaMalloc(&DOut, F.Host.size()) != cudaSuccess)
    {
      fprintf(stderr, "cudaMalloc failed\n");
      return 1;
    }
    cudaMemcpy(DIn, F.Host.data(), F.Host.size(), cudaMemcpyHostToDevice);
    cudaStreamCreate(&S);
  }
  {
  idx2gpu::codec C6; // (set up once: the plan is reused)
  bool C6Init = false;
  idx2gpu::codec C12;
#endif

  for (int K : Ks)
  {
    const double Tol = ldexp(F.Hi - F.Lo, -K);
    for (int T : Threads)
    {
      if (Has("cpu12"))
        Print(Tag.c_str(), "cpu12", F, T, K, Tol, RunCpu12(F, Tol, T, Reps, &Store));
      if (Has("cpu6"))
        Print(Tag.c_str(), "cpu6", F, T, K, Tol, RunCpu6(F, Tol, T, Reps));
      if (Has("cpu7"))
        Print(Tag.c_str(), "cpu7", F, T, K, Tol, RunCpu7(F, Tol, T, Reps));
    }
    Store.Clear();
#if IDX2_HAVE_GPU
    if (Has("gpu6"))
    {
      result R;
      if (!C6Init && !(C6Init = C6.Init(F.Dims, F.F64, -1, 0)))
        R.Err = "init: " + C6.Error();
      else
        R = RunGpu6(F, Tol, Reps, DIn, DOut, C6, S);
      Print(Tag.c_str(), "gpu6", F, 0, K, Tol, R);
    }
    if (Has("gpu12"))
    {
      Print(Tag.c_str(), "gpu12", F, 0, K, Tol, RunGpu12(F, Tol, Reps, DIn, DOut, C12, S, &Store));
      Store.Clear();
    }
#endif
  }
#if IDX2_HAVE_GPU
  } // (the codecs are released before the device buffers)
#endif
  SetMemFiles(nullptr);
#if IDX2_HAVE_GPU
  if (DIn)
  {
    cudaFree(DIn);
    cudaFree(DOut);
    cudaStreamDestroy(S);
  }
#endif
  return 0;
}
