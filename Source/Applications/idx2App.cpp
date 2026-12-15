//#define _CRTDBG_MAP_ALLOC
//#include <stdlib.h>
//#include <crtdbg.h>

#if VISUS_IDX2
#include <Visus/IdxDataset2.h>
#include <Visus/Access.h>
#include <Visus/File.h>
#endif

#include "../idx2.h"
#include "../Core/idx2V7Codec.h"
#if IDX2_HAVE_GPU
#include "../Cuda/idx2Gpu.h"
#include "../Cuda/idx2GpuV12.h"
#include <cuda_runtime.h>
#endif

#include <stdio.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

using namespace idx2;


/* ---------------- progressive off: stream v7 (Source/Core/idx2V7Codec.h, the CPU and GPU codecs' format) ---------- */

/* the whole stream in <out_dir>/<name>/<field>.idx2 */
static int
EncodeV7(const params& P)
{
  mmap_volume Vol;
  if (ErrorExists(MapVolume(P.InputFile, P.Meta.Dims3, P.Meta.DType, &Vol, map_mode::Read)))
  {
    fprintf(stderr, "cannot map %s\n", P.InputFile);
    return 1;
  }
  idx2v7::cpu_options O;
  O.NThreads = P.NThreads > 1 ? P.NThreads : 1;
  O.SepAxes = P.SeparableAxes;
  O.NLevels = P.NLevels;
  const int Dims[3] = { P.Meta.Dims3.X, P.Meta.Dims3.Y, P.Meta.Dims3.Z };
  std::vector<uint8_t> S;
  std::string Err;
  const bool Ok = idx2v7::Compress(Vol.Vol.Buffer.Data, Dims, P.Meta.DType == dtype::float64, P.Tolerance, O, &S, &Err);
  Unmap(&Vol);
  if (!Ok)
  {
    fprintf(stderr, "compress: %s\n", Err.c_str());
    return 1;
  }
  CreateFullDir(idx2_PrintScratch("%s/%s", P.OutDir, P.Meta.Name));
  cstr Fn = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
  FILE* F = fopen(Fn, "wb");
  const bool Wr = F && fwrite(S.data(), 1, S.size(), F) == S.size();
  if (F)
    fclose(F);
  if (!Wr)
  {
    fprintf(stderr, "cannot write %s\n", Fn);
    return 1;
  }
  printf("progressive off (stream v7): %zu bytes -> %s\n", S.size(), Fn);
  return 0;
}

#if IDX2_HAVE_GPU
/* --gpu: the input to the device */
static void*
GpuInput(const params& P, mmap_volume* Vol)
{
  if (ErrorExists(MapVolume(P.InputFile, P.Meta.Dims3, P.Meta.DType, Vol, map_mode::Read)))
    return nullptr;
  const size_t Bytes = size_t(Prod<i64>(P.Meta.Dims3)) * size_t(SizeOf(P.Meta.DType));
  void* D = nullptr;
  if (cudaMalloc(&D, Bytes) != cudaSuccess || cudaMemcpy(D, Vol->Vol.Buffer.Data, Bytes, cudaMemcpyHostToDevice) != cudaSuccess)
  {
    cudaFree(D);
    return nullptr;
  }
  return D;
}

/* --gpu, progressive off: the GPU codec's stream (v7) in <out_dir>/<name>/<field>.idx2 */
static int
EncodeGpuV7(const params& P)
{
  mmap_volume Vol;
  void* DIn = GpuInput(P, &Vol);
  Unmap(&Vol);
  if (!DIn)
  {
    fprintf(stderr, "cannot read %s to the GPU\n", P.InputFile);
    return 1;
  }
  idx2gpu::codec C;
  const int Dims[3] = { P.Meta.Dims3.X, P.Meta.Dims3.Y, P.Meta.Dims3.Z };
  cudaStream_t S;
  cudaStreamCreate(&S);
  const uint8_t* DOut = nullptr;
  size_t Bytes = 0;
  if (C.Init(Dims, P.Meta.DType == dtype::float64, P.SeparableAxes, P.NLevels))
    Bytes = C.Compress(DIn, P.Tolerance, S, &DOut);
  cudaStreamSynchronize(S);
  cudaFree(DIn);
  if (!Bytes)
  {
    fprintf(stderr, "GPU compress: %s\n", C.Error().c_str());
    return 1;
  }
  std::vector<uint8_t> H(Bytes);
  cudaMemcpy(H.data(), DOut, Bytes, cudaMemcpyDeviceToHost);
  CreateFullDir(idx2_PrintScratch("%s/%s", P.OutDir, P.Meta.Name));
  cstr Fn = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
  FILE* F = fopen(Fn, "wb");
  const bool Wr = F && fwrite(H.data(), 1, H.size(), F) == H.size();
  if (F)
    fclose(F);
  if (!Wr)
    return 1;
  printf("progressive off (stream v7, GPU): %zu bytes -> %s\n", Bytes, Fn);
  return 0;
}

static error<idx2_err_code> SetParams(idx2_file* Idx2, params* P);

/* --gpu, progressive on: v1.2 files coded on the GPU (the bricks along separable axes: 16 samples, the units of
the GPU coder are <= 16^3; the metadata records the brick size) */
static int
EncodeGpuV12(idx2_file* Idx2, params P)
{
  mmap_volume Vol;
  void* DIn = GpuInput(P, &Vol);
  if (!DIn)
  {
    Unmap(&Vol);
    fprintf(stderr, "cannot read %s to the GPU\n", P.InputFile);
    return 1;
  }
  { // the separable axes: the CPU encoder's trial on the input
    brick_copier Copier(&Vol.Vol);
    SetLiftThreads(P.NThreads);
    if (ErrorExists(ChooseSeparableAxes(Idx2, P, Copier)))
    {
      Unmap(&Vol);
      cudaFree(DIn);
      return 1;
    }
  }
  Unmap(&Vol);
  if (Idx2->SeparableAxes)
  {
    bool Change = false;
    for (int A = 0; A < 3; ++A)
      if ((Idx2->SeparableAxes & (1 << A)) && Idx2->BrickDims3[A] > 16)
      {
        P.BrickDims3[A] = 16;
        Change = true;
      }
    if (Change)
    {
      P.SeparableAxes = Idx2->SeparableAxes;
      Dealloc(Idx2);
      *Idx2 = idx2_file();
      if (ErrorExists(SetParams(Idx2, &P)))
      {
        cudaFree(DIn);
        return 1;
      }
    }
  }
  idx2gpu::codec C;
  cudaStream_t S;
  cudaStreamCreate(&S);
  std::string Err;
  const auto T0 = std::chrono::steady_clock::now();
  const bool Ok = idx2gpu::EncodeV12(C, DIn, Idx2, P, S, &Err);
  printf("gpu v1.2 encode: %.3f ms (the input on the device; files written)\n",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count());
  cudaFree(DIn);
  if (!Ok)
  {
    fprintf(stderr, "GPU progressive encode: %s\n", Err.c_str());
    return 1;
  }
  return 0;
}
#endif

/* progressive off: the part of the volume --first / --last / --downsampling ask for (the whole volume by default) */
static idx2v7::part
PartOfParams(const params& P)
{
  idx2v7::part Pt;
  if (!(Dims(P.DecodeExtent) == v3i(0)))
  {
    const v3i F3 = From(P.DecodeExtent), L3 = Last(P.DecodeExtent);
    for (int A = 0; A < 3; ++A)
    {
      Pt.First[A] = F3[A];
      Pt.Last[A] = L3[A];
    }
  }
  for (int A = 0; A < 3; ++A)
    Pt.Down[A] = P.DownsamplingFactor3[A];
  return Pt;
}

#if IDX2_HAVE_GPU
/* --gpu --decode: device output -> the file of the CPU decoder (OutFile) */
static int
WriteGpuOutput(const void* DOut, const v3i& Dims3, dtype DType, cstr OutFile)
{
  mmap_volume OutVol;
  if (ErrorExists(MapVolume(OutFile, Dims3, DType, &OutVol, map_mode::Write)))
  {
    fprintf(stderr, "cannot map %s\n", OutFile);
    return 1;
  }
  printf("writing output volume to %s\n", OutFile);
  const size_t Bytes = size_t(Prod<i64>(Dims3)) * size_t(SizeOf(DType));
  const bool Ok = cudaMemcpy(OutVol.Vol.Buffer.Data, DOut, Bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
  Unmap(&OutVol);
  return Ok ? 0 : 1;
}

/* --gpu --decode, progressive on: v1.2 files decoded on the GPU (the CPU decoder's output grid: region, downsampling) */
static int
DecodeGpuV12(const idx2_file& Idx2, const params& P)
{
  if (P.OutMode != params::out_mode::RegularGridFile)
  {
    fprintf(stderr, "--gpu decoding writes a raw file only\n");
    return 1;
  }
  const v3i D3 = Dims(GetGrid(Idx2, P.DecodeExtent));
  const size_t Bytes = size_t(Prod<i64>(D3)) * size_t(SizeOf(Idx2.DType));
  void* DOut = nullptr;
  if (cudaMalloc(&DOut, Bytes) != cudaSuccess)
  {
    fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }
  idx2gpu::codec C;
  cudaStream_t S;
  cudaStreamCreate(&S);
  std::string Err;
  double HostMs = 0, GpuMs = 0;
  const bool Ok = idx2gpu::DecodeV12(C, Idx2, P, DOut, S, &Err, &HostMs, &GpuMs);
  if (!Ok)
  {
    cudaFree(DOut);
    fprintf(stderr, "GPU progressive decode: %s\n", Err.c_str());
    return 1;
  }
  if (getenv("IDX2GPU_V12REPS"))
  { // timing: decode again (the plan and the files are cached)
    const int Reps = atoi(getenv("IDX2GPU_V12REPS"));
    for (int R = 0; R < Reps; ++R)
    {
      double H = 0, G = 0;
      idx2gpu::DecodeV12(C, Idx2, P, DOut, S, &Err, &H, &G);
      HostMs = std::min(HostMs, H);
      GpuMs = std::min(GpuMs, G);
    }
  }
  printf("gpu v1.2 decode: host (chunks) %.3f ms, gpu %.3f ms\n", HostMs, GpuMs);
  metadata Met;
  memcpy(Met.Name, Idx2.Name, sizeof(Met.Name));
  memcpy(Met.Field, Idx2.Field, sizeof(Met.Field));
  Met.Dims3 = D3;
  Met.DType = Idx2.DType;
  cstr OutFile = P.OutFile ? idx2_PrintScratch("%s/%s", P.OutDir, P.OutFile)
                           : idx2_PrintScratch("%s/%s-tolerance-%f.raw", P.OutDir, ToRawFileName(Met), P.DecodeTolerance);
  const int Rc = WriteGpuOutput(DOut, D3, Idx2.DType, OutFile);
  cudaFree(DOut);
  return Rc;
}

/* --gpu --decode, progressive off: the stream v7 decoded on the GPU */
static int
DecodeGpuV7(const params& P, const std::vector<uint8_t>& Sb)
{
  int Dims[3];
  bool F64;
  if (!idx2v7::Peek(Sb.data(), Sb.size(), Dims, &F64))
  {
    fprintf(stderr, "%s\n", idx2v7::StreamError(Sb.data(), Sb.size()).c_str());
    return 1;
  }
  const dtype DType = F64 ? dtype::float64 : dtype::float32;
  if (P.DecodeTolerance > 0)
    fprintf(stderr, "progressive off (stream v7): --tolerance is ignored\n");
  const idx2v7::part Pt = PartOfParams(P);
  int GF[3], GN[3], GS[3];
  std::string PErr;
  if (!idx2v7::PartGrid(Sb.data(), Sb.size(), Pt, GF, GN, GS, &PErr))
  {
    fprintf(stderr, "GPU decompress: %s\n", PErr.c_str());
    return 1;
  }
  const size_t Bytes = size_t(GN[0]) * GN[1] * GN[2] * (F64 ? 8 : 4);
  uint8_t* DComp = nullptr;
  void* DOut = nullptr;
  if (cudaMalloc(&DComp, Sb.size()) != cudaSuccess || cudaMalloc(&DOut, Bytes) != cudaSuccess ||
      cudaMemcpy(DComp, Sb.data(), Sb.size(), cudaMemcpyHostToDevice) != cudaSuccess)
  {
    fprintf(stderr, "cannot copy the stream to the GPU\n");
    return 1;
  }
  idx2gpu::codec C;
  cudaStream_t S;
  cudaStreamCreate(&S);
  const bool Ok = C.DecompressPart(DComp, Sb.size(), Pt, DOut, S);
  cudaStreamSynchronize(S);
  if (Ok && getenv("IDX2GPU_V7REPS"))
  { // timing (as idx2Bench's gpu7 decode: device stream to device array): decode again, best and median of the reps
    std::vector<double> Ms;
    for (int R = 0, N = atoi(getenv("IDX2GPU_V7REPS")); R < N; ++R)
    {
      cudaDeviceSynchronize();
      const auto T0 = std::chrono::steady_clock::now();
      C.DecompressPart(DComp, Sb.size(), Pt, DOut, S);
      cudaStreamSynchronize(S);
      Ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count());
    }
    std::sort(Ms.begin(), Ms.end());
    if (!Ms.empty())
      printf("gpu v7 decode: best %.3f ms, median %.3f ms (%zu reps)\n", Ms[0], Ms[Ms.size() / 2], Ms.size());
  }
  cudaFree(DComp);
  if (!Ok)
  {
    cudaFree(DOut);
    fprintf(stderr, "GPU decompress: %s\n", C.Error().c_str());
    return 1;
  }
  std::string Stem = P.InputFile;
  const size_t Sl = Stem.find_last_of("/\\"), Dt = Stem.rfind('.');
  Stem = Stem.substr(Sl == std::string::npos ? 0 : Sl + 1, Dt == std::string::npos || (Sl != std::string::npos && Dt < Sl) ? std::string::npos : Dt - (Sl == std::string::npos ? 0 : Sl + 1));
  cstr OutFile = P.OutFile ? idx2_PrintScratch("%s/%s", P.OutDir, P.OutFile)
                           : idx2_PrintScratch("%s/%s-[%d-%d-%d]-%s.raw", P.OutDir, Stem.c_str(), GN[0], GN[1], GN[2],
                                               F64 ? "Float64" : "Float32");
  const int Rc = WriteGpuOutput(DOut, v3i(GN[0], GN[1], GN[2]), DType, OutFile);
  cudaFree(DOut);
  return Rc;
}
#endif

/* whether a file is a stream (progressive off: the header's magic "IDX2") rather than v1.2 metadata (text); its bytes */
static bool
IsStream(cstr File, std::vector<uint8_t>* Bytes)
{
  FILE* F = fopen(File, "rb");
  if (!F)
    return false;
  uint8_t M[4] = {};
  const bool Magic = fread(M, 1, 4, F) == 4 && M[0] == 'I' && M[1] == 'D' && M[2] == 'X' && M[3] == '2';
  if (Magic)
  {
    fseek(F, 0, SEEK_END);
    const long N = ftell(F);
    fseek(F, 0, SEEK_SET);
    Bytes->resize(size_t(N));
    if (fread(Bytes->data(), 1, Bytes->size(), F) != Bytes->size())
      Bytes->clear();
  }
  fclose(F);
  return Magic;
}

static int
DecodeV7(const params& P, const std::vector<uint8_t>& S)
{
  int Dims[3];
  bool F64;
  if (!idx2v7::Peek(S.data(), S.size(), Dims, &F64))
  {
    fprintf(stderr, "%s\n", idx2v7::StreamError(S.data(), S.size()).c_str());
    return 1;
  }
  if (P.DecodeTolerance > 0)
    fprintf(stderr, "progressive off (stream v7): --tolerance is ignored\n");
  const dtype DType = F64 ? dtype::float64 : dtype::float32;
  std::string Err;
  const idx2v7::part Pt = PartOfParams(P);
  int GF[3], GN[3], GS[3];
  if (!idx2v7::PartGrid(S.data(), S.size(), Pt, GF, GN, GS, &Err))
  {
    fprintf(stderr, "decompress: %s\n", Err.c_str());
    return 1;
  }
  const int NT = P.NThreads > 1 ? P.NThreads : 1;
  if (P.OutMode == params::out_mode::RegularGridFile)
  {
    std::string Stem = P.InputFile;
    const size_t Sl = Stem.find_last_of("/\\"), Dt = Stem.rfind('.');
    Stem = Stem.substr(Sl == std::string::npos ? 0 : Sl + 1, Dt == std::string::npos || (Sl != std::string::npos && Dt < Sl) ? std::string::npos : Dt - (Sl == std::string::npos ? 0 : Sl + 1));
    cstr OutFile = P.OutFile ? idx2_PrintScratch("%s/%s", P.OutDir, P.OutFile)
                             : idx2_PrintScratch("%s/%s-[%d-%d-%d]-%s.raw", P.OutDir, Stem.c_str(), GN[0], GN[1], GN[2],
                                                 F64 ? "Float64" : "Float32");
    mmap_volume OutVol;
    if (ErrorExists(MapVolume(OutFile, v3i(GN[0], GN[1], GN[2]), DType, &OutVol, map_mode::Write)))
    {
      fprintf(stderr, "cannot map %s\n", OutFile);
      return 1;
    }
    printf("writing output volume to %s\n", OutFile);
    const bool Ok = idx2v7::DecompressPart(S.data(), S.size(), Pt, OutVol.Vol.Buffer.Data, NT, &Err);
    Unmap(&OutVol);
    if (!Ok)
    {
      fprintf(stderr, "decompress: %s\n", Err.c_str());
      return 1;
    }
    return 0;
  }
  std::vector<uint8_t> Out(size_t(GN[0]) * GN[1] * GN[2] * (F64 ? 8 : 4));
  if (!idx2v7::DecompressPart(S.data(), S.size(), Pt, Out.data(), NT, &Err))
  {
    fprintf(stderr, "decompress: %s\n", Err.c_str());
    return 1;
  }
  return 0;
}

/* Parse the decode options */
static void
ParseDecodeOptions(int Argc, cstr* Argv, params* P)
{
  idx2_ExitIf(!OptVal(Argc, Argv, "--decode", &P->InputFile), "Provide input file after --decode\n"); // TODO: we actually cannot detect if --decode is not followed by a file name
  v3i First3, Last3;
  if (OptExists(Argc, Argv, "--first") || OptExists(Argc, Argv, "--last"))
  {
    // Parse the first extent coordinates (--first)
    idx2_ExitIf(!OptVal(Argc, Argv, "--first", &First3),
                "Provide --first (the first sample of the box to decode)\n"
                "Example: --first 0 400 0\n");

    // Parse the last extent coordinates (--last)
    idx2_ExitIf(!OptVal(Argc, Argv, "--last", &Last3),
                "Provide --last (the last sample of the box to decode)\n"
                "Example: --first 919 655 719\n");
    P->DecodeExtent = extent(First3, Last3 - First3 + 1);
  }

  // Parse the downsampling factor
  OptVal(Argc, Argv, "--downsampling", &P->DownsamplingFactor3);

  // Parse the decode accuracy (--accuracy)
  OptVal(Argc, Argv, "--tolerance", &P->DecodeTolerance);

  // Parse the input directory (--in_dir)
  OptVal(Argc, Argv, "--in_dir", &P->InDir);
  if (!OptExists(Argc, Argv, "--in_dir"))
  { // try to parse the input directory from the input file
    auto Parent = GetParentPath(P->InputFile);
    P->InDir = GetParentPath(Parent);
    if (P->InDir == Parent)
      P->InDir = "./";
  }

  P->Gpu = OptExists(Argc, Argv, "--gpu") ? 1 : 0;
  OptVal(Argc, Argv, "--threads", &P->NThreads);
}


/* Parse the metadata (name, field, dims, dtype) from the command line */
static void
ParseMetaData(int Argc, cstr* Argv, params* P)
{
  // Parse the name
  idx2_ExitIf(!OptVal(Argc, Argv, "--name", P->Meta.Name),
              "Provide --name\n"
              "Example: --name Miranda\n");

  // Parse the field name (--field)
  idx2_ExitIf(!OptVal(Argc, Argv, "--field", P->Meta.Field),
              "Provide --field\n"
              "Example: --field Density\n");

  // Parse the dimensions
  idx2_ExitIf(!OptVal(Argc, Argv, "--dims", &P->Meta.Dims3),
              "Provide --dims\n"
              "Example: --dims 384 384 256\n");

  // Parse the data type (--type)
  char DType[8];
  idx2_ExitIf(!OptVal(Argc, Argv, "--type", DType),
              "Provide --type (float32 or float64)\n"
              "Example: --type float32\n");
  P->Meta.DType = StringTo<dtype>()(stref(DType));
  idx2_ExitIf(P->Meta.DType != dtype::float32 && P->Meta.DType != dtype::float64,
              "Unsupported type\n");
}


/* If the files in P->InputFiles have different sizes, return false */
static bool
CheckFileSizes(params* P)
{
  i64 ConstantSize = 0;
  idx2_For (int, I, 0, Size(P->InputFiles))
  {
    i64 S = GetFileSize(stref(P->InputFiles[I].Arr));
    if (I == 0)
      ConstantSize = S;
    if (S != ConstantSize)
      return false;
  }

  int DTypeSize = SizeOf(P->Meta.DType);
  idx2_ExitIf(ConstantSize % DTypeSize != 0, "File size not multiple of dtype size\n");
  //P->NSamplesInFile = ConstantSize / DTypeSize;

  return true;
}


/* Parse the options specific to encoding */
static void
ParseEncodeOptions(int Argc, cstr* Argv, params* P)
{
  idx2_ExitIf(!OptVal(Argc, Argv, "--encode", &P->InputFile), "Provide input file after --encode\n"); // TODO: we actually cannot currently detect if --encode is not followed by a file names
  // First, try to parse the metadata from the file name
  auto ParseOk = StrToMetaData(P->InputFile, &P->Meta);
  // if the previous parse fails, parse metadata from the command line
  if (!ParseOk)
  {
    ParseMetaData(Argc, Argv, P);

    // If the input file is a .txt file, read all the file names in the txt into an array
    if (GetExtension(P->InputFile) == idx2_StRef("txt"))
    {
      // Parse the file names
      idx2_RAII(FILE*, Fp = fopen(P->InputFile, "rb"), , if (Fp) fclose(Fp));
      ReadLines(Fp, &P->InputFiles);
      idx2_ExitIf(!CheckFileSizes(P), "Input files have to be of the same size\n");
    }
  }

  // Check the data type
  idx2_ExitIf(P->Meta.DType == dtype::__Invalid__, "Data type not supported\n");

  // Parse the brick dimensions (--brick_size)
  OptVal(Argc, Argv, "--brick_size", &P->BrickDims3);
  //idx2_ExitIf(!OptVal(Argc, Argv, "--brick_size", &P->BrickDims3),
  //            "Provide --brick_size\n"
  //            "Example: --brick_size 32 32 32\n");

  // Parse the number of levels (--num_levels)
  OptVal(Argc, Argv, "--num_levels", &P->NLevels);

  // Parse the tolerance (--tolerance)
  OptVal(Argc, Argv, "--tolerance", &P->Tolerance);
  if (P->Tolerance <= 0)
  {
    if (P->Meta.DType == dtype::float32)
      P->Tolerance = GetMachineEpsilon<f32>();
    else if (P->Meta.DType == dtype::float64)
      P->Tolerance = GetMachineEpsilon<f64>();
    printf("tolerance = %.16f (machine epsilon)\n", P->Tolerance);
  }

  OptVal(Argc, Argv, "--bit_planes_per_chunk", &P->BitPlanesPerChunk);
  OptVal(Argc, Argv, "--bit_planes_per_file", &P->BitPlanesPerFile);
  OptVal(Argc, Argv, "--bricks_per_chunk", &P->BricksPerChunk);
  OptVal(Argc, Argv, "--chunks_per_file", &P->ChunksPerFile);
  OptVal(Argc, Argv, "--files_per_dir", &P->FilesPerDir);

  // Bit-plane progressive files (1, default: format 1.2) or one stream file (0: stream v7)
  OptVal(Argc, Argv, "--progressive", &P->Progressive);
  // --gpu: encode on the GPU (builds with the GPU codec)
  P->Gpu = OptExists(Argc, Argv, "--gpu") ? 1 : 0;
  // Parse the optional output directory (--out_dir)
  OptVal(Argc, Argv, "--out_dir", &P->OutDir);

  // Parse the separable axes (--separable none|auto|x|y|z|xy|...)
  char Sep[16] = {};
  if (OptVal(Argc, Argv, "--separable", Sep))
  {
    if (strcmp(Sep, "auto") == 0)
      P->SeparableAxes = -1;
    else
    {
      P->SeparableAxes = 0;
      for (const char* C = Sep; *C; ++C)
        if (*C >= 'x' && *C <= 'z')
          P->SeparableAxes |= 1 << (*C - 'x');
    }
  }

  // Parse the number of threads (--threads)
  OptVal(Argc, Argv, "--threads", &P->NThreads);
}


/* Parse the parameters to the program from the command line */
params
ParseParams(int Argc, cstr* Argv)
{
  params P;

  P.Action = OptExists(Argc, Argv, "--encode")   ? action::Encode
             : OptExists(Argc, Argv, "--decode") ? P.Action = action::Decode
                                                 : action::__Invalid__;

  idx2_ExitIf(P.Action == action::__Invalid__,
              "Provide either --encode or --decode\n"
              "Example 1: --encode /Users/abc/Miranda-Density-[384-384-256]-Float64.raw\n"
              "Example 2: --encode Miranda-Density-[384-384-256]-Float64.raw\n"
              "Example 3: --decode /Users/abc/Miranda/Density.idx2\n"
              "Example 4: --decode Miranda/Density.idx2\n");

  //// Parse the input file (--input)
  //idx2_ExitIf(!OptVal(Argc, Argv, "--input", &P.InputFile),
  //            "Provide --input\n"
  //            "Example: --input /Users/abc/MIRANDA-DENSITY-[384-384-256]-Float64.raw\n");

  // Parse the pause option (--pause): wait for keyboard input at the end
  P.Pause = OptExists(Argc, Argv, "--pause");

  // Parse the optional output directory (--out_dir)
  OptVal(Argc, Argv, "--out_dir", &P.OutDir);
  // Parse the optional output file (--out_file)
  OptVal(Argc, Argv, "--out_file", &P.OutFile);

  // Parse the dry run option (--dry): if enabled, skip writing the output file
  P.OutMode =
    OptExists(Argc, Argv, "--dry") ? params::out_mode::NoOutput : params::out_mode::RegularGridFile;

  // Perform parsing depending on the action
  if (P.Action == action::Encode)
    ParseEncodeOptions(Argc, Argv, &P);
  else if (P.Action == action::Decode)
    ParseDecodeOptions(Argc, Argv, &P);

  return P;
}


/* "Copy" the parameters from the command line to the internal idx2_file struct */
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

int
Idx2App(int Argc, const char* Argv[])
{
  SetHandleAbortSignals();

  idx2_RAII(params, P, P = ParseParams(Argc, Argv));

  idx2_RAII(timer,
            Timer,
            StartTimer(&Timer),
            printf("Total time: %f seconds\n", Seconds(ElapsedTime(&Timer))));

  /* Perform the action */
  idx2_RAII(idx2_file, Idx2);

  if (P.Action == action::Encode)
  {
    RemoveDir(idx2_PrintScratch("%s/%s/%s", P.OutDir, P.Meta.Name, P.Meta.Field));
#if IDX2_HAVE_GPU
    if (P.Gpu && P.Progressive == 0)
      return EncodeGpuV7(P);
#endif
    if (P.Progressive == 0)
      return EncodeV7(P);
    idx2_ExitIfError(SetParams(&Idx2, &P));
#if IDX2_HAVE_GPU
    if (P.Gpu)
      return EncodeGpuV12(&Idx2, P);
#endif

#if VISUS_IDX2
    //make sure these instances are alive for encoding/decoding operations
    Visus::SharedPtr<Visus::IdxDataset2> dataset;
    Visus::SharedPtr<Visus::Access> access;
    if (!Visus::cbool(Visus::Utils::getEnv("DISABLE_EXTERNAL_ACCESS", "0"))) //for debugging purpouse I can disable external access
    {
      // need to have the *.idx2 file written in advance (otherwise I cannot load the IdxDataset2 inside OpenVisus)
      std::string url = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
      {
        auto Min = 0.0;
        std::swap(Idx2.ValueRange.Min, Min);
        auto Max = 1.0;
        std::swap(Idx2.ValueRange.Max, Max);
        Visus::FileUtils::createDirectory(Visus::Path(url).getParent());
        WriteMetaFile(Idx2, P, url.c_str());
        std::swap(Idx2.ValueRange.Min, Min);
        std::swap(Idx2.ValueRange.Max, Max);
      }

      dataset = std::dynamic_pointer_cast<Visus::IdxDataset2>(Visus::LoadDataset(url));
      access = dataset->createAccess();
      access->setWritingMode();
      dataset->enableExternalWrite(Idx2, access);
      dataset->enableExternalRead(Idx2, access);
    }
#endif

    if (Size(P.InputFiles) > 0)
    { // the input contains multiple files
      idx2_ExitIf(true, "File list input not supported at the moment\n");
    }
    else if (Size(P.InputFiles) == 0)
    { // a single raw volume is provided
      idx2_RAII(mmap_volume, Vol, (void)Vol, Unmap(&Vol));
      //      error Result = ReadVolume(P.Meta.File, P.Meta.Dims3, P.Meta.DType, &Vol.Vol);
      idx2_ExitIfError(MapVolume(P.InputFile, P.Meta.Dims3, P.Meta.DType, &Vol, map_mode::Read));
      brick_copier Copier(&Vol.Vol);
      idx2_ExitIfError(Encode(&Idx2, P, Copier));
    }
  }
  else if (P.Action == action::Decode)
  {
    std::vector<uint8_t> SBytes;
    if (IsStream(P.InputFile, &SBytes))
    { // progressive off
#if IDX2_HAVE_GPU
      if (P.Gpu)
        return DecodeGpuV7(P, SBytes);
#endif
      return DecodeV7(P, SBytes);
    }
    idx2_ExitIfError(Init(&Idx2, P));
#if IDX2_HAVE_GPU
    if (P.Gpu)
      return DecodeGpuV12(Idx2, P);
#endif

#if VISUS_IDX2
    // make sure these instances are alive for encoding/decoding operations
    Visus::SharedPtr<Visus::IdxDataset2> dataset;
    Visus::SharedPtr<Visus::Access> access;
    if (!Visus::cbool(Visus::Utils::getEnv("DISABLE_EXTERNAL_ACCESS", "0")))
    {
      std::string url = idx2_PrintScratch("%s%s/%s.idx2", Idx2.Dir.ConstPtr, Idx2.Name, Idx2.Field);
      auto dataset = std::dynamic_pointer_cast<Visus::IdxDataset2>(Visus::LoadDataset(url));
      auto access = dataset->createAccess();
      dataset->enableExternalRead(Idx2, access);
    }
#endif

    idx2_ExitIfError(Decode(Idx2, P));
  }

  if (P.Pause)
  {
    printf("Press any key to end...\n");
    getchar();
  }

  //_CrtDumpMemoryLeaks();
  return 0;
}

#if !VISUS_IDX2 // visus will have a different entry point
#include "../Core/idx2BrickCoder.h"
#include <string>
#if defined(__linux__)
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* With more than one thread, run with OMP_WAIT_POLICY=passive unless the user chose a policy (why:
Core/idx2WaitPolicy.cpp). The library sets it before libgomp starts in static ELF builds, so the
variable is already set here; otherwise (a shared idx2Core, or an environment without the variable
the library borrows, e.g. env -i) libgomp has read the default policy before main, and the process
re-executes itself once with the variable set. */
static void
SetPassiveWaitPolicy(int Argc, const char* Argv[])
{
  if (getenv("OMP_WAIT_POLICY") || getenv("IDX2_NO_REEXEC"))
    return;
  int Threads = 1;
  for (int I = 1; I + 1 < Argc; ++I)
    if (strcmp(Argv[I], "--threads") == 0)
      Threads = atoi(Argv[I + 1]);
  if (Threads <= 1)
    return;
  setenv("OMP_WAIT_POLICY", "passive", 1);
  setenv("IDX2_NO_REEXEC", "1", 1);
  execv("/proc/self/exe", (char* const*)Argv);
  /* exec failed: carry on with the default policy */
}
#endif

int main(int Argc, const char* Argv[]) {
  if (const char* Env = getenv("IDX2_SIG_TRAIN"))
  { // (developer tool) IDX2_SIG_TRAIN=<dir of count dumps>:<output file>: build the default significance model
    std::string S = Env;
    size_t C = S.rfind(':');
    return (C != std::string::npos && idx2::TrainSigPrior(S.substr(0, C).c_str(), S.substr(C + 1).c_str())) ? 0 : 1;
  }
#if defined(__linux__)
  SetPassiveWaitPolicy(Argc, Argv);
#endif
  return Idx2App(Argc, Argv);
}
#endif

