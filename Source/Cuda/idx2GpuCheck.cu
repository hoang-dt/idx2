// Debug check: GPU forward transform (dumped per level by the codec, IDX2GPU_DUMP_LEVELS) vs the CPU transform
// (idx2 core: SeparableLift, ForwardBrickLift, low-pass extraction), for the same plan.
// Usage: idx2GpuCheck <file> nx ny nz f32|f64 <rel tol>
#include "idx2Gpu.h"
#include "../Core/idx2Plan.h"
#include "../Core/idx2BrickCoder.h"
#include "../Core/Volume.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace idx2;

/* Run the CPU coder on every unit of level L (coefficients C), compare its exact bit counts with the GPU
sizes dump and its reconstruction with the GPU decoder dump (taken before the inverse transform) */
template <typename Real> static void
CompareUnits(const idx2gpu::host_plan& Plan, int L, const Real* C, const v3i& LD, double Tol, const char* Prefix)
{
  const idx2gpu::plan_desc& D = Plan.Desc;
  const int Cut = idx2gpu::CutFromTolerance(Tol);
  std::vector<uint32_t> Gs(size_t(D.NUnits) * 32);
  std::vector<uint8_t> Ge(D.NUnits);
  std::string Fs = std::string(Prefix) + ".sizes";
  if (FILE* F = fopen(Fs.c_str(), "rb")) { fread(Gs.data(), 4, Gs.size(), F); fread(Ge.data(), 1, Ge.size(), F); fclose(F); }
  size_t N = size_t(LD.X) * LD.Y * LD.Z;
  std::vector<Real> Gd(N);
  std::string Fd = std::string(Prefix) + "dec." + std::to_string(L) + ".raw";
  size_t GotD = 0;
  if (FILE* F = fopen(Fd.c_str(), "rb")) { GotD = fread(Gd.data(), sizeof(Real), N, F); fclose(F); }
  static brick_coder_ws Ews, Dws;
  int64_t UnitsBad = 0, UnitsTot = 0, ExpBad = 0, ValsBad = 0, Vals = 0;
  double BitsCpu = 0, BitsGpu = 0, MaxVd = 0;
  int Reported = 0;
  for (const idx2gpu::chunk_desc& Ch : Plan.Chunks)
  {
    if (Ch.Level != L)
      continue;
    const idx2gpu::subband_desc& Sd = Plan.Subbands[Ch.Sub];
    const idx2gpu::level_desc& Lv = D.Levels[L];
    v3i D3(Sd.Dims[0], Sd.Dims[1], Sd.Dims[2]);
    const subband_tree* T = GetSubbandTree(D3);
    for (int B = 0; B < Ch.NUnits; ++B)
    {
      int U = Ch.UnitBase + B;
      v3i O3((B % Lv.NB[0]) * D.BrickD[0], ((B / Lv.NB[0]) % Lv.NB[1]) * D.BrickD[1], (B / (Lv.NB[0] * Lv.NB[1])) * D.BrickD[2]);
      v3i Valid3 = Min(v3i(D.BrickD[0], D.BrickD[1], D.BrickD[2]), LD - O3);
      v3i SbV;
      for (int A = 0; A < 3; ++A)
        SbV[A] = Valid3[A] <= Sd.From[A] ? 0 : Min(Sd.Dims[A], (Valid3[A] - Sd.From[A] + Sd.Strd[A] - 1) / Sd.Strd[A]);
      Resize(&Ews.Vals, T->NLeaves);
      const double* Wt = Plan.Weights.data();
      auto Idx = [&](int A, int I) { return O3[A] + Sd.From[A] + I * Sd.Strd[A]; };
      for (int I = 0; I < T->NLeaves; ++I)
      {
        u32 Pos = T->LeafPos[I];
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        if (X < SbV.X && Y < SbV.Y && Z < SbV.Z)
        {
          int64_t Gi = (int64_t(Idx(2, Z)) * LD.Y + Idx(1, Y)) * LD.X + Idx(0, X);
          f64 W = (Wt[Ch.WBase[0] + Idx(0, X)] * Wt[Ch.WBase[1] + Idx(1, Y)]) * Wt[Ch.WBase[2] + Idx(2, Z)];
          Ews.Vals[I] = W * f64(C[Gi]);
        }
        else
          Ews.Vals[I] = 0;
      }
      if (L + 1 == D.NLevels && B == 0 && getenv("IDX2GPU_CHECK_PRINT"))
      {
        f64 Mx = 0;
        for (int I = 0; I < T->NLeaves; ++I)
          Mx = std::max(Mx, std::fabs(Ews.Vals[I]));
        printf("  coarse unit sub %d brick 0: plan weight %.9g maxabs %.9g dims %d %d %d from %d %d %d strd %d %d %d\n",
               Ch.Sub, (Wt[Ch.WBase[0] + Idx(0, 0)] * Wt[Ch.WBase[1] + Idx(1, 0)]) * Wt[Ch.WBase[2] + Idx(2, 0)], Mx,
               Sd.Dims[0], Sd.Dims[1], Sd.Dims[2], Sd.From[0], Sd.From[1], Sd.From[2], Sd.Strd[0], Sd.Strd[1], Sd.Strd[2]);
      }
      subband_code Code = EncodeSubbandTree(&Ews, *T, SbV, Cut, 1, D.Rounding64 / 64.0);
      int ExpCpu = Code.Empty ? 0 : Code.TopAbs - Cut + 1;
      ++UnitsTot;
      if (ExpCpu != Ge[U])
      {
        ++ExpBad;
        if (Reported++ < 5) printf("  unit %d (sub %d brick %d): exp cpu %d gpu %d\n", U, Ch.Sub, B, ExpCpu, Ge[U]);
        continue;
      }
      if (Code.Empty)
        continue;
      bool Bad = false;
      for (int G = 0; G < Code.NGroups; ++G)
      {
        int Pl = Code.TopAbs - G - Cut; // plane of group G (Bpc = 1)
        int64_t Bc = Ews.Writers[G].NWords * 64 + Ews.Writers[G].NBits;
        BitsCpu += Bc;
        BitsGpu += Gs[size_t(U) * 32 + Pl];
        if (Bc != Gs[size_t(U) * 32 + Pl])
        {
          Bad = true;
          if (Reported++ < 5) printf("  unit %d (sub %d brick %d) plane %d: bits cpu %lld gpu %u\n", U, Ch.Sub, B, Pl, (long long)Bc, Gs[size_t(U) * 32 + Pl]);
        }
      }
      UnitsBad += Bad;
      for (int G = 0; G < Code.NGroups; ++G)
        InitRead(&Dws.Readers[G], WriterData(&Ews.Writers[G]), WriterData(&Ews.Writers[G]) + WriterBytes(Ews.Writers[G]));
      DecodeSubbandTree(&Dws, *T, SbV, Code.TopAbs, Code.CutAbs, Code.CutAbs, 1, D.RecOffset, D.Rounding64 / 64.0);
      if (GotD == N)
        for (int I = 0; I < T->NLeaves; ++I)
        {
          u32 Pos = T->LeafPos[I];
          int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
          if (!(X < SbV.X && Y < SbV.Y && Z < SbV.Z))
            continue;
          int64_t Gi = (int64_t(Idx(2, Z)) * LD.Y + Idx(1, Y)) * LD.X + Idx(0, X);
          f64 W = (Wt[Ch.WBase[0] + Idx(0, X)] * Wt[Ch.WBase[1] + Idx(1, Y)]) * Wt[Ch.WBase[2] + Idx(2, Z)];
          Real Vc = Real(Dws.Vals[I] / W);
          ++Vals;
          if (Vc != Gd[Gi])
          {
            ++ValsBad;
            MaxVd = std::max(MaxVd, std::fabs(double(Vc) - double(Gd[Gi])));
            if (Reported++ < 8) printf("  unit %d leaf %d: value cpu %.9g gpu %.9g\n", U, I, double(Vc), double(Gd[Gi]));
          }
        }
    }
  }
  printf("  coder level %d: units %lld, exponent mismatches %lld, units with bit-count mismatches %lld, bits cpu %.0f gpu %.0f;"
         " decoded values differing %lld / %lld (max %.3g)%s\n", L, (long long)UnitsTot, (long long)ExpBad, (long long)UnitsBad,
         BitsCpu, BitsGpu, (long long)ValsBad, (long long)Vals, MaxVd, GotD == N ? "" : " (no decoder dump)");
}

/* Inverse path check: CPU inverse transform fed with the GPU decoder dumps (whose detail coefficients
were verified equal to the CPU decoder's); compares the low-pass positions the GPU inserted with the CPU
reconstruction of the coarser level, and the final output */
template <typename Real> static void
CheckInverse(const idx2gpu::host_plan& Plan, const char* Prefix, const std::vector<double>& GpuOut, const std::vector<double>& Orig)
{
  const idx2gpu::plan_desc& D = Plan.Desc;
  volume Prev;
  for (int L = D.NLevels - 1; L >= 0; --L)
  {
    const idx2gpu::level_desc& Lv = D.Levels[L];
    v3i LD(Lv.D[0], Lv.D[1], Lv.D[2]);
    size_t N = size_t(LD.X) * LD.Y * LD.Z;
    volume Cur;
    Resize(&Cur, LD, sizeof(Real) == 4 ? dtype::float32 : dtype::float64);
    Real* C = (Real*)Cur.Buffer.Data;
    std::string Fd = std::string(Prefix) + "dec." + std::to_string(L) + ".raw";
    FILE* F = fopen(Fd.c_str(), "rb");
    size_t Got = F ? fread(C, sizeof(Real), N, F) : 0;
    if (F) fclose(F);
    if (L + 1 < D.NLevels)
    {
      const idx2gpu::level_desc& Nx = D.Levels[L + 1];
      v3i N3(Nx.D[0], Nx.D[1], Nx.D[2]);
      v3i S3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
      const Real* Pv = (const Real*)Prev.Buffer.Data;
      size_t Bad = 0;
      double MaxD = 0;
      for (int Z = 0; Z < N3.Z; ++Z)
        for (int Y = 0; Y < N3.Y; ++Y)
          for (int X = 0; X < N3.X; ++X)
          {
            Real& Dst = C[(size_t(Z) * S3.Z * LD.Y + size_t(Y) * S3.Y) * LD.X + size_t(X) * S3.X];
            Real V = Pv[(size_t(Z) * N3.Y + Y) * N3.X + X];
            if (Dst != V) { ++Bad; MaxD = std::max(MaxD, std::fabs(double(Dst) - double(V))); }
            Dst = V;
          }
      printf("  inverse level %d: read %zu/%zu; low-pass inserted by the GPU differs from the CPU reconstruction at %zu points (max %.3g)\n",
             L, Got, N, Bad, MaxD);
      Dealloc(&Prev);
    }
    InverseBrickLift(&Cur, LD, Lv.Passes, wavelet_kind::Cdf97, D.Axes);
    Prev = Cur;
  }
  for (int Ax = 0; Ax < 3; ++Ax)
    if (D.SepAxes & (1 << Ax))
      SeparableLift(false, &Prev, Ax, D.SepPasses, wavelet_kind::Cdf97);
  const Real* R = (const Real*)Prev.Buffer.Data;
  double Lo = Orig[0], Hi = Orig[0], SeC = 0, SeG = 0, MaxD = 0;
  for (double V : Orig) { Lo = std::min(Lo, V); Hi = std::max(Hi, V); }
  for (size_t I = 0; I < Orig.size(); ++I)
  {
    double Vc = double(R[I]);
    SeC += (Vc - Orig[I]) * (Vc - Orig[I]);
    SeG += (GpuOut[I] - Orig[I]) * (GpuOut[I] - Orig[I]);
    MaxD = std::max(MaxD, std::fabs(Vc - GpuOut[I]));
  }
  double Rg = Hi - Lo;
  printf("  final: psnr cpu-inverse %.4f gpu %.4f, max|diff| %.3g\n", 20 * std::log10(Rg / std::sqrt(SeC / Orig.size())),
         20 * std::log10(Rg / std::sqrt(SeG / Orig.size())), MaxD);
  Dealloc(&Prev);
}

template <typename Real> static void
Check(const std::vector<double>& In, const int* Dims, bool F64In, double Tol, double Range, const char* Prefix)
{
  idx2gpu::host_plan Plan;
  idx2gpu::BuildPlan(Dims, F64In, -1, 0, &Plan);
  const idx2gpu::plan_desc& D = Plan.Desc;
  printf("plan: levels %d axes %d sep %d/%d units %d\n", D.NLevels, D.Axes, D.SepAxes, D.SepPasses, D.NUnits);
  v3i D3(Dims[0], Dims[1], Dims[2]);
  volume A;
  Resize(&A, D3, sizeof(Real) == 4 ? dtype::float32 : dtype::float64);
  Real* P = (Real*)A.Buffer.Data;
  for (size_t I = 0; I < In.size(); ++I)
    P[I] = Real(In[I]);
  for (int Ax = 0; Ax < 3; ++Ax)
    if (D.SepAxes & (1 << Ax))
      SeparableLift(true, &A, Ax, D.SepPasses, wavelet_kind::Cdf97);
  for (int L = 0; L < D.NLevels; ++L)
  {
    const idx2gpu::level_desc& Lv = D.Levels[L];
    v3i LD(Lv.D[0], Lv.D[1], Lv.D[2]);
    ForwardBrickLift(&A, LD, Lv.Passes, wavelet_kind::Cdf97, D.Axes);
    size_t N = size_t(LD.X) * LD.Y * LD.Z;
    std::vector<Real> G(N);
    std::string Fn = std::string(Prefix) + "." + std::to_string(L) + ".raw";
    FILE* F = fopen(Fn.c_str(), "rb");
    size_t Got = F ? fread(G.data(), sizeof(Real), N, F) : 0;
    if (F) fclose(F);
    const Real* C = (const Real*)A.Buffer.Data;
    double MaxD = 0, MaxV = 0;
    size_t NDiff = 0, First = size_t(-1);
    for (size_t I = 0; I < N && Got == N; ++I)
    {
      double Df = std::fabs(double(G[I]) - double(C[I]));
      if (G[I] != C[I]) { ++NDiff; if (First == size_t(-1)) First = I; }
      MaxD = std::max(MaxD, Df);
      MaxV = std::max(MaxV, std::fabs(double(C[I])));
    }
    printf("level %d dims %d %d %d passes %d: read %zu/%zu, differ %zu, max|diff| %.3g (max|coef| %.3g)", L, LD.X, LD.Y, LD.Z,
           Lv.Passes, Got, N, NDiff, MaxD, MaxV);
    if (First != size_t(-1))
      printf(" first at (%zu %zu %zu) gpu %.9g cpu %.9g", First % LD.X, (First / LD.X) % LD.Y, First / (size_t(LD.X) * LD.Y),
             double(G[First]), double(C[First]));
    printf("\n");
    CompareUnits<Real>(Plan, L, C, LD, Tol, Prefix);
    if (L + 1 < D.NLevels)
    { // low pass -> next level array
      const idx2gpu::level_desc& Nx = D.Levels[L + 1];
      v3i N3(Nx.D[0], Nx.D[1], Nx.D[2]);
      v3i S3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
      volume B;
      Resize(&B, N3, A.Type);
      Real* Bp = (Real*)B.Buffer.Data;
      for (int Z = 0; Z < N3.Z; ++Z)
        for (int Y = 0; Y < N3.Y; ++Y)
          for (int X = 0; X < N3.X; ++X)
            Bp[(size_t(Z) * N3.Y + Y) * N3.X + X] = C[(size_t(Z) * S3.Z * LD.Y + size_t(Y) * S3.Y) * LD.X + size_t(X) * S3.X];
      Dealloc(&A);
      A = B;
    }
  }
  Dealloc(&A);
}

int
main(int Argc, char** Argv)
{
  if (Argc < 7) { fprintf(stderr, "usage: idx2GpuCheck file nx ny nz f32|f64 reltol\n"); return 1; }
  int Dims[3] = { atoi(Argv[2]), atoi(Argv[3]), atoi(Argv[4]) };
  bool F64 = std::string(Argv[5]) == "f64";
  size_t N = size_t(Dims[0]) * Dims[1] * Dims[2];
  std::vector<double> In(N);
  FILE* F = fopen(Argv[1], "rb");
  if (F64) { std::vector<double> T(N); fread(T.data(), 8, N, F); In = T; }
  else { std::vector<float> T(N); fread(T.data(), 4, N, F); for (size_t I = 0; I < N; ++I) In[I] = T[I]; }
  fclose(F);
  double Lo = In[0], Hi = In[0];
  for (double V : In) { Lo = std::min(Lo, V); Hi = std::max(Hi, V); }
  double Tol = atof(Argv[6]) * (Hi - Lo);
  /* run the GPU codec once with the level dump */
  const char* Prefix = "/tmp/idx2bench/gcheck";
  setenv("IDX2GPU_DUMP_LEVELS", Prefix, 1);
  void* DIn;
  cudaMalloc(&DIn, N * (F64 ? 8 : 4));
  if (F64) { cudaMemcpy(DIn, In.data(), N * 8, cudaMemcpyHostToDevice); }
  else { std::vector<float> T(N); for (size_t I = 0; I < N; ++I) T[I] = float(In[I]); cudaMemcpy(DIn, T.data(), N * 4, cudaMemcpyHostToDevice); }
  idx2gpu::codec C;
  C.Init(Dims, F64, -1);
  const uint8_t* Out;
  setenv("IDX2GPU_DUMP_SIZES", (std::string(Prefix) + ".sizes").c_str(), 1);
  size_t Bytes = C.Compress(DIn, Tol, 0, &Out);
  printf("gpu bytes %zu f32 transform %d\n", Bytes, C.Header().F32Transform);
  {
    setenv("IDX2GPU_DUMP_DEC", (std::string(Prefix) + "dec").c_str(), 1);
    void* DDec;
    cudaMalloc(&DDec, N * (F64 ? 8 : 4));
    uint8_t* Arch;
    cudaMalloc(&Arch, Bytes);
    cudaMemcpy(Arch, Out, Bytes, cudaMemcpyDeviceToDevice);
    idx2gpu::stream_header H = C.Header();
    C.Decompress(Arch, Bytes, DDec, 0, &H);
    cudaDeviceSynchronize();
    std::vector<double> Go(N);
    if (F64) cudaMemcpy(Go.data(), DDec, N * 8, cudaMemcpyDeviceToHost);
    else { std::vector<float> T(N); cudaMemcpy(T.data(), DDec, N * 4, cudaMemcpyDeviceToHost); for (size_t I = 0; I < N; ++I) Go[I] = T[I]; }
    idx2gpu::host_plan Plan;
    idx2gpu::BuildPlan(Dims, F64, -1, 0, &Plan);
    if (H.F32Transform) CheckInverse<float>(Plan, Prefix, Go, In); else CheckInverse<double>(Plan, Prefix, Go, In);
  }
  if (C.Header().F32Transform)
    Check<float>(In, Dims, F64, Tol, Hi - Lo, Prefix);
  else
    Check<double>(In, Dims, F64, Tol, Hi - Lo, Prefix);
  return 0;
}
