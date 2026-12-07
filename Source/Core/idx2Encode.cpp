#include <atomic>
#include "idx2Encode.h"
#include "FileSystem.h"
#include "Function.h"
#include "InputOutput.h"
#include "Statistics.h"
#include "Timer.h"
#include "idx2BrickCoder.h"
#include "idx2Common.h"
#include "idx2Container12.h"
#include "idx2Lookup.h"
#include "idx2Write.h"
#include "zstd/zstd.h"
#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <vector>
#include "thread-pool/BS_thread_pool.hpp"
#include <cstdlib>


namespace idx2
{


/* lightweight profiling (printed when the IDX2_PROF environment variable is set) */
struct prof_scope
{
  f64* Acc;
  std::chrono::steady_clock::time_point T0;
  prof_scope(f64* A) : Acc(A), T0(std::chrono::steady_clock::now()) {}
  ~prof_scope() { *Acc += std::chrono::duration<f64>(std::chrono::steady_clock::now() - T0).count(); }
};
static thread_local f64 ProfSig_ = 0;
static thread_local f64 ProfChoose_ = 0, ProfGather_ = 0, ProfCopy_ = 0, ProfTform_ = 0, ProfBlocks_ = 0, ProfMeta_ = 0, ProfParent_ = 0, ProfFlush_ = 0;


void
CompressBufZstd(const buffer& Input, bitstream* Output)
{
  if (Size(Input) == 0)
    return;
  size_t const MaxDstSize = ZSTD_compressBound(Size(Input));
  GrowToAccomodate(Output, MaxDstSize - Size(*Output));
  size_t const CpresSize =
    ZSTD_compress(Output->Stream.Data, MaxDstSize, Input.Data, Size(Input), 1);
  if (CpresSize <= 0)
  {
    fprintf(stderr, "CompressBufZstd failed\n");
    exit(1);
  }
  Output->BitPtr = CpresSize + Output->Stream.Data;
}



/* ------------------------------------------------------------------------------------------------
The coder (see idx2BrickCoder.h and idx2Container12.h)
------------------------------------------------------------------------------------------------ */

struct brick_coder_ws_holder
{
  brick_coder_ws Ws;
  ~brick_coder_ws_holder() { Dealloc(&Ws); }
};
static thread_local brick_coder_ws_holder EncWs_;


/* Append the data of one brick (Bits bits) to a channel (level, subband, bit plane key), writing the
previous chunk of the channel out if the brick starts a new chunk */
static void
WriteBrickToChannel(idx2_file* Idx2, encode_data* E, i8 Level, i8 Subband, i16 BpKey, u64 Brick,
                    const u8* Data, i64 Bits)
{
  const i64 Bytes = (Bits + 7) / 8;
  u32 ChannelKey = GetChannelKey(BpKey, Level, Subband);
  auto ChannelIt = Lookup(E->Channels, ChannelKey);
  if (!ChannelIt)
  {
    channel Channel;
    Init(&Channel);
    Insert(&ChannelIt, ChannelKey, Channel);
  }
  channel* C = ChannelIt.Val;
  bool NewChunk = Brick >= (C->LastChunk + 1) * Idx2->BricksPerChunk[Level];
  if (NewChunk)
  {
    if (Size(C->BrickStream) > 0 || C->NBricks > 0)
      WriteChunk(*Idx2, E, C, Level, Subband, BpKey);
    C->NBricks = 0;
    C->LastChunk = Brick >> Log2Ceil(Idx2->BricksPerChunk[Level]);
  }
  /* the brick's index in the chunk (implied by the exponents) and its bits, bit-packed */
  GrowToAccomodate(&C->BrickStream, Bytes + 16);
  AppendBits(&C->BrickStream, Data, Bits);
  PushBack(&C->BrickIdx, u32(E->CurBrickInChunk));
  PushBack(&C->BrickBits, u64(Bits));
  ++C->NBricks;
  C->LastBrick = Brick;
}


/* Write the (single) exponent of a brick subband to the exponent sub channel */
static void
WriteBrickSubbandExponent(idx2_file* Idx2, encode_data* E, u64 Brick, u16 Val)
{
  const u64 SubChanKey = GetAddress(0, 0, E->Level, E->Subband, ExponentBitPlane_);
  auto ScIt = Lookup(E->SubChannels, SubChanKey);
  if (!ScIt)
  {
    sub_channel SubChan;
    Init(&SubChan);
    Insert(&ScIt, SubChanKey, SubChan);
  }
  sub_channel* Sc = ScIt.Val;
  bool NewChunk = Brick >= (Sc->LastChunk + 1) * Idx2->BricksPerChunk[E->Level];
  if (NewChunk)
  {
    WriteChunkExponents(*Idx2, E, Sc, E->Level, E->Subband);
    Sc->LastChunk = Brick >> Log2Ceil(Idx2->BricksPerChunk[E->Level]);
  }
  E->CurBrickInChunk = i32(BitSize(Sc->BrickExpStream) / 16);
  GrowToAccomodate(&Sc->BrickExpStream, 8);
  Write(&Sc->BrickExpStream, Val, 16);
  Sc->LastBrick = Brick;
}



/* Code one subband of a brick. BVol holds the brick's coefficients (a copy of the brick, f64, from position 0);
LevelDims3 are the dims of the level array and Origin3 the brick's position in it (for the boundary-aware weights). */
static void
EncodeSubband(idx2_file* Idx2, encode_data* E, const subband& S, i8 Sb, const volume& BVol, const v3i& Valid3,
              const v3i& LevelDims3, const v3i& Origin3)
{
  brick_coder_ws* Ws = &EncWs_.Ws;
  const u64 Brick = E->Brick[E->Level];
  const grid& G = S.Grid;
  v3i D3 = Dims(G);
  v3i SbValid3 = SubbandValidDims(S.Grid, Valid3);
  const subband_tree* T = GetSubbandTree(D3);
  f64 Wbuf[3][256];
  f64* W3[3] = { Wbuf[0], Wbuf[1], Wbuf[2] };
  SubbandAxisWeightsGlobal(E->Level, S, Idx2->BrickDims3, Origin3, LevelDims3, W3, Idx2->SeparableAxes,
                           Idx2->SeparablePasses);

  /* gather the coefficients in tree order: the source in raster order (rows), written to tree order through the
  inverse table (Vals fits in L1: cheaper than reading the source at the tree's scattered positions) */
  {
    prof_scope Ps(&ProfGather_);
    Resize(&Ws->Vals, T->NLeaves);
    f64* Vals = Begin(Ws->Vals);
    v3i N3 = Dims(BVol);
    v3i F3 = From(G), S3 = Strd(G);
    i64 Sx = S3.X, Sy = i64(S3.Y) * N3.X, Sz = i64(S3.Z) * N3.X * N3.Y;
    i64 Base = F3.X + i64(F3.Y) * N3.X + i64(F3.Z) * N3.X * N3.Y;
    if (!(SbValid3 == D3))
      memset(Vals, 0, sizeof(f64) * T->NLeaves);
    const f64* Src = (const f64*)BVol.Buffer.Data;
    const u32* Inv = Begin(T->RasterLeaf);
    for (int Z = 0; Z < SbValid3.Z; ++Z)
    {
      const f64 Wz = W3[2][Z];
      for (int Y = 0; Y < SbValid3.Y; ++Y)
      {
        const f64 Wy = W3[1][Y];
        const f64* Row = Src + Base + Y * Sy + Z * Sz;
        const u32* InvRow = Inv + (i64(Z) * D3.Y + Y) * D3.X;
        for (int X = 0; X < SbValid3.X; ++X)
          Vals[InvRow[X]] = (W3[0][X] * Wy * Wz) * Row[X * Sx];
      }
    }
  }

  subband_code Code;
  {
    prof_scope Ps(&ProfBlocks_);
    sig_coder Sc;
    Sc.Model = Idx2->SigModel;
    Sc.Counts = E->SigCounts;
    Code = EncodeSubbandTree(Ws, *T, SbValid3, Idx2->MinBitPlane, Idx2->BitPlanesPerChunk, Idx2->Rounding64 / 64.0, Sc);
  }
  if (E->SigCounts) // counting pass: nothing is written
    return;
  {
    prof_scope Ps(&ProfMeta_);
    int V = Code.Empty ? 0 : Code.TopAbs - Idx2->MinBitPlane + 1;
    idx2_Assert(V >= 0 && V < 65536);
    if (E->Recorder)
    { // serialize: level, subband, brick, exponent, groups, top key, then (bits, bytes) per group
      array<u8>* R = E->Recorder;
      u8 Lv = u8(E->Level), SbU = u8(Sb), Ng = u8(Code.Empty ? 0 : Code.NGroups);
      u16 Vu = u16(V);
      i16 Tk = Code.TopKey;
      PushBack(R, &Lv, 1);
      PushBack(R, &SbU, 1);
      PushBack(R, (const u8*)&Brick, 8);
      PushBack(R, (const u8*)&Vu, 2);
      PushBack(R, &Ng, 1);
      PushBack(R, (const u8*)&Tk, 2);
      for (int Gr = 0; Gr < Ng; ++Gr)
      {
        bit_writer* Wr = &Ws->Writers[Gr];
        const u8* Data = WriterData(Wr);
        u32 Bits = u32(Wr->NWords * 64 + Wr->NBits);
        PushBack(R, (const u8*)&Bits, 4);
        PushBack(R, Data, (Bits + 7) / 8);
      }
      return;
    }
    WriteBrickSubbandExponent(Idx2, E, Brick, u16(V));
    if (!Code.Empty)
    {
      for (int Gr = 0; Gr < Code.NGroups; ++Gr)
      {
        bit_writer* Wr = &Ws->Writers[Gr];
        const u8* Data = WriterData(Wr);
        WriteBrickToChannel(Idx2, E, E->Level, Sb, i16(Code.TopKey - Gr), Brick, Data, Wr->NWords * 64 + Wr->NBits);
      }
    }
  }
}


/* Replay the recorded brick subbands of one subtree (in the order they were encoded) */
static void
Replay(idx2_file* Idx2, encode_data* E, const u8* B, i64 N)
{
  i64 Pos = 0;
  while (Pos < N)
  {
    u8 Lv = B[Pos], Sb = B[Pos + 1];
    u64 Brick;
    memcpy(&Brick, B + Pos + 2, 8);
    u16 V;
    memcpy(&V, B + Pos + 10, 2);
    u8 Ng = B[Pos + 12];
    i16 Tk;
    memcpy(&Tk, B + Pos + 13, 2);
    Pos += 15;
    E->Level = i8(Lv);
    E->Subband = i8(Sb);
    WriteBrickSubbandExponent(Idx2, E, Brick, V);
    for (int Gr = 0; Gr < Ng; ++Gr)
    {
      u32 Bits;
      memcpy(&Bits, B + Pos, 4);
      Pos += 4;
      WriteBrickToChannel(Idx2, E, i8(Lv), i8(Sb), i16(Tk - Gr), Brick, B + Pos, Bits);
      Pos += (Bits + 7) / 8;
    }
  }
}


/* Dims of the next level array: the low-pass half (ceil) along the transformed axes */
static v3i
NextLevelDims(const idx2_file& Idx2, const v3i& D3)
{
  v3i N3 = D3;
  for (int A = 0; A < 3; ++A)
    if (TransformAxes(Idx2) & (1 << A))
      N3[A] = (D3[A] + 1) / 2;
  return N3;
}


/* Keep the samples at even positions (along the transformed axes) of A, as the next level array */
template <typename Real> static void
ExtractLowPassT(const idx2_file& Idx2, const volume& A, volume* B)
{
  v3i D3 = Dims(A), N3 = Dims(*B);
  int Ax = TransformAxes(Idx2);
  v3i S3((Ax & 1) ? 2 : 1, (Ax & 2) ? 2 : 1, (Ax & 4) ? 2 : 1);
  const Real* Src = (const Real*)A.Buffer.Data;
  Real* Dst = (Real*)B->Buffer.Data;
  int NT = GetLiftThreads();
#pragma omp parallel for num_threads(NT) schedule(dynamic) if (NT > 1)
  for (int Z = 0; Z < N3.Z; ++Z)
    for (int Y = 0; Y < N3.Y; ++Y)
    {
      const Real* SrcRow = Src + (i64(Z) * S3.Z * D3.Y + i64(Y) * S3.Y) * D3.X;
      Real* DstRow = Dst + (i64(Z) * N3.Y + Y) * N3.X;
      for (int X = 0; X < N3.X; ++X)
        DstRow[X] = SrcRow[X * S3.X];
    }
}


static void
ExtractLowPass(const idx2_file& Idx2, const volume& A, volume* B)
{
  if (A.Type == dtype::float32)
    ExtractLowPassT<f32>(Idx2, A, B);
  else
    ExtractLowPassT<f64>(Idx2, A, B);
}


/* Every level is transformed as a whole (no brick boundaries inside the volume); the bricks only partition the
coefficients for coding / storage. All the levels are transformed first (the finest dominates the memory, so
keeping the coarser ones costs little), the significance masks of a sample of the bricks are counted, the model
is built and stored, then the levels are coded. */
static error<idx2_err_code>
EncodeLevels(idx2_file* Idx2, const params& P, brick_copier& Copier, encode_data* E)
{
  const i8 Lc = Idx2->NLevels - 1;
  const int Axes = TransformAxes(*Idx2);
  SetLiftThreads(P.NThreads);
  v3i D3 = Idx2->Dims3;
  volume A;
  /* moderate precision: the level arrays are kept in f32. The choice needs the value range: a sparse sample of the
  input rules out f32 cheaply, the exact range (from the copy) confirms it (in the rare case it does not, the array
  is widened to f64) */
  bool TryF32 = false;
  const bool F64In = Copier.Volume->Type == dtype::float64;
  if ((Idx2->DType == dtype::float32 && Copier.Volume->Type == dtype::float32) || F64In)
  { /* a sparse sample: range (rules f32 out cheaply) and mean (the data are centered on it, so that the f32
    rounding is relative to the deviations, not to the offset of the values) */
    i64 N = Size(Copier.Volume->Buffer) / (F64In ? 8 : 4);
    auto At = [&](i64 I) {
      return F64In ? ((const f64*)Copier.Volume->Buffer.Data)[I] : f64(((const f32*)Copier.Volume->Buffer.Data)[I]);
    };
    f64 Lo = At(0), Hi = At(0), Sum = 0;
    i64 Ns = 0;
    for (i64 I = 0; I < N; I += 1021)
    {
      f64 V = At(I);
      Lo = V < Lo ? V : Lo;
      Hi = V > Hi ? V : Hi;
      Sum += V;
      ++Ns;
    }
    Idx2->Center = f64(f32(Sum / f64(Ns))); // (an f32 value: exact in the metadata and in f32 arithmetic)
    Copier.Offset = Idx2->Center;
    TryF32 = UseF32Transform(Idx2->Tolerance, Hi - Lo, F64In, true);
  }
  Resize(&A, D3, TryF32 ? dtype::float32 : dtype::float64, &Mallocator());
  {
    prof_scope Ps(&ProfCopy_);
    int NT = GetLiftThreads();
    int NS = Min(D3.Z, NT * 4);
    std::vector<v2d> MinMaxes(NS, v2d(traits<f64>::Max, traits<f64>::Min));
#pragma omp parallel for num_threads(NT) schedule(dynamic) if (NT > 1)
    for (int I = 0; I < NS; ++I)
    { // each slab of z planes is copied by one thread
      int Z0 = int(i64(D3.Z) * I / NS), Z1 = int(i64(D3.Z) * (I + 1) / NS);
      if (Z1 <= Z0)
        continue;
      extent Slab(v3i(0, 0, Z0), v3i(D3.X, D3.Y, Z1 - Z0));
      MinMaxes[I] = Copier.Copy(Slab, Slab, &A);
    }
    for (const v2d& MinMax : MinMaxes)
    {
      Idx2->ValueRange.Min = Min(Idx2->ValueRange.Min, MinMax.Min);
      Idx2->ValueRange.Max = Max(Idx2->ValueRange.Max, MinMax.Max);
    }
    if (A.Type == dtype::float32 &&
        !UseF32Transform(Idx2->Tolerance, Idx2->ValueRange.Max - Idx2->ValueRange.Min, F64In, true))
    { // widen to f64
      volume W;
      Resize(&W, D3, dtype::float64, &Mallocator());
      const f32* Src = (const f32*)A.Buffer.Data;
      f64* Dst = (f64*)W.Buffer.Data;
      i64 N = i64(D3.X) * D3.Y * D3.Z;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 65536) if (NT > 1)
      for (i64 I = 0; I < N; ++I)
        Dst[I] = Src[I];
      Dealloc(&A);
      A = W;
    }
  }
  const bool F32 = A.Type == dtype::float32;
  Idx2->F32Transform = i8(F32);
  /* separable axes: decomposed on their own first */
  for (int Ax = 0; Ax < 3; ++Ax)
    if (Idx2->SeparableAxes & (1 << Ax))
    {
      prof_scope Ps(&ProfTform_);
      SeparableLift(true, &A, Ax, Idx2->SeparablePasses);
    }
  std::unique_ptr<BS::thread_pool> Pool;
  if (P.NThreads > 1)
    Pool.reset(new BS::thread_pool(P.NThreads));
  /* the bricks of a level, in traversal order */
  auto LevelBricks = [&](i8 L) {
    std::vector<v3i> Bricks;
    v3i NB3 = Idx2->NBricks3[L];
    idx2_BrickTraverse(
      Bricks.push_back(Top.BrickFrom3);
      ,
      128,
      Idx2->BricksOrder[L],
      v3i(0),
      NB3,
      extent(NB3),
      extent(NB3));
    return Bricks;
  };
  /* code (or, with Ed->SigCounts, count) one brick of level L (transformed level array LA, dims LD3) */
  auto CodeBrick = [&](encode_data* Ed, i8 L, const volume& LA, const v3i& LD3, const v3i& B3) {
    const bool Coarsest = L == Lc;
    const array<subband>& Sbs = LevelSubbands(*Idx2, L);
    Ed->Level = L;
    Ed->Bricks3[L] = B3;
    Ed->Brick[L] = GetLinearBrick(*Idx2, L, B3);
    v3i Origin3 = B3 * Idx2->BrickDims3;
    v3i Valid3 = Min(Idx2->BrickDims3, LD3 - Origin3);
    /* copy the brick out of the level array once (contiguous rows), then gather from the copy (gathering straight
    from the level array was slower: the rows of a brick are far apart in a big level array) */
    static thread_local volume Local;
    if (!Local.Buffer)
      Resize(&Local, Idx2->BrickDims3, dtype::float64, &Mallocator());
    {
      prof_scope Ps(&ProfGather_);
      v3i BD3 = Idx2->BrickDims3;
      f64* Dst = (f64*)Local.Buffer.Data;
      if (F32)
      {
        const f32* Src = (const f32*)LA.Buffer.Data;
        for (int Z = 0; Z < Valid3.Z; ++Z)
          for (int Y = 0; Y < Valid3.Y; ++Y)
          {
            f64* D = Dst + (i64(Z) * BD3.Y + Y) * BD3.X;
            const f32* S = Src + (i64(Origin3.Z + Z) * LD3.Y + Origin3.Y + Y) * LD3.X + Origin3.X;
            for (int X = 0; X < Valid3.X; ++X)
              D[X] = S[X];
          }
      }
      else
      {
        const f64* Src = (const f64*)LA.Buffer.Data;
        for (int Z = 0; Z < Valid3.Z; ++Z)
          for (int Y = 0; Y < Valid3.Y; ++Y)
            memcpy(Dst + (i64(Z) * BD3.Y + Y) * BD3.X,
                   Src + (i64(Origin3.Z + Z) * LD3.Y + Origin3.Y + Y) * LD3.X + Origin3.X,
                   Valid3.X * sizeof(f64));
      }
    }
    idx2_For (i8, Sb, 0, (i8)Size(Sbs))
    {
      if (Sb == 0 && !Coarsest)
        continue;
      Ed->Subband = Sb;
      EncodeSubband(Idx2, Ed, Sbs[Sb], Sb, Local, Valid3, LD3, Origin3);
    }
  };
  /* code the bricks of level L, in parallel (recorded, then replayed in order) if there is a pool */
  auto CodeLevel = [&](i8 L, const volume& LA, const v3i& LD3) {
    std::vector<v3i> Bricks = LevelBricks(L);
    if (!Pool)
    {
      for (const v3i& B3 : Bricks)
        CodeBrick(E, L, LA, LD3, B3);
      return;
    }
    const i64 NB = i64(Bricks.size());
    const i64 Group = Max(i64(1), NB / (8 * i64(P.NThreads)));
    const i64 NG = (NB + Group - 1) / Group;
    std::vector<array<u8>> Records(NG);
    std::vector<std::future<void>> Futures(NG);
    for (i64 G = 0; G < NG; ++G)
    {
      Futures[G] = Pool->submit([&, G]() {
        encode_data Et;
        Init(&Et);
        Et.Recorder = &Records[G];
        for (i64 I = G * Group; I < Min(NB, (G + 1) * Group); ++I)
          CodeBrick(&Et, L, LA, LD3, Bricks[I]);
        Dealloc(&Et);
      });
    }
    for (i64 G = 0; G < NG; ++G)
    {
      Futures[G].get();
      Replay(Idx2, E, Begin(Records[G]), Size(Records[G]));
      Dealloc(&Records[G]);
    }
  };
  auto NextLevel = [&](const volume& Cur, v3i* CurD3) {
    prof_scope Ps(&ProfParent_);
    v3i N3 = NextLevelDims(*Idx2, *CurD3);
    volume B;
    Resize(&B, N3, Cur.Type, &Mallocator());
    ExtractLowPass(*Idx2, Cur, &B);
    *CurD3 = N3;
    return B;
  };

  std::vector<volume> Lvs(Lc + 1);
  std::vector<v3i> LDs(Lc + 1);
  for (i8 L = 0; L <= Lc; ++L)
  {
    {
      prof_scope Ps(&ProfTform_);
      ForwardBrickLift(&A, D3, LevelPasses(*Idx2, L), Axes);
    }
    Lvs[L] = A;
    LDs[L] = D3;
    if (L < Lc)
      A = NextLevel(A, &D3);
  }
  {
    prof_scope Ps(&ProfSig_);
    int SampleShift = 4; // 1/16 of the bricks of each level (0: all)
    if (cstr Env = getenv("IDX2_SIG_SAMPLE"))
      SampleShift = Max(0, atoi(Env));
    /* a sample of 1 / 2^SampleShift of the bricks of each level is counted (IDX2_SIG_SAMPLE=0: all, as the training
    of the default model does) */
    const int NT = Pool ? P.NThreads : 1;
    /* per thread: two halves of the bricks; calloc: the pages of contexts never counted are never touched */
    struct free_deleter
    {
      void operator()(sig_counts* P) const { free(P); }
    };
    std::vector<std::unique_ptr<sig_counts, free_deleter>> Cnt(2 * NT);
    for (auto& Cp : Cnt)
      Cp.reset((sig_counts*)calloc(1, sizeof(sig_counts)));
    std::vector<std::vector<v3i>> Sample(Lc + 1), LevelLists(Lc + 1);
    i64 NBricksAll = 0;
    for (i8 L = 0; L <= Lc; ++L)
    {
      LevelLists[L] = LevelBricks(L);
      NBricksAll += i64(LevelLists[L].size());
    }
    /* large data: at most SampleCap sampled bricks (>= SampleCap / 2): the count costs 1 / 2^SampleShift of the
    coding (1-2% of the encode at 1/16), the model needs a number of masks, not a fraction of the data. Sizes vs
    the sample (Nyx fields stacked, 512 x 512 x 3072, k = 6 / 12 / 20): 1/32 (~770 bricks) vs 1/16 (~1540):
    +0.005 / +0.06 / +0.007%, 1/64: +0.06 / +0.13 / +0.02%; 1/8: -0.07 / -0.01 / -0.002%. Binds above ~65K
    bricks (~2G values with 32^3 bricks). IDX2_SIG_SAMPLE_CAP=0: no cap. */
    i64 SampleCap = 4096;
    if (cstr Env = getenv("IDX2_SIG_SAMPLE_CAP"))
      SampleCap = atoll(Env);
    if (SampleShift > 0 && SampleCap > 0)
      while (SampleShift < 40 && (NBricksAll >> SampleShift) > SampleCap)
        ++SampleShift;
    for (i8 L = 0; L <= Lc; ++L)
    {
      std::vector<v3i> Rest;
      for (const v3i& B3 : LevelLists[L])
      {
        u64 Lin = GetLinearBrick(*Idx2, L, B3);
        if (SampleShift == 0 || ((Lin * 0x9E3779B97F4A7C15ull) >> (64 - SampleShift)) == 0)
          Sample[L].push_back(B3);
        else
          Rest.push_back(B3);
      }
      if (Sample[L].empty() && !Rest.empty()) // a tiny level: at least one brick
        Sample[L].push_back(Rest[Rest.size() / 2]);
    }
    auto CountBricks = [&](const std::vector<std::vector<v3i>>& Sets) {
      /* the bricks of all levels in one list, handed out in small batches (one wait instead of one per level:
      the coarse levels have few bricks; the cost of a brick varies a lot) */
      std::vector<std::pair<i8, v3i>> All;
      for (i8 L = 0; L <= Lc; ++L)
        for (const v3i& B3 : Sets[L])
          All.push_back({ L, B3 });
      const i64 NB = i64(All.size());
      std::atomic<i64> Next(0);
      const i64 Batch = 2;
      auto Task = [&](int T) {
        encode_data Et;
        Init(&Et);
        for (i64 I0; (I0 = Next.fetch_add(Batch, std::memory_order_relaxed)) < NB;)
          for (i64 I = I0; I < Min(NB, I0 + Batch); ++I)
          {
            const i8 L = All[I].first;
            const u64 Lin = GetLinearBrick(*Idx2, L, All[I].second);
            Et.SigCounts = Cnt[2 * T + int((Lin * 0xD6E8FEB86659FD93ull) >> 63)].get();
            CodeBrick(&Et, L, Lvs[L], LDs[L], All[I].second);
          }
        Dealloc(&Et);
      };
      if (!Pool)
        Task(0);
      else
      {
        std::vector<std::future<void>> Futures;
        for (int T = 0; T < NT; ++T)
          Futures.push_back(Pool->submit([&, T]() { Task(T); }));
        for (auto& F : Futures)
          F.get();
      }
    };
    timer SigTimer;
    StartTimer(&SigTimer);
    f64 SigT[4] = {}; // (IDX2_PROF) count, sums, model, write
    CountBricks(Sample);
    const f64 Scale = f64(u64(1) << SampleShift);
    SigT[0] = Seconds(ElapsedTime(&SigTimer));
    ResetTimer(&SigTimer);
#pragma omp parallel for num_threads(NT) schedule(dynamic, 64) if (NT > 1)
    for (int C = 0; C < SigNCtxAll; ++C) // halves: Cnt[0] (even), Cnt[1] (odd)
    {
      const int NS = 1 << SigCtxBits(C);
      for (int T = 2; T < 2 * NT; ++T)
        if (Cnt[T]->Used[C])
        {
          for (int S = 0; S < NS; ++S)
            Cnt[T & 1]->N[C][S] += Cnt[T]->N[C][S];
          Cnt[T & 1]->Used[C] = 1;
        }
      if (Scale == 1 && Cnt[1]->Used[C]) // every brick counted: the counts are the data
        for (int S = 0; S < NS; ++S)
        {
          Cnt[0]->N[C][S] += Cnt[1]->N[C][S];
          Cnt[1]->N[C][S] = 0;
        }
    }
    if (cstr Env = getenv("IDX2_SIG_DUMP"))
    { /* (training the default model) the counts: u32 [SigNCtx + RefJNCtx][257] (the mask contexts, then the joint
      first refinement contexts; not the signs), scaled to the whole data */
      if (FILE* Fd = fopen(Env, "wb"))
      {
        fwrite(&Scale, sizeof(Scale), 1, Fd);
        std::vector<u32> Sum(size_t(SigNCtx + RefJNCtx) * 257);
        for (int I = 0; I < SigNCtx + RefJNCtx; ++I)
        {
          const int C = I < SigNCtx ? I : RefJCtx0 + (I - SigNCtx);
          for (int S = 0; S < 257; ++S)
            Sum[size_t(I) * 257 + S] = Cnt[0]->N[C][S] + Cnt[1]->N[C][S];
        }
        fwrite(Sum.data(), sizeof(u32), Sum.size(), Fd);
        fclose(Fd);
      }
    }
    SigT[1] = Seconds(ElapsedTime(&SigTimer));
    ResetTimer(&SigTimer);
    static std::unique_ptr<sig_model> Model;
    Model.reset(new sig_model());
    BuildSigModel(*Cnt[0], Scale == 1 ? nullptr : Cnt[1].get(), Scale, Model.get(), GetSigPrior());
    Idx2->SigModel = Model.get();
    SigT[2] = Seconds(ElapsedTime(&SigTimer));
    ResetTimer(&SigTimer);
    std::vector<u8> Bytes;
    EncodeSigModel12(*Model, &Bytes, GetSigPrior() ? SigPriorHash() : 0);
    char Path[1024];
    snprintf(Path, sizeof(Path), "%.*s/%s/%s/model.bin", int(Idx2->Dir.Size), Idx2->Dir.ConstPtr, Idx2->Name, Idx2->Field);
    {
      idx2_OpenMaybeExistingFile(Fp, Path, "wb");
      fwrite(Bytes.data(), 1, Bytes.size(), Fp);
    }
    SigT[3] = Seconds(ElapsedTime(&SigTimer));
    if (getenv("IDX2_PROF"))
      printf("sigprof: count %.3f sums %.3f model %.3f write %.3f\n", SigT[0], SigT[1], SigT[2], SigT[3]);
  }
  for (i8 L = 0; L <= Lc; ++L)
  {
    CodeLevel(L, Lvs[L], LDs[L]);
    Dealloc(&Lvs[L]);
  }
  return idx2_Error(idx2_err_code::NoError);
}


/* log2(V) for V >= 1, absolute error < 2e-7: exponent + 2 atanh((m - 1) / (m + 1)) / ln 2 */
static idx2_Inline f64
FastLog2(f64 V)
{
  u64 B;
  memcpy(&B, &V, 8);
  int E = int((B >> 52) & 0x7FF) - 1023;
  B = (B & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
  f64 M;
  memcpy(&M, &B, 8);
  f64 T = (M - 1) / (M + 1), T2 = T * T;
  f64 S = T * (1 + T2 * (1.0 / 3 + T2 * (1.0 / 5 + T2 * (1.0 / 7 + T2 * (1.0 / 9 + T2 * (1.0 / 11))))));
  return E + S * 2.8853900817779268;
}


/* Estimated number of bits to code the coefficients of a volume with the layout of T (global
transform): sum over the significant (weighted, quantized) coefficients of log2(|q|) + 2. Bricks are
costed in parallel and summed in a fixed order (same result for any number of threads). */
static f64
ProxyCost(const idx2_file& T, const volume& Crop)
{
  const int Axes = TransformAxes(T);
  const i8 Lc = T.NLevels - 1;
  v3i D3 = Dims(Crop);
  volume A;
  Resize(&A, D3, dtype::float64, &Mallocator());
  memcpy(A.Buffer.Data, Crop.Buffer.Data, Prod<i64>(D3) * sizeof(f64));
  for (int Ax = 0; Ax < 3; ++Ax)
    if (T.SeparableAxes & (1 << Ax))
      SeparableLift(true, &A, Ax, T.SeparablePasses);
  const f64 InvDelta = ldexp(1.0, -T.MinBitPlane);
  const int NT = GetLiftThreads();
  f64 Cost = 0;
  std::vector<f64> BrickCost;
  for (i8 L = 0; L <= Lc; ++L)
  {
    ForwardBrickLift(&A, D3, LevelPasses(T, L), Axes);
    const bool Coarsest = L == Lc;
    const array<subband>& Sbs = LevelSubbands(T, L);
    v3i NB3 = T.NBricks3[L];
    const f64* Src = (const f64*)A.Buffer.Data;
    const int NB = NB3.X * NB3.Y * NB3.Z;
    BrickCost.assign(NB, 0.0);
#pragma omp parallel for num_threads(NT) schedule(dynamic) if (NT > 1 && NB > 1)
    for (int Bi = 0; Bi < NB; ++Bi)
    {
      int Bx = Bi % NB3.X, By = (Bi / NB3.X) % NB3.Y, Bz = Bi / (NB3.X * NB3.Y);
      v3i Origin3 = v3i(Bx, By, Bz) * T.BrickDims3;
      v3i Valid3 = Min(T.BrickDims3, D3 - Origin3);
      if (!(Valid3.X > 0 && Valid3.Y > 0 && Valid3.Z > 0))
        continue;
      f64 Wbuf[3][256];
      f64* W3[3] = { Wbuf[0], Wbuf[1], Wbuf[2] };
      f64 C = 0;
      idx2_For (i8, Sb, 0, (i8)Size(Sbs))
      {
        if (Sb == 0 && !Coarsest)
          continue;
        const subband& S = Sbs[Sb];
        SubbandAxisWeightsGlobal(L, S, T.BrickDims3, Origin3, D3, W3, T.SeparableAxes, T.SeparablePasses);
        v3i V3 = SubbandValidDims(S.Grid, Valid3);
        v3i F3 = From(S.Grid) + Origin3, St3 = Strd(S.Grid);
        for (int Z = 0; Z < V3.Z; ++Z)
          for (int Y = 0; Y < V3.Y; ++Y)
          {
            const f64* Row = Src + (i64(F3.Z + Z * St3.Z) * D3.Y + (F3.Y + Y * St3.Y)) * D3.X + F3.X;
            f64 Wzy = W3[2][Z] * W3[1][Y] * InvDelta;
            for (int X = 0; X < V3.X; ++X)
            {
              f64 V = fabs(Row[X * St3.X]) * W3[0][X] * Wzy;
              if (V >= 1)
                C += FastLog2(V) + 2;
            }
          }
      }
      BrickCost[Bi] = C;
    }
    for (int Bi = 0; Bi < NB; ++Bi)
      Cost += BrickCost[Bi];
    if (!Coarsest)
    {
      v3i N3 = NextLevelDims(T, D3);
      volume B;
      Resize(&B, N3, dtype::float64, &Mallocator());
      ExtractLowPass(T, A, &B);
      Dealloc(&A);
      A = B;
      D3 = N3;
    }
  }
  Dealloc(&A);
  return Cost;
}


/* (automatic mode) Decide whether to use the separable axes proposed by Finalize: both layouts are tried on a
central crop of the data (whole extent along the candidate axes) and the one with the smaller estimated cost is
kept. Idx2 is finalized again if the layout changes. */
error<idx2_err_code>
ChooseSeparableAxes(idx2_file* Idx2, const params& P, brick_copier& Copier)
{
  const int Cand = Idx2->SeparableAxes;
  if (P.SeparableAxes >= 0 || Cand == 0)
    return idx2_Error(idx2_err_code::NoError);
  v3i From3(0), Dims3 = Idx2->Dims3;
  for (int A = 0; A < 3; ++A)
  {
    if (Cand & (1 << A))
      continue;
    int Sz = Min(Idx2->Dims3[A], Max(128, Idx2->BrickDims3[A]));
    From3[A] = (Idx2->Dims3[A] - Sz) / 2;
    Dims3[A] = Sz;
  }
  extent Ext(From3, Dims3);
  volume C;
  Resize(&C, Dims3, dtype::float64, &Mallocator());
  v2d Range = Copier.Copy(Ext, extent(Dims3), &C);
  /* the layout is judged at a fixed, mid-range quantization step (2^-14 of the value range), so that
  the choice does not depend on the tolerance (the cost proxy is unreliable at coarse steps) */
  int EstBitPlane = Idx2->MinBitPlane;
  if (Range.Max > Range.Min)
    EstBitPlane = Exponent(ldexp(Range.Max - Range.Min, -14)) - 1;
  f64 Cost[2] = { 0, 0 };
  for (int I = 0; I < 2; ++I)
  {
    idx2_file T;
    SetDimensions(&T, Dims3);
    SetDataType(&T, Idx2->DType);
    SetBrickSize(&T, Idx2->BrickDims3);
    SetTolerance(&T, Idx2->Tolerance);
    SetNumLevels(&T, 0);
    T.MinBitPlane = EstBitPlane;
    params Pt = P;
    Pt.SeparableAxes = I == 0 ? 0 : Cand;
    Pt.NLevels = 0;
    auto Ok = Finalize(&T, &Pt);
    if (Ok.Code != idx2_err_code::NoError)
    {
      Dealloc(&T);
      Dealloc(&C);
      return idx2_Error(idx2_err_code::NoError); // keep the proposal
    }
    Cost[I] = ProxyCost(T, C);
    Dealloc(&T);
  }
  Dealloc(&C);
  if (getenv("IDX2_PROF"))
    printf("separable axes %d: estimated cost %.0f (dyadic) vs %.0f (separable)\n", Cand, Cost[0], Cost[1]);
  if (Cost[1] < Cost[0])
    return idx2_Error(idx2_err_code::NoError);
  /* the dyadic layout is better: finalize again without separable axes */
  params Pd = P;
  Pd.SeparableAxes = 0;
  Idx2->SeparableAxes = 0;
  Idx2->SeparablePasses = 0;
  Idx2->NLevels = i8(P.NLevels);
  return Finalize(Idx2, &Pd);
}



f64 TotalTime_ = 0; // TODO: move to somewhere


/*
By default, copy data from a volume to a local buffer.
Can be extended polymorphically to provide other ways of copying.
*/
brick_copier::brick_copier(const volume* InputVolume)
{
  Volume = InputVolume;
}


v2d
brick_copier::Copy(const extent& ExtentGlobal, const extent& ExtentLocal, volume* Out)
{
  v2d MinMax;
  if (Volume->Type == dtype::float32 && Out->Type == dtype::float32)
    MinMax = (CopyExtentExtentMinMaxRows<f32, f32>(ExtentGlobal, *Volume, ExtentLocal, Out, Offset));
  else if (Volume->Type == dtype::float32)
    MinMax = (CopyExtentExtentMinMaxRows<f32, f64>(ExtentGlobal, *Volume, ExtentLocal, Out, Offset));
  else if (Volume->Type == dtype::float64 && Out->Type == dtype::float32)
    MinMax = (CopyExtentExtentMinMaxRows<f64, f32>(ExtentGlobal, *Volume, ExtentLocal, Out, Offset));
  else if (Volume->Type == dtype::float64)
    MinMax = (CopyExtentExtentMinMaxRows<f64, f64>(ExtentGlobal, *Volume, ExtentLocal, Out, Offset));

  return MinMax;
}


error<idx2_err_code>
Encode(idx2_file* Idx2, const params& P, brick_copier& Copier)
{
  idx2_RAII(encode_data, E, Init(&E));
  SetLiftThreads(P.NThreads);
  {
    prof_scope Ps(&ProfChoose_);
    idx2_PropagateIfError(ChooseSeparableAxes(Idx2, P, Copier));
  }
  idx2_PropagateIfError(EncodeLevels(Idx2, P, Copier, &E));

  /* dump the bit streams to files */
  timer Timer;
  StartTimer(&Timer);
  {
    prof_scope Ps(&ProfFlush_);
    idx2_PropagateIfError(FlushChunks(*Idx2, &E));
    idx2_PropagateIfError(FlushChunkExponents(*Idx2, &E));
  }
  TotalTime_ += Seconds(ElapsedTime(&Timer));
  if (getenv("IDX2_PROF"))
    printf("prof: choose %.3f gather %.3f copy %.3f tform %.3f parent %.3f blocks %.3f meta %.3f flush %.3f sig %.3f\n",
           ProfChoose_, ProfGather_, ProfCopy_, ProfTform_, ProfParent_, ProfBlocks_, ProfMeta_, ProfFlush_, ProfSig_);

  cstr MetaFileName = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
  WriteMetaFile(*Idx2, P, MetaFileName);
  printf("num channels            = %" PRIi64 "\n", Size(E.Channels));
  printf("num sub channels        = %" PRIi64 "\n", Size(E.SubChannels));
  MetaFileName = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
  PrintStats(MetaFileName);
  printf("total time              = %f seconds\n", TotalTime_);
  //  _ASSERTE( _CrtCheckMemory( ) );
  return idx2_Error(idx2_err_code::NoError);
}


std::vector<v3i>
V12LevelBricks(const idx2_file& Idx2, i8 L)
{
  std::vector<v3i> Bricks;
  v3i NB3 = Idx2.NBricks3[L];
  idx2_BrickTraverse(
    Bricks.push_back(Top.BrickFrom3);
    ,
    128,
    Idx2.BricksOrder[L],
    v3i(0),
    NB3,
    extent(NB3),
    extent(NB3));
  return Bricks;
}


void
V12Sample(const idx2_file& Idx2, std::vector<std::vector<u8>>* Flags, int* Shift)
{ /* EncodeLevels' rule: 1 / 16 of the bricks of each level (IDX2_SIG_SAMPLE), at most SampleCap sampled bricks
  (IDX2_SIG_SAMPLE_CAP), a tiny level at least one brick; the halves by another hash of the linear index */
  const i8 Lc = Idx2.NLevels - 1;
  int SampleShift = 4;
  if (cstr Env = getenv("IDX2_SIG_SAMPLE"))
    SampleShift = Max(0, atoi(Env));
  i64 SampleCap = 4096;
  if (cstr Env = getenv("IDX2_SIG_SAMPLE_CAP"))
    SampleCap = atoll(Env);
  std::vector<std::vector<v3i>> Lists(Lc + 1);
  i64 NBricksAll = 0;
  for (i8 L = 0; L <= Lc; ++L)
  {
    Lists[L] = V12LevelBricks(Idx2, L);
    NBricksAll += i64(Lists[L].size());
  }
  if (SampleShift > 0 && SampleCap > 0)
    while (SampleShift < 40 && (NBricksAll >> SampleShift) > SampleCap)
      ++SampleShift;
  Flags->assign(size_t(Lc + 1), std::vector<u8>());
  for (i8 L = 0; L <= Lc; ++L)
  {
    std::vector<u8>& F = (*Flags)[L];
    F.assign(Lists[L].size(), 0);
    bool Any = false;
    for (size_t I = 0; I < Lists[L].size(); ++I)
    {
      const u64 Lin = GetLinearBrick(Idx2, L, Lists[L][I]);
      if (SampleShift == 0 || ((Lin * 0x9E3779B97F4A7C15ull) >> (64 - SampleShift)) == 0)
      {
        F[I] = u8(1 + int((Lin * 0xD6E8FEB86659FD93ull) >> 63));
        Any = true;
      }
    }
    if (!Any && !F.empty())
    { // a tiny level: the middle one of the rest (EncodeLevels: Rest[Rest.size() / 2])
      const size_t M = F.size() / 2;
      const u64 Lin = GetLinearBrick(Idx2, L, Lists[L][M]);
      F[M] = u8(1 + int((Lin * 0xD6E8FEB86659FD93ull) >> 63));
    }
  }
  *Shift = SampleShift;
}


error<idx2_err_code>
EncodeV12Records(idx2_file* Idx2, const params& P, const std::vector<std::vector<u8>>& Records,
                 const std::vector<u8>& ModelBytes)
{
  idx2_RAII(encode_data, E, Init(&E));
  {
    char Path[1024];
    snprintf(Path, sizeof(Path), "%.*s/%s/%s/model.bin", int(Idx2->Dir.Size), Idx2->Dir.ConstPtr, Idx2->Name, Idx2->Field);
    idx2_OpenMaybeExistingFile(Fp, Path, "wb");
    fwrite(ModelBytes.data(), 1, ModelBytes.size(), Fp);
  }
  for (const std::vector<u8>& R : Records)
    Replay(Idx2, &E, R.data(), i64(R.size()));
  idx2_PropagateIfError(FlushChunks(*Idx2, &E));
  idx2_PropagateIfError(FlushChunkExponents(*Idx2, &E));
  cstr MetaFileName = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
  WriteMetaFile(*Idx2, P, MetaFileName);
  return idx2_Error(idx2_err_code::NoError);
}


void
Init(encode_data* E)
{
  Init(&E->Channels, 10);
  Init(&E->SubChannels, 5);
  Init(&E->ChunkMeta, 8);
  Init(&E->ChunkExponents, 5);
  InitWrite(&E->CompressedChunkAddresses, 16384);
  InitWrite(&E->ChunkStream, 16384);
  InitWrite(&E->ChunkExpStream, 32768);
}


void
Dealloc(encode_data* E)
{
  idx2_ForEach (ChannelIt, E->Channels)
    Dealloc(ChannelIt.Val);
  Dealloc(&E->Channels);
  idx2_ForEach (SubChannelIt, E->SubChannels)
    Dealloc(SubChannelIt.Val);
  Dealloc(&E->SubChannels);
  Dealloc(&E->SortedChannels);
  Dealloc(&E->SortedSubChannels);
  idx2_ForEach (ChunkMetaIt, E->ChunkMeta)
    Dealloc(ChunkMetaIt.Val);
  idx2_ForEach (ChunkExpIt, E->ChunkExponents)
    Dealloc(ChunkExpIt.Val);
  Dealloc(&E->ChunkMeta);
  Dealloc(&E->CompressedChunkAddresses);
  Dealloc(&E->ChunkStream);
  Dealloc(&E->ChunkExpStream);
}


void
Init(channel* C)
{
  InitWrite(&C->BrickStream, 16384);
}


void
Dealloc(channel* C)
{
  Dealloc(&C->BrickStream);
  Dealloc(&C->Ready);
  Dealloc(&C->BrickIdx);
  Dealloc(&C->BrickBits);
}


void
Init(sub_channel* Sc)
{
  InitWrite(&Sc->BrickExpStream, 8192);
}


void
Dealloc(sub_channel* Sc)
{
  Dealloc(&Sc->BrickExpStream);
}


void
Dealloc(chunk_meta_info* Cm)
{
  Dealloc(&Cm->Addrs);
  Dealloc(&Cm->Sizes);
}

void
Dealloc(chunk_exp_info* Ce)
{
  Dealloc(&Ce->Addrs);
  Dealloc(&Ce->ExpSizes);
  Dealloc(&Ce->FileExpBuffer);
}


} // namespace idx2


