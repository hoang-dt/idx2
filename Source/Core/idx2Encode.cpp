#include <atomic>
#include "idx2Encode.h"
#include "FileSystem.h"
#include "Function.h"
#include "InputOutput.h"
#include "Statistics.h"
#include "Timer.h"
#include "VarInt.h"
#include "Zfp.h"
#include "idx2BrickCoder.h"
#include "idx2Common.h"
#include "idx2Container12.h"
#include "idx2Lookup.h"
#include "idx2SparseBricks.h"
#include "idx2Write.h"
#include "sexpr.h"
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
static thread_local f64 ProfChoose_ = 0, ProfGather_ = 0, ProfCopy_ = 0, ProfExtrap_ = 0, ProfTform_ = 0, ProfBlocks_ = 0, ProfExps_ = 0, ProfMeta_ = 0, ProfParent_ = 0, ProfFlush_ = 0;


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


static void
EncodeBrickSubbandExponents(idx2_file* Idx2,
                            encode_data* E,
                            const v3i& NBlocks3,
                            const u64 Brick)
{

  /* query the right sub channel for the block exponents */
  const u64 SubChanKey = GetAddress(0, 0, E->Level, E->Subband, ExponentBitPlane_);
  auto ScIt = Lookup(E->SubChannels, SubChanKey);
  if (!ScIt)
  {
    sub_channel SubChan;
    Init(&SubChan);
    Insert(&ScIt, SubChanKey, SubChan);
  }
  idx2_Assert(ScIt);
  sub_channel* Sc = ScIt.Val;

  /* write the last chunk exponents if this is the first brick of the new chunk */
  bool NewChunk = Brick >= (Sc->LastChunk + 1) * Idx2->BricksPerChunk[E->Level];
  if (NewChunk)
  {
    WriteChunkExponents(*Idx2, E, Sc, E->Level, E->Subband);
    Sc->LastChunk = Brick >> Log2Ceil(Idx2->BricksPerChunk[E->Level]);
  }
  /* write the min exponent */
  GrowToAccomodate(&Sc->BlockExpStream, 2 * Size(E->SubbandExps));
  idx2_For (int, I, 0, Size(E->SubbandExps))
  {
    i16 S = E->SubbandExps[I] + (SizeOf(Idx2->DType) > 4 ? traits<f64>::ExpBias : traits<f32>::ExpBias);
    // we use 16 bits for f64 exponents (instead of 11) so that zstd compression works later
    Write(&Sc->BlockExpStream, S, SizeOf(Idx2->DType) > 4 ? 16 : traits<f32>::ExpBits);
  }
  /* write brick exponent size */
  GrowToAccomodate(&Sc->BrickExpStream, Size(Sc->BlockExpStream));
  WriteStream(&Sc->BrickExpStream, &Sc->BlockExpStream);
  //BlockEMaxStat.Add((f64)Size(Sc->BlockEMaxesStream));
  Rewind(&Sc->BlockExpStream);
  Sc->LastBrick = Brick;
}


static void
EncodeBrickSubbandMetadata(idx2_file* Idx2,
                           encode_data* E,
                           const v3i& NBlocks3,
                           const v3i& SbDims3,
                           const u64 Brick,
                           const u32 LastBlock)
{
  /* pass 2: encode the brick meta info */
  idx2_InclusiveFor (u32, Block, 0, LastBlock)
  {
    v3i Z3(DecodeMorton3(Block));
    idx2_NextMorton(Block, Z3, NBlocks3);
    v3i D3 = Z3 * Idx2->BlockDims3;
    v3i BlockDims3 = Min(Idx2->BlockDims3, SbDims3 - D3);
    bool CodedInNextLevel =
      E->Subband == 0 && E->Level + 1 < Idx2->NLevels && BlockDims3 == Idx2->BlockDims3;
    if (CodedInNextLevel)
      continue;
    /* done at most once per brick, by the last significant block */
    idx2_For (int, I, 0, Size(E->LastSigBlock))
    {
      i16 BpKey = E->LastSigBlock[I].BitPlane;
      if (Block != E->LastSigBlock[I].Block)
        continue;

      u32 ChannelKey = GetChannelKey(BpKey, E->Level, E->Subband);
      auto ChannelIt = Lookup(E->Channels, ChannelKey);
      idx2_Assert(ChannelIt);
      channel* C = ChannelIt.Val;
      /* write brick delta */
      if (C->NBricks == 0)
      { // start of a chunk
        GrowToAccomodate(&C->BrickDeltasStream, 8);
        WriteVarByte(&C->BrickDeltasStream, Brick);
      }
      else
      {
        GrowToAccomodate(&C->BrickDeltasStream, (Brick - C->LastBrick - 1 + 8) / 8);
        WriteUnary(&C->BrickDeltasStream, u32(Brick - C->LastBrick - 1));
      }
      /* write brick size */
      i64 BrickSize = Size(C->BlockStream);
      GrowToAccomodate(&C->BrickSizeStream, 4);
      WriteVarByte(&C->BrickSizeStream, BrickSize);
      /* write brick data */
      GrowToAccomodate(&C->BrickStream, BrickSize);
      WriteStream(&C->BrickStream, &C->BlockStream);
      //BlockStat.Add((f64)Size(C->BlockStream));
      Rewind(&C->BlockStream);
      ++C->NBricks;
      C->LastBrick = Brick;
    } // end bit plane loop
  }   // end zfp block loop
}


static void
EncodeSubbandBlocks(idx2_file* Idx2,
                    encode_data* E,
                    const grid& SbGrid,
                    const v3i& SbDims3,
                    const v3i& NBlocks3,
                    const u64 Brick,
                    const u32 LastBlock,
                    volume* BrickVol)
{
  const i8 NBitPlanes = idx2_BitSizeOf(u64);
  Clear(&E->LastSigBlock);
  Reserve(&E->LastSigBlock, NBitPlanes);
  Clear(&E->SubbandExps);
  Reserve(&E->SubbandExps, Prod(NBlocks3));

  /* pass 1: compress the blocks */
  idx2_InclusiveFor (u32, Block, 0, LastBlock)
  { // zfp block loop
    v3i Z3(DecodeMorton3(Block));
    idx2_NextMorton(Block, Z3, NBlocks3);
    v3i D3 = Z3 * Idx2->BlockDims3;
    v3i BlockDims3 = Min(Idx2->BlockDims3, SbDims3 - D3);
    const i8 NDims = (i8)NumDims(BlockDims3);
    const int NVals = 1 << (2 * NDims);
    const i8 Prec = NBitPlanes - 1 - NDims;
    f64 BlockFloats[4 * 4 * 4];
    buffer_t BufFloats(BlockFloats, NVals);
    buffer_t BufInts((i64*)BlockFloats, NVals);
    u64 BlockUInts[4 * 4 * 4];
    buffer_t BufUInts(BlockUInts, NVals);
    bool CodedInNextLevel =
      E->Subband == 0 && E->Level + 1 < Idx2->NLevels && BlockDims3 == Idx2->BlockDims3;
    if (CodedInNextLevel)
      continue;

    /* copy the samples to the local buffer and zfp transform them */
    v3i S3;
    int J = 0;
    v3i From3 = From(SbGrid), Strd3 = Strd(SbGrid);
    idx2_BeginFor3 (S3, v3i(0), BlockDims3, v3i(1))
    { // sample loop
      idx2_Assert(D3 + S3 < SbDims3);
      BlockFloats[J++] = BrickVol->At<f64>(From3, Strd3, D3 + S3);
    }
    idx2_EndFor3; // end sample loop
    /* zfp transform and shuffle */
    const i16 EMax = SizeOf(Idx2->DType) > 4 ? (i16)QuantizeF64(Prec, BufFloats, &BufInts)
                                             : (i16)QuantizeF32(Prec, BufFloats, &BufInts);
    PushBack(&E->SubbandExps, EMax);
    ForwardZfp((i64*)BlockFloats, NDims);
    ForwardShuffle((i64*)BlockFloats, BlockUInts, NDims);

    /* zfp encode */
    i8 N = 0; // number of significant coefficients in the block so far
    i8 EndBitPlane = Min(i8(BitSizeOf(Idx2->DType)), NBitPlanes);
    int Bpc = Idx2->BitPlanesPerChunk;
    idx2_InclusiveForBackward (i8, Bp, NBitPlanes - 1, NBitPlanes - EndBitPlane)
    { // bit plane loop
      i16 RealBp = Bp + EMax;
      i16 BpKey = (RealBp + BitPlaneKeyBias_) / Bpc; // make it so that the BpKey is positive
      bool TooHighPrecision = NBitPlanes - 6 > RealBp - Exponent(Idx2->Tolerance) + 1;
      if (TooHighPrecision)
      {
        if ((RealBp + BitPlaneKeyBias_) % Bpc == 0) // make sure we encode full "block" of BpKey
          break;
      }

      u32 ChannelKey = GetChannelKey(BpKey, E->Level, E->Subband);
      auto ChannelIt = Lookup(E->Channels, ChannelKey);
      if (!ChannelIt)
      {
        channel Channel;
        Init(&Channel);
        Insert(&ChannelIt, ChannelKey, Channel);
      }
      idx2_Assert(ChannelIt);
      channel* C = ChannelIt.Val;

      /* record the last significant block on this bit plane */
      // u32 BlockDelta = Block;
      int I = 0;
      for (; I < Size(E->LastSigBlock); ++I)
      {
        if (E->LastSigBlock[I].BitPlane == BpKey)
        {
          idx2_Assert(Block > E->LastSigBlock[I].Block);
          // BlockDelta = Block - E->BlockSigs[I].Block - 1;
          E->LastSigBlock[I].Block = Block;
          break;
        }
      }

      /* write chunk if this brick is after the last chunk */
      // first block that becomes significant on this bit plane
      // TODO: need to think about the logic of LastSigBlock in conjunction with BpKey
      bool FirstSigBlock = (I == Size(E->LastSigBlock));
      bool BrickNotEmpty = Size(C->BrickStream) > 0;
      bool NewChunk = Brick >= (C->LastChunk + 1) * Idx2->BricksPerChunk[E->Level];
      if (FirstSigBlock)
      {
        if (NewChunk)
        {
          if (BrickNotEmpty)
            WriteChunk(*Idx2, E, C, E->Level, E->Subband, BpKey);
          C->NBricks = 0;
          C->LastChunk = Brick >> Log2Ceil(Idx2->BricksPerChunk[E->Level]);
        }
        PushBack(&E->LastSigBlock, block_sig{ Block, BpKey });
      }

      /* encode the block */
      GrowIfTooFull(&C->BlockStream);
      Encode(BlockUInts, NVals, Bp, N, &C->BlockStream);
    } // end bit plane loop
  } // end zfp block loop
}


  // TODO: return an error code
static void
EncodeSubband(idx2_file* Idx2, encode_data* E, const grid& SbGrid, volume* BrickVol)
{
  const u64 Brick = E->Brick[E->Level];
  const v3i SbDims3 = Dims(SbGrid);
  const v3i NBlocks3 = (SbDims3 + Idx2->BlockDims3 - 1) / Idx2->BlockDims3;
  const u32 LastBlock = EncodeMorton3(v3<u32>(NBlocks3 - 1));

  { prof_scope Ps(&ProfBlocks_); EncodeSubbandBlocks(Idx2, E, SbGrid, SbDims3, NBlocks3, Brick, LastBlock, BrickVol); }
  { prof_scope Ps(&ProfExps_); EncodeBrickSubbandExponents(Idx2, E, NBlocks3, Brick); }
  { prof_scope Ps(&ProfMeta_); EncodeBrickSubbandMetadata(Idx2, E, NBlocks3, SbDims3, Brick, LastBlock); }

}


static void
EncodeBrick(idx2_file* Idx2, const params& P, encode_data* E, bool IncrementLevel = false)
{
  idx2_Assert(Idx2->NLevels <= idx2_file::MaxLevels);

  i8 Level = E->Level += IncrementLevel;

  u64 Brick = E->Brick[Level];
  //printf(
  //  "level %d brick " idx2_PrStrV3i " %" PRIu64 "\n", Iter, idx2_PrV3i(E->Bricks3[Iter]), Brick);
  auto BIt = Lookup(E->BrickPool, GetBrickKey(Level, Brick));
  idx2_Assert(BIt);
  volume& BVol = BIt.Val->Vol;
  idx2_Assert(BVol.Buffer);

  // TODO: we do not need to pre-extrapolate, instead just compute and store the extrapolated values
  { prof_scope Ps(&ProfExtrap_); ExtrapolateCdf53(Dims(BIt.Val->ExtentLocal), Idx2->TransformOrder, &BVol); }

  /* do wavelet transform */
  bool CoarsestLevel = Level + 1 == Idx2->NLevels; // only normalize
  { prof_scope Ps(&ProfTform_); ForwardCdf53(Idx2->BrickDimsExt3, E->Level, Idx2->Subbands, Idx2->TransformDetails, &BVol, CoarsestLevel); }

  /* recursively encode the brick, one subband at a time */
  idx2_For (i8, Sb, 0, Size(Idx2->Subbands))
  { // subband loop
    const subband& S = Idx2->Subbands[Sb];
    v3i SbDimsNonExt3 = idx2_NonExtDims(Dims(S.Grid));
    i8 NextLevel = Level + 1;
    if (Sb == 0 && NextLevel < Idx2->NLevels)
    { // need to encode the parent brick
      /* find the parent brick and create it if not found */
      v3i Brick3 = E->Bricks3[Level];
      v3i PBrick3 = (E->Bricks3[NextLevel] = Brick3 / Idx2->GroupBrick3);
      u64 PBrick = (E->Brick[NextLevel] = GetLinearBrick(*Idx2, NextLevel, PBrick3));
      u64 PKey = GetBrickKey(NextLevel, PBrick);
      auto PbIt = Lookup(E->BrickPool, PKey);
      if (!PbIt)
      { // instantiate the parent brick in the hash table
        brick_volume PBrickVol;
        Resize(&PBrickVol.Vol, Idx2->BrickDimsExt3, dtype::float64, E->Alloc);
        Fill(idx2_Range(f64, PBrickVol.Vol), 0.0);
        v3i From3 = (Brick3 / Idx2->GroupBrick3) * Idx2->GroupBrick3;
        v3i NChildren3 =
          Dims(Crop(extent(From3, Idx2->GroupBrick3), extent(Idx2->NBricks3[Level])));
        PBrickVol.NChildrenMax = (i8)Prod(NChildren3);
        PBrickVol.ExtentLocal = extent(NChildren3 * SbDimsNonExt3);
        Insert(&PbIt, PKey, PBrickVol);
      }
      /* copy data to the parent brick and (optionally) encode it */
      v3i LocalBrickPos3 = Brick3 % Idx2->GroupBrick3;
      grid SbGridNonExt = S.Grid;
      SetDims(&SbGridNonExt, SbDimsNonExt3);
      extent ToGrid(LocalBrickPos3 * SbDimsNonExt3, SbDimsNonExt3);
      { prof_scope Ps(&ProfParent_); CopyGridExtent<f64, f64>(SbGridNonExt, BVol, ToGrid, &PbIt.Val->Vol); }
      //      Copy(SbGridNonExt, BVol, ToGrid, &PbIt.Val->Vol);
      bool LastChild = ++PbIt.Val->NChildrenDecoded == PbIt.Val->NChildrenMax;
      if (LastChild)
        EncodeBrick(Idx2, P, E, true);
    } // end Sb == 0 && NextIteration < Idx2->NLevels
    E->Subband = Sb;
    EncodeSubband(Idx2, E, S.Grid, &BVol);
  } // end subband loop
  Dealloc(&BVol);
  Delete(&E->BrickPool, GetBrickKey(Level, Brick));
  E->Level -= IncrementLevel;
}


/* ------------------------------------------------------------------------------------------------
Format v1.1 (see idx2BrickCoder.h)
------------------------------------------------------------------------------------------------ */

struct brick_coder_ws_holder
{
  brick_coder_ws Ws;
  ~brick_coder_ws_holder() { Dealloc(&Ws); }
};
static thread_local brick_coder_ws_holder EncWs_;
/* IDX2_GATHER_RASTER=0: gather each subband in tree order (reads at scattered positions) */
static bool GatherRaster_ = !(getenv("IDX2_GATHER_RASTER") && atoi(getenv("IDX2_GATHER_RASTER")) == 0);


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
    if (Size(C->BrickStream) > 0 || (IsV12(*Idx2) && C->NBricks > 0))
      WriteChunk(*Idx2, E, C, Level, Subband, BpKey);
    C->NBricks = 0;
    C->LastChunk = Brick >> Log2Ceil(Idx2->BricksPerChunk[Level]);
  }
  if (IsV12(*Idx2))
  { // (v1.2) the brick's index in the chunk (implied by the exponents) and its bits, bit-packed
    GrowToAccomodate(&C->BrickStream, Bytes + 16);
    AppendBits(&C->BrickStream, Data, Bits);
    PushBack(&C->BrickIdx, u32(E->CurBrickInChunk));
    PushBack(&C->BrickBits, u64(Bits));
    ++C->NBricks;
    C->LastBrick = Brick;
    return;
  }
  /* brick delta */
  if (C->NBricks == 0)
  {
    GrowToAccomodate(&C->BrickDeltasStream, 16);
    WriteVarByte(&C->BrickDeltasStream, Brick);
  }
  else
  {
    GrowToAccomodate(&C->BrickDeltasStream, (Brick - C->LastBrick - 1 + 8) / 8 + 8);
    WriteUnary(&C->BrickDeltasStream, u32(Brick - C->LastBrick - 1));
  }
  /* brick size */
  GrowToAccomodate(&C->BrickSizeStream, 16);
  WriteVarByte(&C->BrickSizeStream, u64(Bytes));
  /* brick data */
  GrowToAccomodate(&C->BrickStream, Bytes + 8);
  WriteBuffer(&C->BrickStream, buffer((byte*)Data, Bytes));
  ++C->NBricks;
  C->LastBrick = Brick;
}


/* Write the (single) exponent of a brick subband to the exponent sub channel */
static void
WriteBrickSubbandExponentV11(idx2_file* Idx2, encode_data* E, u64 Brick, u16 Val)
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


/* Code one subband of a brick. BVol holds the coefficients; the brick starts at Origin3 in BVol
(v3i(0) for the brick-local transform). With the global transform, LevelDims3 are the dims of the
level array (used for the boundary-aware weights). */
static void
EncodeSubbandV11(idx2_file* Idx2, encode_data* E, const subband& S, i8 Sb, const volume& BVol,
                 const v3i& Valid3, const v3i& Origin3 = v3i(0), const v3i* LevelDims3 = nullptr,
                 const v3i* GlobalOrigin3 = nullptr)
{
  brick_coder_ws* Ws = &EncWs_.Ws;
  const u64 Brick = E->Brick[E->Level];
  grid G = S.Grid;
  SetFrom(&G, From(S.Grid) + Origin3);
  v3i D3 = Dims(G);
  v3i SbValid3 = SubbandValidDims(S.Grid, Valid3);
  const subband_tree* T = GetSubbandTree(D3);
  f64 Wbuf[3][256];
  f64* W3[3] = { Wbuf[0], Wbuf[1], Wbuf[2] };
  if (LevelDims3)
    SubbandAxisWeightsGlobal(wavelet_kind(Idx2->WaveletKind), E->Level, S, Idx2->BrickDims3,
                             GlobalOrigin3 ? *GlobalOrigin3 : Origin3, *LevelDims3, W3,
                             Idx2->SeparableAxes, Idx2->SeparablePasses);
  else
    SubbandAxisWeights(wavelet_kind(Idx2->WaveletKind), E->Level, S, Idx2->BrickDims3, Valid3, W3);

  /* gather the coefficients in tree order */
  {
    prof_scope Ps(&ProfGather_);
    Resize(&Ws->Vals, T->NLeaves);
    f64* Vals = Begin(Ws->Vals);
    v3i N3 = Dims(BVol);
    v3i F3 = From(G), S3 = Strd(G);
    i64 Sx = S3.X, Sy = i64(S3.Y) * N3.X, Sz = i64(S3.Z) * N3.X * N3.Y;
    i64 Base = F3.X + i64(F3.Y) * N3.X + i64(F3.Z) * N3.X * N3.Y;
    bool Full = SbValid3 == D3;
    int PktAxes = PacketAxes(S, D3);
    /* BVol: a brick copy (f64) or, with the global transform, the level array itself (f32 or f64) */
    auto Gather = [&](const auto* Src) {
      if (PktAxes)
      {
        Resize(&Ws->Raster, T->NLeaves);
        f64* R = Begin(Ws->Raster);
        memset(R, 0, sizeof(f64) * T->NLeaves);
        for (int Z = 0; Z < SbValid3.Z; ++Z)
          for (int Y = 0; Y < SbValid3.Y; ++Y)
            for (int X = 0; X < SbValid3.X; ++X)
              R[X + i64(Y) * D3.X + i64(Z) * D3.X * D3.Y] =
                (W3[0][X] * W3[1][Y] * W3[2][Z]) * f64(Src[Base + X * Sx + Y * Sy + Z * Sz]);
        PacketTransform(true, wavelet_kind(Idx2->WaveletKind), R, D3, SbValid3, PktAxes);
        for (int I = 0; I < T->NLeaves; ++I)
          Vals[I] = R[T->LeafOffset[I]];
      }
      else if (GatherRaster_)
      { /* source in raster order (rows), written to tree order through the inverse table (Vals fits in L1:
        cheaper than reading the source at the tree's scattered positions); same products, same order */
        if (!Full)
          memset(Vals, 0, sizeof(f64) * T->NLeaves);
        const u32* Inv = Begin(T->RasterLeaf);
        for (int Z = 0; Z < SbValid3.Z; ++Z)
        {
          const f64 Wz = W3[2][Z];
          for (int Y = 0; Y < SbValid3.Y; ++Y)
          {
            const f64 Wy = W3[1][Y];
            const auto* Row = Src + Base + Y * Sy + Z * Sz;
            const u32* InvRow = Inv + (i64(Z) * D3.Y + Y) * D3.X;
            for (int X = 0; X < SbValid3.X; ++X)
              Vals[InvRow[X]] = (W3[0][X] * Wy * Wz) * f64(Row[X * Sx]);
          }
        }
      }
      else
      {
        for (int I = 0; I < T->NLeaves; ++I)
        {
          u32 Pos = T->LeafPos[I];
          int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
          if (Full || (X < SbValid3.X && Y < SbValid3.Y && Z < SbValid3.Z))
            Vals[I] = (W3[0][X] * W3[1][Y] * W3[2][Z]) * f64(Src[Base + X * Sx + Y * Sy + Z * Sz]);
          else
            Vals[I] = 0;
        }
      }
    };
    if (BVol.Type == dtype::float32)
      Gather((const f32*)BVol.Buffer.Data);
    else
      Gather((const f64*)BVol.Buffer.Data);
  }

  subband_code Code;
  {
    prof_scope Ps(&ProfBlocks_);
    SetSigStatsUnit(E->Level, Brick);
    sig_coder Sc;
    Sc.Model = Idx2->SigModel;
    Sc.Counts = E->SigCounts;
    Code = EncodeSubbandTree(Ws, *T, SbValid3, Idx2->MinBitPlane, Idx2->BitPlanesPerChunk,
                             Idx2->Rounding64 / 64.0, IsV12(*Idx2) && Idx2->SigCoder > 0 ? &Sc : nullptr);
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
    if (static FILE* DumpUnits = getenv("IDX2_DUMP_UNITS") ? fopen(getenv("IDX2_DUMP_UNITS"), "w") : nullptr; DumpUnits)
    { // debug: level, subband, brick coordinates, exponent, exact coded bits
      i64 Bits = 0;
      for (int Gr = 0; !Code.Empty && Gr < Code.NGroups; ++Gr)
        Bits += Ws->Writers[Gr].NWords * 64 + Ws->Writers[Gr].NBits;
      v3i B3 = E->Bricks3[E->Level];
      f64 MaxAbs = 0;
      for (int I = 0; I < T->NLeaves; ++I)
        MaxAbs = Max(MaxAbs, fabs(Ws->Vals[I]));
      fprintf(DumpUnits, "%d %d %d %d %d %d %lld %.9g %.9g\n", int(E->Level), int(Sb), B3.X, B3.Y, B3.Z, V, (long long)Bits,
              W3[0][0] * W3[1][0] * W3[2][0], MaxAbs);
      if (E->Level + 1 == Idx2->NLevels && B3 == v3i(0))
        fprintf(DumpUnits, "  sb %d lr %d %d %d lh %d %d %d w %.9g %.9g %.9g npc %d sep %d sp %d LD %d %d %d\n", int(Sb),
                int(S.Level3Rev.X), int(S.Level3Rev.Y), int(S.Level3Rev.Z), int(S.LowHigh3.X), int(S.LowHigh3.Y),
                int(S.LowHigh3.Z), W3[0][0], W3[1][0], W3[2][0], Idx2->NPassesCoarse, int(Idx2->SeparableAxes),
                Idx2->SeparablePasses, LevelDims3 ? LevelDims3->X : -1, LevelDims3 ? LevelDims3->Y : -1,
                LevelDims3 ? LevelDims3->Z : -1);
    }
    if (static FILE* DumpStreams = getenv("IDX2_DUMP_STREAMS") ? fopen(getenv("IDX2_DUMP_STREAMS"), "w") : nullptr; DumpStreams)
    { // measurement (container study, 1 thread only): level, subband, brick, exponent, top key, bits per plane group
      fprintf(DumpStreams, "%d %d %llu %d %d", int(E->Level), int(Sb), (unsigned long long)Brick, V, int(Code.TopKey));
      for (int Gr = 0; !Code.Empty && Gr < Code.NGroups; ++Gr)
        fprintf(DumpStreams, " %lld", (long long)(Ws->Writers[Gr].NWords * 64 + Ws->Writers[Gr].NBits));
      fprintf(DumpStreams, "\n");
    }
    WriteBrickSubbandExponentV11(Idx2, E, Brick, u16(V));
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


/* Copy the (valid) low pass subband of a brick on the given level to its parent brick, creating the
parent if needed. Src points to the first coefficient, (Sx, Sy, Sz) are the strides in elements.
Returns whether this was the last child of the parent (the parent is then ready to be encoded). */
static bool
PushToParentV11(idx2_file* Idx2, encode_data* E, i8 Level, const v3i& Brick3, const v3i& SbDims3,
                const v3i& SbValid3, const f64* Src, i64 Sx, i64 Sy, i64 Sz)
{
  prof_scope Ps(&ProfParent_);
  i8 NextLevel = Level + 1;
  v3i PBrick3 = (E->Bricks3[NextLevel] = Brick3 / Idx2->GroupBrick3);
  u64 PBrick = (E->Brick[NextLevel] = GetLinearBrick(*Idx2, NextLevel, PBrick3));
  u64 PKey = GetBrickKey(NextLevel, PBrick);
  auto PbIt = Lookup(E->BrickPool, PKey);
  if (!PbIt)
  {
    brick_volume PBrickVol;
    Resize(&PBrickVol.Vol, Idx2->BrickDims3, dtype::float64, E->Alloc);
    Fill(idx2_Range(f64, PBrickVol.Vol), 0.0);
    v3i From3 = (Brick3 / Idx2->GroupBrick3) * Idx2->GroupBrick3;
    v3i NChildren3 = Dims(Crop(extent(From3, Idx2->GroupBrick3), extent(Idx2->NBricks3[Level])));
    PBrickVol.NChildrenMax = (i8)Prod(NChildren3);
    Insert(&PbIt, PKey, PBrickVol);
  }
  v3i Off3 = (Brick3 % Idx2->GroupBrick3) * SbDims3;
  f64* Dst = (f64*)PbIt.Val->Vol.Buffer.Data;
  v3i M3 = Dims(PbIt.Val->Vol);
  for (int Z = 0; Z < SbValid3.Z; ++Z)
    for (int Y = 0; Y < SbValid3.Y; ++Y)
    {
      const f64* SrcRow = Src + Z * Sz + Y * Sy;
      f64* DstRow = Dst + (Off3.Z + Z) * i64(M3.X) * M3.Y + (Off3.Y + Y) * i64(M3.X) + Off3.X;
      for (int X = 0; X < SbValid3.X; ++X)
        DstRow[X] = SrcRow[X * Sx];
    }
  return ++PbIt.Val->NChildrenDecoded == PbIt.Val->NChildrenMax;
}


static void
EncodeBrickV11(idx2_file* Idx2, const params& P, encode_data* E, bool IncrementLevel = false)
{
  idx2_Assert(Idx2->NLevels <= idx2_file::MaxLevels);
  i8 Level = E->Level += IncrementLevel;
  u64 Brick = E->Brick[Level];
  v3i Brick3 = E->Bricks3[Level];
  auto BIt = Lookup(E->BrickPool, GetBrickKey(Level, Brick));
  idx2_Assert(BIt);
  volume BVol = BIt.Val->Vol; // copy: the table may be rehashed when the parent is inserted
  idx2_Assert(BVol.Buffer);

  v3i Valid3 = BrickValidDims(*Idx2, Level, Brick3);
  bool Coarsest = Level + 1 == Idx2->NLevels;
  {
    prof_scope Ps(&ProfTform_);
    ForwardBrickLift(&BVol, Valid3, LevelPasses(*Idx2, Level), wavelet_kind(Idx2->WaveletKind));
  }

  bool ParentReady = false;
  const array<subband>& Sbs = LevelSubbands(*Idx2, Level);
  idx2_For (i8, Sb, 0, (i8)Size(Sbs))
  {
    const subband& S = Sbs[Sb];
    if (Sb == 0 && !Coarsest)
    { // the low pass subband goes to the parent brick (or is saved, on the stop level)
      v3i SbValid3 = SubbandValidDims(S.Grid, Valid3);
      v3i F3 = From(S.Grid), S3 = Strd(S.Grid), N3 = Dims(BVol);
      const f64* Src = (const f64*)BVol.Buffer.Data + (F3.Z * i64(N3.Y) + F3.Y) * N3.X + F3.X;
      i64 Sx = S3.X, Sy = i64(S3.Y) * N3.X, Sz = i64(S3.Z) * N3.X * N3.Y;
      if (Level == E->StopLevel)
      {
        Resize(E->TopLLL, Prod<i64>(SbValid3));
        f64* Dst = Begin(*E->TopLLL);
        for (int Z = 0; Z < SbValid3.Z; ++Z)
          for (int Y = 0; Y < SbValid3.Y; ++Y)
            for (int X = 0; X < SbValid3.X; ++X)
              *Dst++ = Src[Z * Sz + Y * Sy + X * Sx];
        E->TopLLLDims = SbValid3;
        continue;
      }
      ParentReady = PushToParentV11(Idx2, E, Level, Brick3, Dims(S.Grid), SbValid3, Src, Sx, Sy, Sz);
      continue;
    }
    E->Subband = Sb;
    EncodeSubbandV11(Idx2, E, S, Sb, BVol, Valid3);
  }
  Dealloc(&BVol);
  Delete(&E->BrickPool, GetBrickKey(Level, Brick));
  if (ParentReady) // the parent is encoded after all the subbands of its last child
    EncodeBrickV11(Idx2, P, E, true);
  E->Level -= IncrementLevel;
}


/* Replay the recorded brick subbands of one subtree (in the order they were encoded) */
static void
ReplayV11(idx2_file* Idx2, encode_data* E, const u8* B, i64 N)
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
    WriteBrickSubbandExponentV11(Idx2, E, Brick, V);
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


/* v1.1 parallel encoder: the bricks of a task level K are distributed to tasks; each task encodes
the subtree under its level-K brick (running the serial algorithm on its level-0 bricks) and records
its output, plus the low pass subband of its level-K brick. The main thread replays the recordings
in the serial order and encodes the levels above K itself, so that the output is identical to the
serial encoder's. */
static error<idx2_err_code>
EncodeV11Parallel(idx2_file* Idx2, const params& P, brick_copier& Copier, encode_data* E)
{
  const i8 Lc = Idx2->NLevels - 1;
  /* the coarsest level that still has enough bricks to keep the threads busy */
  i8 K = 0;
  for (i8 L = Lc; L >= 0; --L)
  {
    if (Prod<i64>(Idx2->NBricks3[L]) >= 4 * i64(P.NThreads) || L == 0)
    {
      K = L;
      break;
    }
  }
  const v3i Span3 = Pow(Idx2->GroupBrick3, K); // level-0 bricks per level-K brick (per axis)
  /* the level-K bricks, in the order the serial encoder finishes them */
  array<v3i> Tasks;
  idx2_RAII(array<v3i>, TasksRaii, (void)0, Dealloc(&Tasks));
  bool Contiguous = true; // each level-K subtree must be visited contiguously by the serial order
  {
    v3i Last3(-1);
    v3i NK3 = Idx2->NBricks3[K];
    std::vector<char> Seen(Prod<i64>(NK3), 0);
    idx2_BrickTraverse(
      v3i S3 = Top.BrickFrom3 / Span3;
      if (!(S3 == Last3))
      {
        i64 Id = S3.X + i64(S3.Y) * NK3.X + i64(S3.Z) * NK3.X * NK3.Y;
        if (Seen[Id])
          Contiguous = false;
        Seen[Id] = 1;
        PushBack(&Tasks, S3);
        Last3 = S3;
      }
      ,
      128,
      Idx2->BricksOrder[0],
      v3i(0),
      Idx2->NBricks3[0],
      extent(Idx2->NBricks3[0]),
      extent(Idx2->NBricks3[0]));
  }
  if (!Contiguous)
    return idx2_Error(idx2_err_code::NotSupportedInVersion, "brick order not hierarchical; use --threads 1\n");
  const i64 NTasks = Size(Tasks);
  std::vector<array<u8>> Records(NTasks);
  std::vector<array<f64>> LLLs(NTasks);
  std::vector<v3i> LLLDims(NTasks, v3i(0));
  std::vector<v2d> Ranges(NTasks, v2d(traits<f64>::Max, traits<f64>::Min));
  std::vector<std::future<void>> Futures(NTasks);
  BS::thread_pool Pool(P.NThreads);
  for (i64 T = 0; T < NTasks; ++T)
  {
    Futures[T] = Pool.submit([&, T]() {
      encode_data Et;
      Init(&Et, &Mallocator());
      Et.Recorder = &Records[T];
      Et.StopLevel = K;
      Et.TopLLL = &LLLs[T];
      extent Sub(Tasks[T] * Span3, Span3);
      Sub = Crop(Sub, extent(Idx2->NBricks3[0]));
      v2d Range = Ranges[T];
      idx2_BrickTraverse(
        brick_volume BVol;
        Resize(&BVol.Vol, Idx2->BrickDims3, dtype::float64, Et.Alloc);
        memset(BVol.Vol.Buffer.Data, 0, Size(BVol.Vol.Buffer));
        extent BrickExtent(Top.BrickFrom3 * Idx2->BrickDims3, Idx2->BrickDims3);
        extent BrickExtentCrop = Crop(BrickExtent, extent(Idx2->Dims3));
        BVol.ExtentLocal = Relative(BrickExtentCrop, BrickExtent);
        v2d MinMax = Copier.Copy(BrickExtentCrop, BVol.ExtentLocal, &BVol);
        Range.Min = Min(Range.Min, MinMax.Min);
        Range.Max = Max(Range.Max, MinMax.Max);
        Et.Level = 0;
        Et.Bricks3[0] = Top.BrickFrom3;
        Et.Brick[0] = GetLinearBrick(*Idx2, 0, Top.BrickFrom3);
        Insert(&Et.BrickPool, GetBrickKey(0, Et.Brick[0]), BVol);
        EncodeBrickV11(Idx2, P, &Et);
        ,
        128,
        Idx2->BricksOrder[0],
        v3i(0),
        Idx2->NBricks3[0],
        Sub,
        extent(Idx2->NBricks3[0]));
      Ranges[T] = Range;
      LLLDims[T] = Et.TopLLLDims;
      Dealloc(&Et);
    });
  }
  const v3i SbDims3 = Dims(Idx2->Subbands[0].Grid);
  for (i64 T = 0; T < NTasks; ++T)
  {
    Futures[T].get();
    ReplayV11(Idx2, E, Begin(Records[T]), Size(Records[T]));
    Dealloc(&Records[T]);
    Idx2->ValueRange.Min = Min(Idx2->ValueRange.Min, Ranges[T].Min);
    Idx2->ValueRange.Max = Max(Idx2->ValueRange.Max, Ranges[T].Max);
    if (K < Lc)
    { // hand the low pass subband of the task's brick to its parent; encode the parent when ready
      v3i D3 = LLLDims[T];
      bool Ready = PushToParentV11(Idx2, E, K, Tasks[T], SbDims3, D3, Begin(LLLs[T]), 1, D3.X, i64(D3.X) * D3.Y);
      if (Ready)
      {
        E->Level = K + 1;
        EncodeBrickV11(Idx2, P, E, false);
      }
    }
    Dealloc(&LLLs[T]);
  }
  return idx2_Error(idx2_err_code::NoError);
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


/* v1.1 with the global transform: every level is transformed as a whole (no brick boundaries inside
the volume); the bricks only partition the coefficients for coding/storage, exactly as before. */
static error<idx2_err_code>
EncodeV11Global(idx2_file* Idx2, const params& P, brick_copier& Copier, encode_data* E)
{
  const i8 Lc = Idx2->NLevels - 1;
  const wavelet_kind Kind = wavelet_kind(Idx2->WaveletKind);
  const int Axes = TransformAxes(*Idx2);
  SetLiftThreads(P.NThreads);
  v3i D3 = Idx2->Dims3;
  brick_volume A;
  /* float32 data at moderate precision: the level arrays are kept in f32. The choice needs the value
  range: a sparse sample of the input rules out f32 cheaply, the exact range (from the copy) confirms it
  (in the rare case it does not, the array is widened to f64) */
  bool TryF32 = false;
  const bool F64In = Copier.Volume->Type == dtype::float64;
  if ((Idx2->DType == dtype::float32 && Copier.Volume->Type == dtype::float32) || (IsV12(*Idx2) && F64In))
  { /* a sparse sample: range (rules f32 out cheaply) and mean (v1.2: the data are centered on it, so that the
    f32 rounding is relative to the deviations, not to the offset of the values) */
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
    if (IsV12(*Idx2) && !(getenv("IDX2_CENTER") && atoi(getenv("IDX2_CENTER")) == 0))
    {
      Idx2->Center = f64(f32(Sum / f64(Ns))); // (an f32 value: exact in the metadata and in f32 arithmetic)
      Copier.Offset = Idx2->Center;
    }
    TryF32 = UseF32Transform(Idx2->Tolerance, Hi - Lo, F64In, Copier.Offset != 0 || IsV12(*Idx2));
  }
  Resize(&A.Vol, D3, TryF32 ? dtype::float32 : dtype::float64, &Mallocator());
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
    if (A.Vol.Type == dtype::float32 &&
        !UseF32Transform(Idx2->Tolerance, Idx2->ValueRange.Max - Idx2->ValueRange.Min, F64In, IsV12(*Idx2)))
    { // widen to f64
      brick_volume W;
      Resize(&W.Vol, D3, dtype::float64, &Mallocator());
      const f32* Src = (const f32*)A.Vol.Buffer.Data;
      f64* Dst = (f64*)W.Vol.Buffer.Data;
      i64 N = i64(D3.X) * D3.Y * D3.Z;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 65536) if (NT > 1)
      for (i64 I = 0; I < N; ++I)
        Dst[I] = Src[I];
      Dealloc(&A.Vol);
      A = W;
    }
  }
  const bool F32 = A.Vol.Type == dtype::float32;
  Idx2->F32Transform = i8(F32);
  /* separable axes: decomposed on their own first */
  for (int Ax = 0; Ax < 3; ++Ax)
    if (Idx2->SeparableAxes & (1 << Ax))
    {
      prof_scope Ps(&ProfTform_);
      SeparableLift(true, &A.Vol, Ax, Idx2->SeparablePasses, Kind);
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
    static thread_local brick_volume Local;
    if (!Local.Vol.Buffer)
      Resize(&Local.Vol, Idx2->BrickDims3, dtype::float64, &Mallocator());
    {
      prof_scope Ps(&ProfGather_);
      v3i BD3 = Idx2->BrickDims3;
      f64* Dst = (f64*)Local.Vol.Buffer.Data;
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
      EncodeSubbandV11(Idx2, Ed, Sbs[Sb], Sb, Local.Vol, Valid3, v3i(0), &LD3, &Origin3);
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
        Init(&Et, &Mallocator());
        Et.Recorder = &Records[G];
        for (i64 I = G * Group; I < Min(NB, (G + 1) * Group); ++I)
          CodeBrick(&Et, L, LA, LD3, Bricks[I]);
        Dealloc(&Et);
      });
    }
    for (i64 G = 0; G < NG; ++G)
    {
      Futures[G].get();
      ReplayV11(Idx2, E, Begin(Records[G]), Size(Records[G]));
      Dealloc(&Records[G]);
    }
  };
  auto NextLevel = [&](brick_volume* Cur, v3i* CurD3, bool Free) {
    prof_scope Ps(&ProfParent_);
    v3i N3 = NextLevelDims(*Idx2, *CurD3);
    brick_volume B;
    Resize(&B.Vol, N3, Cur->Vol.Type, &Mallocator());
    ExtractLowPass(*Idx2, Cur->Vol, &B.Vol);
    if (Free)
      Dealloc(&Cur->Vol);
    *Cur = B;
    *CurD3 = N3;
  };

  if (!(IsV12(*Idx2) && Idx2->SigCoder == 2))
  {
    for (i8 L = 0; L <= Lc; ++L)
    {
      {
        prof_scope Ps(&ProfTform_);
        ForwardBrickLift(&A.Vol, D3, LevelPasses(*Idx2, L), Kind, Axes);
      }
      CodeLevel(L, A.Vol, D3);
      if (L < Lc)
        NextLevel(&A, &D3, true);
    }
    Dealloc(&A.Vol);
    return idx2_Error(idx2_err_code::NoError);
  }

  /* (v1.2, Huffman-coded significance masks) all the levels are transformed first (the finest dominates the
  memory, so keeping the coarser ones costs little), the masks of a sample of the bricks are counted, the model
  is built and stored, then the levels are coded */
  std::vector<brick_volume> Lvs(Lc + 1);
  std::vector<v3i> LDs(Lc + 1);
  for (i8 L = 0; L <= Lc; ++L)
  {
    {
      prof_scope Ps(&ProfTform_);
      ForwardBrickLift(&A.Vol, D3, LevelPasses(*Idx2, L), Kind, Axes);
    }
    Lvs[L] = A;
    LDs[L] = D3;
    if (L < Lc)
      NextLevel(&A, &D3, false);
  }
  {
    prof_scope Ps(&ProfSig_);
    int SampleShift = 4; // 1/16 of the bricks of each level (0: all)
    if (cstr Env = getenv("IDX2_SIG_SAMPLE"))
      SampleShift = Max(0, atoi(Env));
    f64 EscFrac = 0.002;
    if (cstr Env = getenv("IDX2_SIG_ESC"))
      EscFrac = atof(Env);
    /* a sample of 1 / 2^SampleShift of the bricks of each level is counted; if that projects to few masks
    (low rates: cheap to count), the other bricks are counted too */
    u64 FullMasks = 0; // (off by default: counting every brick costs ~30% of the encode time at low rates)
    if (cstr Env = getenv("IDX2_SIG_FULL"))
      FullMasks = u64(atoll(Env));
    const int NT = Pool ? P.NThreads : 1;
    /* per thread: two halves of the bricks; calloc: the pages of contexts never counted are never touched */
    struct free_deleter
    {
      void operator()(sig_counts* P) const { free(P); }
    };
    std::vector<std::unique_ptr<sig_counts, free_deleter>> Cnt(2 * NT);
    for (auto& Cp : Cnt)
      Cp.reset((sig_counts*)calloc(1, sizeof(sig_counts)));
    std::vector<std::vector<v3i>> Sample(Lc + 1), Rest(Lc + 1), LevelLists(Lc + 1);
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
      const std::vector<v3i>& All = LevelLists[L];
      for (const v3i& B3 : All)
      {
        u64 Lin = GetLinearBrick(*Idx2, L, B3);
        if (SampleShift == 0 || ((Lin * 0x9E3779B97F4A7C15ull) >> (64 - SampleShift)) == 0)
          Sample[L].push_back(B3);
        else
          Rest[L].push_back(B3);
      }
      if (Sample[L].empty() && !Rest[L].empty())
      { // a tiny level: at least one brick
        Sample[L].push_back(Rest[L][Rest[L].size() / 2]);
        Rest[L].erase(Rest[L].begin() + Rest[L].size() / 2);
      }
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
        Init(&Et, &Mallocator());
        for (i64 I0; (I0 = Next.fetch_add(Batch, std::memory_order_relaxed)) < NB;)
          for (i64 I = I0; I < Min(NB, I0 + Batch); ++I)
          {
            const i8 L = All[I].first;
            const u64 Lin = GetLinearBrick(*Idx2, L, All[I].second);
            Et.SigCounts = Cnt[2 * T + int((Lin * 0xD6E8FEB86659FD93ull) >> 63)].get();
            CodeBrick(&Et, L, Lvs[L].Vol, LDs[L], All[I].second);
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
    u64 NMasks = 0; // (only the contexts counted: reading the untouched pages of 2 * NT tables is slow)
    if (FullMasks || getenv("IDX2_SIG_DEBUG"))
      for (int T = 0; T < 2 * NT; ++T)
        for (int C = 0; C < SigNCtx; ++C) // (masks only)
          if (Cnt[T]->Used[C])
          {
            const int NS = 1 << SigCtxBits(C);
            for (int S = 0; S < NS; ++S)
              NMasks += Cnt[T]->N[C][S];
          }
    f64 Scale = f64(u64(1) << SampleShift);
    if (SampleShift > 0 && (NMasks << SampleShift) < FullMasks)
    {
      CountBricks(Rest);
      Scale = 1;
    }
    if (getenv("IDX2_SIG_DEBUG"))
      printf("sigdbg: sample 1/%d counted %llu masks -> %s\n", 1 << SampleShift, (unsigned long long)NMasks,
             Scale == 1 ? "all bricks counted" : "sample only");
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
    Model->JointRef = SigJointRefEnabled(); // (the sample was counted with the same setting)
    Idx2->SigModel = Model.get();
    SigT[2] = Seconds(ElapsedTime(&SigTimer));
    ResetTimer(&SigTimer);
    std::vector<u8> Bytes;
    EncodeSigModel12(*Model, &Bytes, GetSigPrior() ? SigPriorHash() : 0);
    if (getenv("IDX2_SIG_DEBUG"))
    {
      int NHas = 0, NJ = 0, NHi = 0;
      for (int C = 0; C < SigNCtxAll; ++C)
      {
        NHas += Model->Has[C];
        NJ += C >= RefJCtx0 && Model->Has[C];
        NHi += Model->Has[C] && Model->MaxLen[C] >= 11;
      }
      printf("sigdbg: model %d contexts with codes (%d joint refinement, %d with codes >= 11 bits), %zu bytes, "
             "decoding tables %zu KB\n", NHas, NJ, NHi, Bytes.size(), Model->Tab.size() * 2 / 1024);
    }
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
    CodeLevel(L, Lvs[L].Vol, LDs[L]);
    Dealloc(&Lvs[L].Vol);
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
ProxyCostV11(const idx2_file& T, const volume& Crop)
{
  const wavelet_kind Kind = wavelet_kind(T.WaveletKind);
  const int Axes = TransformAxes(T);
  const i8 Lc = T.NLevels - 1;
  v3i D3 = Dims(Crop);
  brick_volume A;
  Resize(&A.Vol, D3, dtype::float64, &Mallocator());
  memcpy(A.Vol.Buffer.Data, Crop.Buffer.Data, Prod<i64>(D3) * sizeof(f64));
  for (int Ax = 0; Ax < 3; ++Ax)
    if (T.SeparableAxes & (1 << Ax))
      SeparableLift(true, &A.Vol, Ax, T.SeparablePasses, Kind);
  const f64 InvDelta = ldexp(1.0, -T.MinBitPlane);
  const int NT = GetLiftThreads();
  f64 Cost = 0;
  std::vector<f64> BrickCost;
  for (i8 L = 0; L <= Lc; ++L)
  {
    ForwardBrickLift(&A.Vol, D3, LevelPasses(T, L), Kind, Axes);
    const bool Coarsest = L == Lc;
    const array<subband>& Sbs = LevelSubbands(T, L);
    v3i NB3 = T.NBricks3[L];
    const f64* Src = (const f64*)A.Vol.Buffer.Data;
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
        SubbandAxisWeightsGlobal(Kind, L, S, T.BrickDims3, Origin3, D3, W3, T.SeparableAxes, T.SeparablePasses);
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
      brick_volume B;
      Resize(&B.Vol, N3, dtype::float64, &Mallocator());
      ExtractLowPass(T, A.Vol, &B.Vol);
      Dealloc(&A.Vol);
      A = B;
      D3 = N3;
    }
  }
  Dealloc(&A.Vol);
  return Cost;
}


/* (v1.1, automatic mode) Decide whether to use the separable axes proposed by Finalize: both
layouts are tried on a central crop of the data (whole extent along the candidate axes) and the one
with the smaller estimated cost is kept. Idx2 is finalized again if the layout changes. */
error<idx2_err_code>
ChooseSeparableAxesV11(idx2_file* Idx2, const params& P, brick_copier& Copier)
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
  brick_volume C;
  Resize(&C.Vol, Dims3, dtype::float64, &Mallocator());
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
    SetVersion(&T, Idx2->Version);
    SetTolerance(&T, Idx2->Tolerance);
    SetNumLevels(&T, 0);
    T.WaveletKind = Idx2->WaveletKind;
    T.GlobalTransform = 1;
    T.MinBitPlane = EstBitPlane;
    params Pt = P;
    Pt.SeparableAxes = I == 0 ? 0 : Cand;
    Pt.NLevels = 0;
    auto Ok = Finalize(&T, &Pt);
    if (Ok.Code != idx2_err_code::NoError)
    {
      Dealloc(&T);
      Dealloc(&C.Vol);
      return idx2_Error(idx2_err_code::NoError); // keep the proposal
    }
    Cost[I] = ProxyCostV11(T, C.Vol);
    Dealloc(&T);
  }
  Dealloc(&C.Vol);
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


// TODO: return true error code
struct channel_ptr
{
  i8 Iteration = 0;
  i8 Level = 0;
  i16 BitPlane = 0;
  channel* ChunkPtr = nullptr;
  idx2_Inline bool operator<(const channel_ptr& Other) const
  {
    if (Iteration == Other.Iteration)
    {
      if (BitPlane == Other.BitPlane)
        return Level < Other.Level;
      return BitPlane > Other.BitPlane;
    }
    return Iteration < Other.Iteration;
  }
};


f64 TotalTime_ = 0; // TODO: move to somewhere


/*
By default, copy brick data from a volume to a local brick buffer.
Can be extended polymorphically to provide other ways of copying.
*/
brick_copier::brick_copier(const volume* InputVolume)
{
  Volume = InputVolume;
}


v2d
brick_copier::Copy(const extent& ExtentGlobal, const extent& ExtentLocal, brick_volume* Brick)
{
  v2d MinMax;
  if (Volume->Type == dtype::float32 && Brick->Vol.Type == dtype::float32)
    MinMax = (CopyExtentExtentMinMaxRows<f32, f32>(ExtentGlobal, *Volume, ExtentLocal, &Brick->Vol, Offset));
  else if (Volume->Type == dtype::float32)
    MinMax = (CopyExtentExtentMinMaxRows<f32, f64>(ExtentGlobal, *Volume, ExtentLocal, &Brick->Vol, Offset));
  else if (Volume->Type == dtype::float64 && Brick->Vol.Type == dtype::float32)
    MinMax = (CopyExtentExtentMinMaxRows<f64, f32>(ExtentGlobal, *Volume, ExtentLocal, &Brick->Vol, Offset));
  else if (Volume->Type == dtype::float64)
    MinMax = (CopyExtentExtentMinMaxRows<f64, f64>(ExtentGlobal, *Volume, ExtentLocal, &Brick->Vol, Offset));

  return MinMax;
}


error<idx2_err_code>
Encode(idx2_file* Idx2, const params& P, brick_copier& Copier)
{
  const int BrickBytes = Prod(Idx2->BrickDimsExt3) * sizeof(f64);
  BrickAlloc_ = free_list_allocator(BrickBytes);
  idx2_RAII(encode_data, E, Init(&E));
  if (IsV11(*Idx2) && Idx2->GlobalTransform)
  {
    SetLiftThreads(P.NThreads);
    {
      prof_scope Ps(&ProfChoose_);
      idx2_PropagateIfError(ChooseSeparableAxesV11(Idx2, P, Copier));
    }
    idx2_PropagateIfError(EncodeV11Global(Idx2, P, Copier, &E));
  }
  else if (IsV11(*Idx2) && P.NThreads > 1)
  {
    idx2_PropagateIfError(EncodeV11Parallel(Idx2, P, Copier, &E));
  }
  else
  idx2_BrickTraverse(
    timer Timer; StartTimer(&Timer);
    //    idx2_Assert(GetLinearBrick(*Idx2, 0, Top.BrickFrom3) == Top.Address);
    //    idx2_Assert(GetSpatialBrick(*Idx2, 0, Top.Address) == Top.BrickFrom3);
    // BVol = local brick storage (we will copy brick data from the input to this)
    brick_volume BVol;
    Resize(&BVol.Vol, Idx2->BrickDimsExt3, dtype::float64, E.Alloc);
    Fill(idx2_Range(f64, BVol.Vol), 0.0);
    extent BrickExtent(Top.BrickFrom3 * Idx2->BrickDims3, Idx2->BrickDims3);
    // BrickExtentCrop = the true extent of the brick (boundary bricks are cropped)
    extent BrickExtentCrop = Crop(BrickExtent, extent(Idx2->Dims3));
    BVol.ExtentLocal = Relative(BrickExtentCrop, BrickExtent);
    v2d MinMax;
    { prof_scope Ps(&ProfCopy_); MinMax = Copier.Copy(BrickExtentCrop, BVol.ExtentLocal, &BVol); }
    Idx2->ValueRange.Min = Min(Idx2->ValueRange.Min, MinMax.Min);
    Idx2->ValueRange.Max = Max(Idx2->ValueRange.Max, MinMax.Max);
    //    Copy(BrickExtentCrop, Vol, BVol.ExtentLocal, &BVol.Vol);
    E.Level = 0;
    E.Bricks3[E.Level] = Top.BrickFrom3;
    E.Brick[E.Level] = GetLinearBrick(*Idx2, E.Level, E.Bricks3[E.Level]);
    idx2_Assert(E.Brick[E.Level] == Top.Address);
    u64 BrickKey = GetBrickKey(E.Level, E.Brick[E.Level]);
    Insert(&E.BrickPool, BrickKey, BVol);
    if (IsV11(*Idx2))
      EncodeBrickV11(Idx2, P, &E);
    else
      EncodeBrick(Idx2, P, &E);
    TotalTime_ += Seconds(ElapsedTime(&Timer));
    ,
    128,
    Idx2->BricksOrder[E.Level],
    v3i(0),
    Idx2->NBricks3[E.Level],
    extent(Idx2->NBricks3[E.Level]),
    extent(Idx2->NBricks3[E.Level])
  );

  /* dump the bit streams to files */
  timer Timer;
  StartTimer(&Timer);
  {
    prof_scope Ps(&ProfFlush_);
    idx2_PropagateIfError(FlushChunks(*Idx2, &E));
    idx2_PropagateIfError(FlushChunkExponents(*Idx2, &E));
  }
  TotalTime_ += Seconds(ElapsedTime(&Timer));
  PrintCoderStats();
  PrintSigDebug();
  if (getenv("IDX2_PROF"))
    printf("prof: choose %.3f gather %.3f copy %.3f extrap %.3f tform %.3f parent %.3f blocks %.3f exps %.3f meta %.3f flush %.3f sig %.3f\n",
           ProfChoose_, ProfGather_, ProfCopy_, ProfExtrap_, ProfTform_, ProfParent_, ProfBlocks_, ProfExps_, ProfMeta_, ProfFlush_,
           ProfSig_);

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
{ /* EncodeV11Global's rule: 1 / 16 of the bricks of each level (IDX2_SIG_SAMPLE), at most SampleCap sampled bricks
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
    { // a tiny level: the middle one of the rest (EncodeV11Global: Rest[Rest.size() / 2])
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
  const int BrickBytes = Prod(Idx2->BrickDimsExt3) * sizeof(f64);
  BrickAlloc_ = free_list_allocator(BrickBytes);
  idx2_RAII(encode_data, E, Init(&E));
  {
    char Path[1024];
    snprintf(Path, sizeof(Path), "%.*s/%s/%s/model.bin", int(Idx2->Dir.Size), Idx2->Dir.ConstPtr, Idx2->Name, Idx2->Field);
    idx2_OpenMaybeExistingFile(Fp, Path, "wb");
    fwrite(ModelBytes.data(), 1, ModelBytes.size(), Fp);
  }
  for (const std::vector<u8>& R : Records)
    ReplayV11(Idx2, &E, R.data(), i64(R.size()));
  idx2_PropagateIfError(FlushChunks(*Idx2, &E));
  idx2_PropagateIfError(FlushChunkExponents(*Idx2, &E));
  cstr MetaFileName = idx2_PrintScratch("%s/%s/%s.idx2", P.OutDir, P.Meta.Name, P.Meta.Field);
  WriteMetaFile(*Idx2, P, MetaFileName);
  return idx2_Error(idx2_err_code::NoError);
}


// TODO: make sure the wavelet normalization works across levels
// TODO: add a mode that treats the chunks like a row in a table


void
Init(encode_data* E, allocator* Alloc)
{
  Init(&E->BrickPool, 9);
  Init(&E->Channels, 10);
  Init(&E->SubChannels, 5);
  E->Alloc = Alloc ? Alloc : &BrickAlloc_;
  Init(&E->ChunkMeta, 8);
  Init(&E->ChunkExponents, 5);
  //InitWrite(&E->CompressedExps, 32768);
  InitWrite(&E->CompressedChunkAddresses, 16384);
  InitWrite(&E->ChunkStream, 16384);
  InitWrite(&E->ChunkExpStream, 32768);
}


void
Dealloc(encode_data* E)
{
  E->Alloc->DeallocAll();
  Dealloc(&E->BrickPool);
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
  //Dealloc(&E->CompressedExps);
  Dealloc(&E->CompressedChunkAddresses);
  Dealloc(&E->ChunkStream);
  Dealloc(&E->ChunkExpStream);
  Dealloc(&E->LastSigBlock);
  Dealloc(&E->SubbandExps);
  //Dealloc(&E->BlockStream);
}


void
Init(channel* C)
{
  InitWrite(&C->BrickStream, 16384);
  InitWrite(&C->BrickDeltasStream, 32);
  InitWrite(&C->BrickSizeStream, 256);
  InitWrite(&C->BlockStream, 256);
}


void
Dealloc(channel* C)
{
  Dealloc(&C->BrickDeltasStream);
  Dealloc(&C->BrickSizeStream);
  Dealloc(&C->BrickStream);
  Dealloc(&C->BlockStream);
  Dealloc(&C->Ready);
  Dealloc(&C->BrickIdx);
  Dealloc(&C->BrickBits);
}


void
Init(sub_channel* Sc)
{
  InitWrite(&Sc->BlockExpStream, 64);
  InitWrite(&Sc->BrickExpStream, 8192);
}


void
Dealloc(sub_channel* Sc)
{
  Dealloc(&Sc->BlockExpStream);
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

