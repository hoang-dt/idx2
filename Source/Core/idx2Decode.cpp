#include "idx2Decode.h"
#include <chrono>
#include <omp.h>
#include "Array.h"
#include "BitStream.h"
#include "Expected.h"
#include "Function.h"
#include "HashTable.h"
#include "InputOutput.h"
#include "Memory.h"
#include "Timer.h"
#include "VarInt.h"
#include "Zfp.h"
#include "idx2BrickCoder.h"
#include "idx2Container12.h"
#include "idx2Lookup.h"
#include "idx2Read.h"
#include "idx2SparseBricks.h"
#include "sexpr.h"
#include "zstd/zstd.h"
#include <chrono>
#include <atomic>
#include <future>
#include <vector>
#include <unordered_map>
#include <type_traits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <stdlib.h>


namespace idx2
{


void
Init(decode_data* D, const idx2_file* Idx2, allocator* Alloc)
{
  Init(&D->BrickPool, Idx2);
  D->Alloc = Alloc ? Alloc : &BrickAlloc_;
  Init(&D->FileCacheTable);
#if VISUS_IDX2
  Init(&D->FileCache);
#endif
}


void
Dealloc(decode_data* D)
{
  D->Alloc->DeallocAll();
  Dealloc(&D->BrickPool);
  DeallocFileCacheTable(&D->FileCacheTable);
#if VISUS_IDX2
  Dealloc(&D->FileCache);
#endif
}


error<idx2_err_code>
Decode(const idx2_file& Idx2, const params& P, buffer* OutBuf);


// assume that Output has the right size already
// TODO: return an error
void
DecompressBufZstd(const buffer& Input, buffer* Output)
{
  unsigned long long const OutputSize = ZSTD_getFrameContentSize(Input.Data, Size(Input));
  idx2_Assert(Size(*Output) >= (i64)OutputSize);
  size_t const Result = ZSTD_decompress(Output->Data, OutputSize, Input.Data, Size(Input));
  if (Result != OutputSize)
  {
    fprintf(stderr, "Zstd decompression failed\n");
    exit(1);
  }
}


// TODO: return an error
void
DecompressBufZstd(const buffer& Input, bitstream* Output)
{
  unsigned long long const OutputSize = ZSTD_getFrameContentSize(Input.Data, Size(Input));
  GrowToAccomodate(Output, OutputSize - Size(*Output));
  size_t const Result = ZSTD_decompress(Output->Stream.Data, OutputSize, Input.Data, Size(Input));
  if (Result != OutputSize)
  {
    fprintf(stderr, "Zstd decompression failed\n");
    exit(1);
  }
}


void
DecompressExponentChunk(const idx2_file& Idx2, const buffer& Input, chunk_exp_cache* Cache)
{
  if (IsV12(Idx2))
  {
    DecodeExponentChunk12(Input.Data, Size(Input), &Cache->ChunkExpStream);
    Cache->NExps = i32((Size(Cache->ChunkExpStream.Stream) - 16) / 2);
  }
  else
  {
    DecompressBufZstd(Input, &Cache->ChunkExpStream);
  }
}


/* the significance models read by the decoders, by file name */
static std::mutex SigModelsMutex_;
static std::map<std::string, std::unique_ptr<sig_model>> SigModels_;


void
ClearSigModels()
{
  std::lock_guard<std::mutex> Lock(SigModelsMutex_);
  SigModels_.clear();
}


error<idx2_err_code>
LoadSigModel(const idx2_file& Idx2)
{
  if (!(IsV12(Idx2) && Idx2.SigCoder == 2) || Idx2.SigModel)
    return idx2_Error(idx2_err_code::NoError);
  std::mutex& Mutex = SigModelsMutex_;
  std::map<std::string, std::unique_ptr<sig_model>>& Models = SigModels_;
  char Path[1024];
  snprintf(Path, sizeof(Path), "%.*s/%s/%s/model.bin", int(Idx2.Dir.Size), Idx2.Dir.ConstPtr, Idx2.Name, Idx2.Field);
  std::lock_guard<std::mutex> Lock(Mutex);
  auto& M = Models[Path];
  if (!M)
  {
    FILE* Fp = FOpen(Path, "rb");
    if (!Fp)
      return idx2_Error(idx2_err_code::FileNotFound, "File: %s\n", Path);
    std::vector<u8> Bytes;
    u8 Buf[65536];
    for (size_t N; (N = fread(Buf, 1, sizeof(Buf), Fp)) > 0;)
      Bytes.insert(Bytes.end(), Buf, Buf + N);
    fclose(Fp);
    std::unique_ptr<sig_model> Mo(new sig_model());
    if (!DecodeSigModel12(Bytes.data(), i64(Bytes.size()), Mo.get(), GetSigPrior(), SigPriorHash()))
      return idx2_Error(idx2_err_code::SyntaxError,
                        "bad significance model %s (or written with another built-in default model)\n", Path);
    FinishSigModel(Mo.get());
    M = std::move(Mo);
  }
  Idx2.SigModel = M.get();
  return idx2_Error(idx2_err_code::NoError);
}


/* (v1.2) Undo the optional zstd stage of a chunk (it then starts with a zero byte) */
static void
UnzstdChunk(bitstream* ChunkStream)
{
  if (Size(ChunkStream->Stream) > 1 && ChunkStream->Stream.Data[0] == 0)
  {
    const byte* Src = ChunkStream->Stream.Data + 1;
    size_t SrcCap = size_t(Size(ChunkStream->Stream) - 1);
    size_t FrameBytes = ZSTD_findFrameCompressedSize(Src, SrcCap);
    unsigned long long RawBytes = ZSTD_getFrameContentSize(Src, SrcCap);
    idx2_Assert(!ZSTD_isError(FrameBytes) && RawBytes != ZSTD_CONTENTSIZE_ERROR &&
                RawBytes != ZSTD_CONTENTSIZE_UNKNOWN);
    bitstream Raw;
    InitWrite(&Raw, i64(RawBytes) + 8); // zero padding: the bit readers refill 8 bytes at a time
    size_t Got = ZSTD_decompress(Raw.Stream.Data, size_t(RawBytes), Src, FrameBytes);
    idx2_Assert(!ZSTD_isError(Got) && Got == RawBytes);
    (void)Got;
    memset(Raw.Stream.Data + RawBytes, 0, size_t(Size(Raw.Stream)) - size_t(RawBytes));
    Raw.Stream.Bytes = i64(RawBytes);
    Dealloc(ChunkStream);
    *ChunkStream = Raw;
  }
}


void
DecompressChunk12(const idx2_file& Idx2, const chunk_exp_cache& Exps, i16 BpKey, bitstream* ChunkStream,
                  chunk_cache* Cc)
{
  UnzstdChunk(ChunkStream);
  idx2_Assert(Size(ChunkStream->Stream) > 0 && ChunkStream->Stream.Data[0] == 1);
  const u16* E = (const u16*)Exps.ChunkExpStream.Stream.Data;
  const int N = Exps.NExps, G = Idx2.BrickGroup, NG = (N + G - 1) / G;
  /* the groups that have streams in this chunk */
  std::vector<int> Present;
  for (int Gr = 0; Gr < NG; ++Gr)
    for (int I = Gr * G; I < Min(N, (Gr + 1) * G); ++I)
      if (HasPlaneStream12(E[I], Idx2.MinBitPlane, Idx2.BitPlanesPerChunk, BpKey))
      {
        Present.push_back(Gr);
        break;
      }
  std::vector<u64> Sizes(Present.empty() ? 0 : Present.size() - 1);
  bitstream Bs;
  InitRead(&Bs, ChunkStream->Stream);
  Read(&Bs, 8); // marker
  ReadGroupSizes12(&Bs, Sizes.data(), int(Sizes.size()));
  i64 Pos = ((BitSize(Bs) + 7) / 8) * 8; // the streams start at the next byte
  Resize(&Cc->GroupBits, NG);
  for (int Gr = 0; Gr < NG; ++Gr)
    Cc->GroupBits[Gr] = -1;
  for (size_t J = 0; J < Present.size(); ++J)
  {
    Cc->GroupBits[Present[J]] = Pos;
    if (J < Sizes.size())
      Pos += i64(Sizes[J]);
  }
  Cc->ChunkStream = *ChunkStream;
}


/* decode the subband of a brick */
// TODO: we can detect the precision and switch to the avx2 version that uses float for better
// performance
// TODO: if a block does not decode any bit plane, no need to copy data afterwards
static expected<bool, idx2_err_code>
DecodeSubband(const idx2_file& Idx2,
              decode_data* D,
              decode_state Ds,
              f64 Tolerance, // TODO: move to decode_state
              const grid& SbGrid, // TODO: move to decode_state
              hash_table<i16, bitstream> *StreamsPtr,
              brick_volume* BrickVol) // TODO: move to decode_states
{
  u64 Brick = Ds.Brick;
  v3i SbDims3 = Dims(SbGrid);
  v3i NBlocks3 = (SbDims3 + Idx2.BlockDims3 - 1) / Idx2.BlockDims3;
  int BlockCount = Prod(NBlocks3);
  // the following subtracts blocks on subband 0 that are coded in the next level
  // meaning, we only code subband-0 blocks that are on the boundary (extrapolated)
  if (Ds.Subband == 0 && Ds.Level + 1 < Idx2.NLevels)
    BlockCount -= Prod(SbDims3 / Idx2.BlockDims3);

  /* first, read the block exponents */
  auto ReadChunkExpResult = ReadChunkExponents(Idx2, D, Brick, Ds.Level, Ds.Subband);
  if (!ReadChunkExpResult)
    return Error(ReadChunkExpResult);

  const chunk_exp_cache* ChunkExpCache = Value(ReadChunkExpResult);
  i32 BrickExpOffset = (Ds.BrickInChunk * BlockCount) * (SizeOf(Idx2.DType) > 4 ? 2 : 1);
  bitstream BrickExpsStream = ChunkExpCache->ChunkExpStream;
  SeekToByte(&BrickExpsStream, BrickExpOffset);
  u32 LastBlock = EncodeMorton3(v3<u32>(NBlocks3 - 1));
  const i8 NBitPlanes = idx2_BitSizeOf(u64);
  Clear(StreamsPtr);

  bool SubbandSignificant = false; // whether there is any significant block on this subband
  idx2_InclusiveFor (u32, Block, 0, LastBlock)
  { // zfp block loop
    v3i Z3(DecodeMorton3(Block));
    idx2_NextMorton(Block, Z3, NBlocks3);
    v3i D3 = Z3 * Idx2.BlockDims3;
    //if (Ds.Level ==0 && Ds.Subband == 0)
    //  printf("D3 " idx2_PrStrV3i " Spacing " idx2_PrStrV3i "\n", idx2_PrV3i(D3), idx2_PrV3i(Idx2.DecodeSubbandSpacings[Ds.Level][Ds.Subband]));
    bool BypassDecode = (D3 % Idx2.DecodeSubbandSpacings[Ds.Level][Ds.Subband]) != 0;
    v3i BlockDims3 = Min(Idx2.BlockDims3, SbDims3 - D3);
    bool CodedInNextLevel =
      Ds.Subband == 0 && Ds.Level + 1 < Idx2.NLevels && BlockDims3 == Idx2.BlockDims3;
    if (CodedInNextLevel)
      continue;

    const int NDims = NumDims(BlockDims3);
    const int NVals = 1 << (2 * NDims);
    const int Prec = NBitPlanes - 1 - NDims;
    f64 BlockFloats[4 * 4 * 4];
    buffer_t BufFloats(BlockFloats, NVals);
    buffer_t BufInts((i64*)BlockFloats, NVals);
    u64 BlockUInts[4 * 4 * 4] = {};
    buffer_t BufUInts(BlockUInts, Prod(BlockDims3));

    // we read the exponent for the block
    i16 EMax = SizeOf(Idx2.DType) > 4
                 ? (i16)Read(&BrickExpsStream, 16) - traits<f64>::ExpBias
                 : (i16)Read(&BrickExpsStream, traits<f32>::ExpBits) - traits<f32>::ExpBias;
    i8 N = 0;
    i8 EndBitPlane = Min(i8(BitSizeOf(Idx2.DType)), NBitPlanes);
    int NBitPlanesDecoded = Exponent(Tolerance) - 6 - EMax + 1;
    i8 NBps = 0;
    int Bpc = Idx2.BitPlanesPerChunk;
    idx2_InclusiveForBackward (i8, Bp, NBitPlanes - 1, NBitPlanes - EndBitPlane)
    { // bit plane loop
      i16 RealBp = Bp + EMax;
      i16 BpKey = (RealBp + BitPlaneKeyBias_) / Bpc; // make it so that the BpKey is positive
      // TODO: always decode extra 6 bit planes?
      bool TooHighPrecision = NBitPlanes - 6 > RealBp - Exponent(Tolerance) + 1;
      if (TooHighPrecision)
      {
        if ((RealBp + BitPlaneKeyBias_) % Bpc == 0) // make sure we encode full "block" of BpKey
          break;
      }

      auto StreamIt = Lookup(*StreamsPtr, BpKey);
      bitstream* Stream = nullptr;
      if (!StreamIt)
      { // first block in the brick
        auto ReadChunkResult = ReadChunk(Idx2, D, Brick, Ds.Level, Ds.Subband, BpKey);
        if (!ReadChunkResult)
          //return Error(ReadChunkResult);
          break;

        const chunk_cache* ChunkCache = Value(ReadChunkResult);
        auto BrickIt = BinarySearch(idx2_Range(ChunkCache->Bricks), Brick);
        idx2_Assert(BrickIt != End(ChunkCache->Bricks));
        idx2_Assert(*BrickIt == Brick);
        i64 BrickInChunk = BrickIt - Begin(ChunkCache->Bricks);
        idx2_Assert(BrickInChunk < Size(ChunkCache->BrickOffsets));
        i64 BrickOffset = ChunkCache->BrickOffsets[BrickInChunk];
        // TODO: this addition is to bypass the part of the chunk stream that stores the brick offsets
        // but this is only correct if the first brick to decode is also first in the chunk stream
        //BrickOffset += Size(ChunkCache->ChunkStream);
        Insert(&StreamIt, BpKey, ChunkCache->ChunkStream);
        Stream = StreamIt.Val;
        // seek to the correct byte offset of the brick in the chunk
        //printf("stream end %llu  brick offset %llu\n", Size(Stream->Stream), BrickOffset);
        SeekToByte(Stream, BrickOffset);
      }
      else // if the stream already exists
      {
        Stream = StreamIt.Val;
      }
      /* zfp decode */
      if (!TooHighPrecision)
        ++NBps;
      auto SizeBegin = BitSize(*Stream);
      if (NBitPlanesDecoded <= 8)
        Decode(BlockUInts, NVals, Bp, N, Stream, BypassDecode); // use AVX2
      else // delay the transpose of bits to later
        DecodeTest(&BlockUInts[NBitPlanes - 1 - Bp], NVals, N, Stream);
      auto SizeEnd = BitSize(*Stream);
      D->BytesDecoded_ += SizeEnd - SizeBegin;
    } // end bit plane loop

    /* do inverse zfp transform but only if any bit plane is decoded */
    if (NBps > 0 && !BypassDecode)
    {
      if (NBitPlanesDecoded > 8)
        TransposeRecursive(BlockUInts, NBps);

      // if the subband is not 0 or if this is the last level, we count this block
      // as significant, otherwise it is not significant
      bool CurrBlockSignificant = (Ds.Subband > 0 || Ds.Level + 1 == Idx2.NLevels);
      SubbandSignificant = SubbandSignificant || CurrBlockSignificant;
      ++D->NSignificantBlocks;
      InverseShuffle(BlockUInts, (i64*)BlockFloats, NDims);
      InverseZfp((i64*)BlockFloats, NDims);
      Dequantize(EMax, Prec, BufInts, &BufFloats);
      v3i S3;
      int J = 0;
      v3i From3 = From(SbGrid), Strd3 = Strd(SbGrid);
      timer DataTimer;
      StartTimer(&DataTimer);
      volume& BVol = BrickVol->Vol;
      idx2_BeginFor3 (S3, v3i(0), BlockDims3, v3i(1))
      { // sample loop
        idx2_Assert(D3 + S3 < SbDims3);
        BVol.At<f64>(From3, Strd3, D3 + S3) = BlockFloats[J++];
      }
      idx2_EndFor3; // end sample loop
      D->DataMovementTime_ += ElapsedTime(&DataTimer);
    }
  }
  D->NInsignificantSubbands += (SubbandSignificant == false);
  //printf("%d\n", AnyBlockDecoded);

  return SubbandSignificant;
}


static error<idx2_err_code>
DecodeBrick(const idx2_file& Idx2, const params& P, decode_data* D, decode_state Ds, f64 Tolerance)
{
  i8 Level = Ds.Level;
  u64 Brick = Ds.Brick;
  //  printf("level %d brick " idx2_PrStrV3i " %llu\n", Iter, idx2_PrV3i(D->Bricks3[Iter]), Brick);
  auto BrickIt = Lookup(D->BrickPool.BrickTable, GetBrickKey(Level, Brick));
  idx2_Assert(BrickIt);
  volume& BVol = BrickIt.Val->Vol;

  idx2_Assert(Size(Idx2.Subbands) <= 8);

  using stream_cache = hash_table<i16, bitstream>;
  idx2_RAII(stream_cache, Streams, Init(&Streams, 7), Dealloc(&Streams));
  idx2_For (i8, Sb, 0, (i8)Size(Idx2.Subbands))
  {
    if (!BitSet(Idx2.DecodeSubbandMasks[Level], Sb))
      continue;

    const subband& S = Idx2.Subbands[Sb];
    v3i SbDimsNonExt3 = idx2_NonExtDims(Dims(S.Grid));
    i8 NextLevel = Level + 1;

    /* we first copy data from the parent brick to the current brick if subband is 0 */
    if (Sb == 0 && NextLevel < Idx2.NLevels)
    { // need to decode the parent brick first
      /* find and decode the parent */
      v3i Brick3 = Ds.Brick3;
      //v3i PBrick3 = (D->Bricks3[NextLevel] = Brick3 / Idx2.GroupBrick3);
      //u64 PBrick = (D->Brick[NextLevel] = GetLinearBrick(Idx2, NextLevel, PBrick3));
      v3i PBrick3 = Brick3 / Idx2.GroupBrick3;
      u64 PBrick = GetLinearBrick(Idx2, NextLevel, PBrick3);
      // TODO: move the following outside the subband loop
      u64 PKey = GetBrickKey(NextLevel, PBrick);
      auto PbIt = Lookup(D->BrickPool.BrickTable, PKey);
      idx2_Assert(PbIt);
      // TODO: problem: here we will need access to D->LinearChunkInFile/D->LinearBrickInChunk for
      // the parent, which won't be computed correctly by the outside code, so for now we have to
      // stick to decoding from higher level down
      /* copy data from the parent's to my buffer */
      //if (PbIt.Val->NChildrenDecoded == 0)
      //{
      //  v3i From3 = (Brick3 / Idx2.GroupBrick3) * Idx2.GroupBrick3;
      //  v3i NChildren3 = Dims(Crop(extent(From3, Idx2.GroupBrick3), extent(Idx2.NBricks3[Level])));
      //  PbIt.Val->NChildrenMax = (i8)Prod(NChildren3);
      //}
      //++PbIt.Val->NChildrenDecoded;
      v3i First3 = (Brick3 / Idx2.GroupBrick3) * Idx2.GroupBrick3;
      extent E = Crop(extent(First3, Idx2.GroupBrick3), extent(Idx2.NBricks3[Level]));
      v3i Last3 = Last(E);
      /* copy data from the parent to the current brick for subband 0 */
      v3i LocalBrickPos3 = Brick3 % Idx2.GroupBrick3;
      grid SbGridNonExt = S.Grid;
      SetDims(&SbGridNonExt, SbDimsNonExt3);
      extent PGrid(LocalBrickPos3 * SbDimsNonExt3, SbDimsNonExt3); // parent grid
      CopyExtentGrid<f64, f64>(PGrid, PbIt.Val->Vol, SbGridNonExt, &BVol);
      if (Last3 == Brick3)
      { // last child
        bool DeleteBrick = true;
        if (P.OutMode == params::out_mode::HashMap)
          DeleteBrick = !PbIt.Val->Significant;
        if (DeleteBrick)
        {
          Dealloc(PbIt.Val);
          Delete(&D->BrickPool.BrickTable, PKey);
        }
      }
    }

    /* now we decode the subband */
    Ds.Subband = Sb;
    auto Result = DecodeSubband(Idx2, D, Ds, Tolerance, S.Grid, &Streams, BrickIt.Val);
    if (Result)
      BrickIt.Val->Significant = BrickIt.Val->Significant || Value(Result);
    else
      return Error(Result);
  } // end subband loop

  bool CoarsestLevel = Level + 1 == Idx2.NLevels;
  InverseCdf53(Idx2.BrickDimsExt3, Ds.Level, Idx2.Subbands, Idx2.TransformDetails, &BVol, CoarsestLevel);

  //printf("%d\n", AnySubbandDecoded);
  return idx2_Error(idx2_err_code::NoError);
}


/* ------------------------------------------------------------------------------------------------
Format v1.1 (see idx2BrickCoder.h)
------------------------------------------------------------------------------------------------ */

struct brick_coder_ws_holder
{
  brick_coder_ws Ws;
  ~brick_coder_ws_holder() { Dealloc(&Ws); }
};
static thread_local brick_coder_ws_holder DecWs_;

/* lightweight profiling (printed when the IDX2_PROF environment variable is set) */
struct dprof_scope
{
  f64* Acc;
  std::chrono::steady_clock::time_point T0;
  dprof_scope(f64* A) : Acc(A), T0(std::chrono::steady_clock::now()) {}
  ~dprof_scope() { *Acc += std::chrono::duration<f64>(std::chrono::steady_clock::now() - T0).count(); }
};
static f64 DProfExp_ = 0, DProfLocate_ = 0, DProfTree_ = 0, DProfScatter_ = 0, DProfLift_ = 0,
           DProfParent_ = 0, DProfBrick_ = 0, DProfOut_ = 0, DProfAll_ = 0;
/* IDX2_SCATTER_RASTER=0: scatter each subband in tree order (writes at scattered positions) */
static bool ScatterRaster_ = !(getenv("IDX2_SCATTER_RASTER") && atoi(getenv("IDX2_SCATTER_RASTER")) == 0);


/* The lowest absolute bit plane to decode for a given decode tolerance */
int
DecodeCutV11(const idx2_file& Idx2, f64 Tolerance)
{
  if (!(Tolerance > Idx2.Tolerance))
    return Idx2.MinBitPlane;
  int Offset = Idx2.MinBitPlane - (Exponent(Idx2.Tolerance) - 1);
  return Max(Idx2.MinBitPlane, Exponent(Tolerance) - 1 + Offset);
}


/* (v1.2) Per thread: where the next brick of a brick group continues in each bit plane chunk of a
subband. Bricks of a group must be decoded in order; a brick further in the group first decodes the bricks
before it (region decoding), a brick before the cursor restarts the group. */
struct group_cursor
{
  i32 Next = -1;       // index in the chunk of the next brick to decode (-1: not started)
  u64 PrevLinear = 0;  // linear index of the brick before it (the next one is the next existing brick)
  i16 Tag[128];        // the plane key whose position is in Pos[Key & 127] (the keys of a group span < 128)
  i64 Pos[128];
  void Reset()
  {
    for (i16& T : Tag)
      T = -32768;
  }
};

struct cursor_table
{
  u64 Epoch = ~u64(0);
  std::unordered_map<u64, group_cursor> Map;
};

static thread_local cursor_table Cursors_;
static std::atomic<u64> CursorEpoch_{ 0 };

void
NewDecodeEpoch12()
{
  ++CursorEpoch_;
}


/* decode the subband S of a brick of a v1.2 file (exponent V > 0), whose streams continue at the cursor (or
start at its group's offset) in each bit plane chunk; updates the cursor. The result is in Ws->Vals. */
static expected<bool, idx2_err_code>
DecodeTree12(const idx2_file& Idx2, decode_data* D, const decode_state& Ds, u64 ChunkBrick, int CutDec,
             const subband& S, int V, const v3i& Valid3, bool Parallel, group_cursor* Cur, brick_coder_ws* Ws)
{
  const int TopAbs = Idx2.MinBitPlane - 1 + V;
  const int CutAbs = Max(Idx2.MinBitPlane, TopAbs - 61);
  const int Bpc = Idx2.BitPlanesPerChunk;
  const int LowKey = PlaneKey(Max(CutDec, CutAbs), Bpc);
  const int LowAbs = Max(CutAbs, LowKey * Bpc - 1024);
  if (LowAbs > TopAbs)
    return false;
  const int TopKey = PlaneKey(TopAbs, Bpc);
  const int NGroups = TopKey - LowKey + 1;
  const int Gi = Ds.BrickInChunk / Idx2.BrickGroup;
  const u8* Bases[64];
  i16 Keys[64];
  chunk_cache LocalCaches[64]; // keeps the (shared) chunk buffers referenced in the parallel path
  for (int Gr = 0; Gr < NGroups; ++Gr)
  {
    const i16 Key = i16(TopKey - Gr);
    const chunk_cache* Cc = nullptr;
    if (Parallel)
    {
      auto ReadChunkResult = ParallelReadChunk(Idx2, D, ChunkBrick, Ds.Level, Ds.Subband, Key);
      if (!ReadChunkResult)
        return Error(ReadChunkResult);
      LocalCaches[Gr] = Value(ReadChunkResult);
      Cc = &LocalCaches[Gr];
    }
    else
    {
      auto ReadChunkResult = ReadChunk(Idx2, D, ChunkBrick, Ds.Level, Ds.Subband, Key);
      if (!ReadChunkResult)
        return Error(ReadChunkResult);
      Cc = Value(ReadChunkResult);
    }
    i64 Pos = Cur->Tag[Key & 127] == Key ? Cur->Pos[Key & 127] : -1;
    if (Pos < 0)
    {
      if (Gi >= Size(Cc->GroupBits) || Cc->GroupBits[Gi] < 0)
        return idx2_Error(idx2_err_code::BrickNotFound);
      Pos = Cc->GroupBits[Gi];
    }
    const u8* Base = Cc->ChunkStream.Stream.Data;
    InitReadAt(&Ws->Readers[Gr], Base, Base + Size(Cc->ChunkStream.Stream), Pos);
    Bases[Gr] = Base;
    Keys[Gr] = Key;
  }
  const v3i D3 = Dims(S.Grid);
  const subband_tree* T = GetSubbandTree(D3);
  const v3i SbValid3 = SubbandValidDims(S.Grid, Valid3);
  {
    dprof_scope Ps(&DProfTree_);
    sig_coder Sc;
    Sc.Model = Idx2.SigModel;
    DecodeSubbandTree(Ws, *T, SbValid3, i16(TopAbs), i16(CutAbs), i16(LowAbs), Bpc, Idx2.RecOffset,
                      Idx2.Rounding64 / 64.0, Idx2.SigCoder > 0 ? &Sc : nullptr);
  }
  for (int Gr = 0; Gr < NGroups; ++Gr)
  {
    const int Slot = Keys[Gr] & 127;
    Cur->Tag[Slot] = Keys[Gr];
    Cur->Pos[Slot] = ReaderBitPos(Ws->Readers[Gr], Bases[Gr]);
  }
  return true;
}


/* Decode one subband of a brick into the brick volume. Returns whether anything was decoded. */
expected<bool, idx2_err_code>
DecodeSubbandV11(const idx2_file& Idx2,
                 decode_data* D,
                 const decode_state& Ds,
                 int CutDec,
                 const subband& S,
                 volume* BVol,
                 const v3i& Valid3,
                 bool Parallel,
                 const v3i& Origin3,
                 const v3i* LevelDims3,
                 const v3i& GlobalOrigin3)
{
  brick_coder_ws* Ws = &DecWs_.Ws;
  const u64 Brick = Ds.Brick;

  /* read the exponent (top bit plane) of the brick subband */
  int V = 0;
  const u16* ExpArr = nullptr; // the exponents of the chunk (16 bits each)
  dprof_scope* ExpScope = new dprof_scope(&DProfExp_);
  if (Parallel)
  {
    auto ReadChunkExpResult = ParallelReadChunkExponents(Idx2, D, Brick, Ds.Level, Ds.Subband);
    if (!ReadChunkExpResult)
      return Error(ReadChunkExpResult);
    chunk_exp_cache Cec = Value(ReadChunkExpResult);
    bitstream Es = Cec.ChunkExpStream;
    ExpArr = (const u16*)Es.Stream.Data;
    SeekToByte(&Es, i64(Ds.BrickInChunk) * 2);
    V = int(Read(&Es, 16));
  }
  else
  {
    auto ReadChunkExpResult = ReadChunkExponents(Idx2, D, Brick, Ds.Level, Ds.Subband);
    if (!ReadChunkExpResult)
      return Error(ReadChunkExpResult);
    bitstream Es = Value(ReadChunkExpResult)->ChunkExpStream;
    ExpArr = (const u16*)Es.Stream.Data;
    SeekToByte(&Es, i64(Ds.BrickInChunk) * 2);
    V = int(Read(&Es, 16));
  }
  delete ExpScope;
  if (V == 0)
    return false;

  if (IsV12(Idx2))
  { /* the bricks of a group are decoded in order: decode (and drop) those before this one first */
    dprof_scope* LocScope = new dprof_scope(&DProfLocate_);
    const int Gs = Idx2.BrickGroup;
    if (Gs > 1 && !LevelDims3)
      return idx2_Error(idx2_err_code::NotSupportedInVersion, "brick groups need the global transform\n");
    const v3i BD3 = Idx2.BrickDims3;
    const v3i NB3 = LevelDims3 ? (*LevelDims3 + BD3 - 1) / BD3 : Idx2.NBricks3[Ds.Level];
    auto Exists = [&](u64 Lin) {
      v3i B3 = GetSpatialBrick(Idx2, Ds.Level, Lin);
      return B3.X < NB3.X && B3.Y < NB3.Y && B3.Z < NB3.Z;
    };
    const i32 Bi = Ds.BrickInChunk, G0 = (Bi / Gs) * Gs;
    const int Lbpc = Log2Ceil(Idx2.BricksPerChunk[Ds.Level]);
    const u64 Key = (u64(u8(Ds.Level)) << 56) | (u64(u8(Ds.Subband)) << 48) | ((Brick >> Lbpc) << 20) | u64(Bi / Gs);
    const u64 Epoch = CursorEpoch_.load();
    if (Cursors_.Epoch != Epoch)
    {
      Cursors_.Map.clear();
      Cursors_.Epoch = Epoch;
    }
    group_cursor& Cur = Cursors_.Map[Key];
    if (Cur.Next < 0 || Cur.Next > Bi)
    { // (re)start the group: the linear index of its first brick
      u64 Lin = Brick;
      for (i32 Cnt = Bi; Cnt > G0;)
        if (Exists(--Lin))
          --Cnt;
      Cur.Next = G0;
      Cur.PrevLinear = Lin - 1;
      Cur.Reset();
    }
    while (Cur.Next < Bi)
    {
      u64 Lin = Cur.PrevLinear + 1;
      while (!Exists(Lin))
        ++Lin;
      const int Vj = ExpArr[Cur.Next];
      if (Vj > 0)
      {
        decode_state Dj = Ds;
        Dj.BrickInChunk = Cur.Next;
        Dj.Brick = Lin;
        Dj.Brick3 = GetSpatialBrick(Idx2, Ds.Level, Lin);
        const v3i Valid3j = LevelDims3 ? Min(BD3, *LevelDims3 - Dj.Brick3 * BD3) : BrickValidDims(Idx2, Ds.Level, Dj.Brick3);
        auto R = DecodeTree12(Idx2, D, Dj, Brick, CutDec, S, Vj, Valid3j, Parallel, &Cur, Ws);
        if (!R)
          return Error(R);
      }
      ++Cur.Next;
      Cur.PrevLinear = Lin;
    }
    delete LocScope;
    auto R = DecodeTree12(Idx2, D, Ds, Brick, CutDec, S, V, Valid3, Parallel, &Cur, Ws);
    if (!R)
      return Error(R);
    Cur.Next = Bi + 1;
    Cur.PrevLinear = Brick;
    if (!Value(R))
      return false;
  }
  else
  {
  const int TopAbs = Idx2.MinBitPlane - 1 + V;
  const int CutAbs = Max(Idx2.MinBitPlane, TopAbs - 61);
  const int Bpc = Idx2.BitPlanesPerChunk;
  const int LowKey = PlaneKey(Max(CutDec, CutAbs), Bpc);
  const int LowAbs = Max(CutAbs, LowKey * Bpc - 1024);
  if (LowAbs > TopAbs)
    return false;
  const int TopKey = PlaneKey(TopAbs, Bpc);
  const int NGroups = TopKey - LowKey + 1;
  idx2_Assert(NGroups <= 64);

  /* locate the brick in the chunk of each plane group */
  dprof_scope* LocScope = new dprof_scope(&DProfLocate_);
  chunk_cache LocalCaches[64]; // used only in the parallel path (copies)
  for (int Gr = 0; Gr < NGroups; ++Gr)
  {
    const chunk_cache* Cc = nullptr;
    if (Parallel)
    {
      auto ReadChunkResult = ParallelReadChunk(Idx2, D, Brick, Ds.Level, Ds.Subband, i16(TopKey - Gr));
      if (!ReadChunkResult)
        return Error(ReadChunkResult);
      LocalCaches[Gr] = Value(ReadChunkResult);
      Cc = &LocalCaches[Gr];
    }
    else
    {
      auto ReadChunkResult = ReadChunk(Idx2, D, Brick, Ds.Level, Ds.Subband, i16(TopKey - Gr));
      if (!ReadChunkResult)
        return Error(ReadChunkResult);
      Cc = Value(ReadChunkResult);
    }
    auto BrickIt = BinarySearch(idx2_Range(Cc->Bricks), Brick);
    if (BrickIt == End(Cc->Bricks) || *BrickIt != Brick)
      return idx2_Error(idx2_err_code::BrickNotFound);
    i64 I = BrickIt - Begin(Cc->Bricks);
    i64 Beg = Cc->BrickOffsets[I];
    i64 EndOff = I + 1 < Size(Cc->BrickOffsets) ? i64(Cc->BrickOffsets[I + 1]) : Size(Cc->ChunkStream.Stream);
    const u8* Base = Cc->ChunkStream.Stream.Data;
    InitRead(&Ws->Readers[Gr], Base + Beg, Base + EndOff);
    D->BytesDecoded_ += (EndOff - Beg) * 8;
  }

  delete LocScope;
  /* decode */
  {
    const subband_tree* T = GetSubbandTree(Dims(S.Grid));
    v3i SbValid3 = SubbandValidDims(S.Grid, Valid3);
    dprof_scope Ps(&DProfTree_);
    DecodeSubbandTree(Ws, *T, SbValid3, i16(TopAbs), i16(CutAbs), i16(LowAbs), Bpc, Idx2.RecOffset, Idx2.Rounding64 / 64.0);
  }
  } // v1.1
  const grid& G = S.Grid;
  v3i D3 = Dims(G);
  const subband_tree* T = GetSubbandTree(D3);
  v3i SbValid3 = SubbandValidDims(G, Valid3);
  dprof_scope ScatterScope(&DProfScatter_);

  /* scatter to the brick (which starts at Origin3 in BVol) */
  f64 Wbuf[3][256];
  f64* W3[3] = { Wbuf[0], Wbuf[1], Wbuf[2] };
  if (LevelDims3)
    SubbandAxisWeightsGlobal(wavelet_kind(Idx2.WaveletKind), Ds.Level, S, Idx2.BrickDims3, GlobalOrigin3, *LevelDims3, W3,
                             Idx2.SeparableAxes, Idx2.SeparablePasses);
  else
    SubbandAxisWeights(wavelet_kind(Idx2.WaveletKind), Ds.Level, S, Idx2.BrickDims3, Valid3, W3);
  const f64* Vals = Begin(Ws->Vals);
  v3i N3 = Dims(*BVol);
  v3i F3 = From(G) + Origin3, S3 = Strd(G);
  i64 Sx = S3.X, Sy = i64(S3.Y) * N3.X, Sz = i64(S3.Z) * N3.X * N3.Y;
  i64 Base = F3.X + i64(F3.Y) * N3.X + i64(F3.Z) * N3.X * N3.Y;
  bool Full = SbValid3 == D3;
  int PktAxes = PacketAxes(S, D3);
  /* BVol: a brick (f64) or, with the global transform, the decoding window of the level (f32 or f64) */
  auto Scatter = [&](auto* Dst) {
    using real = std::remove_pointer_t<decltype(Dst)>;
    if (PktAxes)
    {
      Resize(&Ws->Raster, T->NLeaves);
      f64* R = Begin(Ws->Raster);
      for (int I = 0; I < T->NLeaves; ++I)
        R[T->LeafOffset[I]] = Vals[I];
      PacketTransform(false, wavelet_kind(Idx2.WaveletKind), R, D3, SbValid3, PktAxes);
      for (int Z = 0; Z < SbValid3.Z; ++Z)
        for (int Y = 0; Y < SbValid3.Y; ++Y)
          for (int X = 0; X < SbValid3.X; ++X)
            Dst[Base + X * Sx + Y * Sy + Z * Sz] =
              real(R[X + i64(Y) * D3.X + i64(Z) * D3.X * D3.Y] / (W3[0][X] * W3[1][Y] * W3[2][Z]));
    }
    else if (ScatterRaster_)
    { /* the destination in raster order (rows), read from tree order through the inverse table (Vals fits in L1:
      cheaper than writing the destination at the tree's scattered positions); same values as below */
      const u32* Inv = Begin(T->RasterLeaf);
      const bool V12 = IsV12(Idx2);
      f64 Rbuf[3][256];
      if (V12)
        for (int A = 0; A < 3; ++A)
          for (int I = 0; I < D3[A]; ++I)
            Rbuf[A][I] = 1.0 / W3[A][I];
      for (int Z = 0; Z < SbValid3.Z; ++Z)
        for (int Y = 0; Y < SbValid3.Y; ++Y)
        {
          real* Row = Dst + Base + Y * Sy + Z * Sz;
          const u32* InvRow = Inv + (i64(Z) * D3.Y + Y) * D3.X;
          if (V12)
          {
            const f64 Ry = Rbuf[1][Y], Rz = Rbuf[2][Z];
            for (int X = 0; X < SbValid3.X; ++X)
              Row[X * Sx] = real(Vals[InvRow[X]] * ((Rbuf[0][X] * Ry) * Rz));
          }
          else
          {
            const f64 Wy = W3[1][Y], Wz = W3[2][Z];
            for (int X = 0; X < SbValid3.X; ++X)
              Row[X * Sx] = real(Vals[InvRow[X]] / (W3[0][X] * Wy * Wz));
          }
        }
    }
    else if (IsV12(Idx2))
    { /* (v1.2) multiplications by the reciprocal weights (a division per value was most of this loop's time;
      the values differ from v1.1's divisions in the last bit) */
      f64 Rbuf[3][256];
      for (int A = 0; A < 3; ++A)
        for (int I = 0; I < D3[A]; ++I)
          Rbuf[A][I] = 1.0 / W3[A][I];
      for (int I = 0; I < T->NLeaves; ++I)
      {
        u32 Pos = T->LeafPos[I];
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        if (Full || (X < SbValid3.X && Y < SbValid3.Y && Z < SbValid3.Z))
          Dst[Base + X * Sx + Y * Sy + Z * Sz] = real(Vals[I] * ((Rbuf[0][X] * Rbuf[1][Y]) * Rbuf[2][Z]));
      }
    }
    else
    {
      for (int I = 0; I < T->NLeaves; ++I)
      {
        u32 Pos = T->LeafPos[I];
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        if (Full || (X < SbValid3.X && Y < SbValid3.Y && Z < SbValid3.Z))
          Dst[Base + X * Sx + Y * Sy + Z * Sz] = real(Vals[I] / (W3[0][X] * W3[1][Y] * W3[2][Z]));
      }
    }
  };
  if (BVol->Type == dtype::float32)
    Scatter((f32*)BVol->Buffer.Data);
  else
    Scatter((f64*)BVol->Buffer.Data);
  ++D->NSignificantBlocks;
  return true;
}


/* Copy the low pass subband of a brick from its parent (v1.1) */
void
CopyFromParentV11(const idx2_file& Idx2, const subband& S, const v3i& Brick3, const v3i& Valid3,
                  const volume& PVol, volume* BVol)
{
  v3i SbValid3 = SubbandValidDims(S.Grid, Valid3);
  v3i Off3 = (Brick3 % Idx2.GroupBrick3) * Dims(S.Grid);
  v3i F3 = From(S.Grid), S3 = Strd(S.Grid), N3 = Dims(*BVol);
  const f64* Src = (const f64*)PVol.Buffer.Data;
  f64* Dst = (f64*)BVol->Buffer.Data;
  v3i M3 = Dims(PVol);
  for (int Z = 0; Z < SbValid3.Z; ++Z)
    for (int Y = 0; Y < SbValid3.Y; ++Y)
    {
      f64* DstRow = Dst + (F3.Z + Z * S3.Z) * i64(N3.X) * N3.Y + (F3.Y + Y * S3.Y) * i64(N3.X) + F3.X;
      const f64* SrcRow = Src + (Off3.Z + Z) * i64(M3.X) * M3.Y + (Off3.Y + Y) * i64(M3.X) + Off3.X;
      for (int X = 0; X < SbValid3.X; ++X)
        DstRow[X * S3.X] = SrcRow[X];
    }
}


static error<idx2_err_code>
DecodeBrickV11(const idx2_file& Idx2, const params& P, decode_data* D, decode_state Ds, f64 Tolerance)
{
  i8 Level = Ds.Level;
  u64 Brick = Ds.Brick;
  auto BrickIt = Lookup(D->BrickPool.BrickTable, GetBrickKey(Level, Brick));
  idx2_Assert(BrickIt);
  volume BVol = BrickIt.Val->Vol;
  v3i Valid3 = BrickValidDims(Idx2, Level, Ds.Brick3);
  bool Coarsest = Level + 1 == Idx2.NLevels;
  const array<subband>& Sbs = LevelSubbands(Idx2, Level);
  int CutDec = DecodeCutV11(Idx2, Tolerance);
  bool Significant = false;

  idx2_For (i8, Sb, 0, (i8)Size(Sbs))
  {
    if (Coarsest ? Idx2.DecodeSubbandMasks[Level] == 0 : !BitSet(Idx2.DecodeSubbandMasks[Level], Sb))
      continue;
    const subband& S = Sbs[Sb];
    if (Sb == 0 && !Coarsest)
    { // copy the low pass subband from the parent
      i8 NextLevel = Level + 1;
      v3i Brick3 = Ds.Brick3;
      v3i PBrick3 = Brick3 / Idx2.GroupBrick3;
      u64 PBrick = GetLinearBrick(Idx2, NextLevel, PBrick3);
      u64 PKey = GetBrickKey(NextLevel, PBrick);
      auto PbIt = Lookup(D->BrickPool.BrickTable, PKey);
      idx2_Assert(PbIt);
      {
        dprof_scope Ps(&DProfParent_);
        CopyFromParentV11(Idx2, S, Brick3, Valid3, PbIt.Val->Vol, &BVol);
      }
      v3i First3 = (Brick3 / Idx2.GroupBrick3) * Idx2.GroupBrick3;
      extent E = Crop(extent(First3, Idx2.GroupBrick3), extent(Idx2.NBricks3[Level]));
      if (Last(E) == Brick3)
      { // last child
        bool DeleteBrick = true;
        if (P.OutMode == params::out_mode::HashMap)
          DeleteBrick = !PbIt.Val->Significant;
        if (DeleteBrick)
        {
          Dealloc(PbIt.Val);
          Delete(&D->BrickPool.BrickTable, PKey);
        }
      }
      continue;
    }
    Ds.Subband = Sb;
    auto Result = DecodeSubbandV11(Idx2, D, Ds, CutDec, S, &BVol, Valid3, false);
    if (!Result)
      return Error(Result);
    Significant = Significant || Value(Result);
  }

  if (Significant)
  {
    auto It = Lookup(D->BrickPool.BrickTable, GetBrickKey(Level, Brick));
    if (It)
      It.Val->Significant = true;
  }
  {
    dprof_scope Ps(&DProfLift_);
    InverseBrickLift(&BVol, Valid3, LevelPasses(Idx2, Level), wavelet_kind(Idx2.WaveletKind));
  }
  return idx2_Error(idx2_err_code::NoError);
}



/* ------------------------------------------------------------------------------------------------
v1.1 with the global transform: decode level by level (coarsest first). On each level the bricks
covering the needed window are decoded into a level buffer, the low-pass positions are filled from
the coarser level, and the window is inverse transformed. The windows include a margin so that the
region that must be exact on each level is not affected by the window edges.
------------------------------------------------------------------------------------------------ */

struct level_window
{
  v3i Lo3, Hi3; // inclusive, in level coordinates
};


/* Collect the bricks of a level inside a brick extent, with their position inside their chunk */
static void
CollectBricks(const idx2_file& Idx2, i8 Level, const extent& BrickExt, std::vector<decode_state>* Out)
{
  v3i B3 = Idx2.BrickDims3 * Pow(Idx2.GroupBrick3, Level);
  extent Ext(From(BrickExt) * B3, Dims(BrickExt) * B3);
  Ext = Crop(Ext, extent(Idx2.Dims3));
  extent ExtentInBricks, ExtentInChunks, ExtentInFiles, VolExtentInBricks, VolExtentInChunks, VolExtentInFiles;
  ComputeExtentsForTraversal(Idx2, Ext, Level, &ExtentInBricks, &ExtentInChunks, &ExtentInFiles,
                             &VolExtentInBricks, &VolExtentInChunks, &VolExtentInFiles);
  idx2_FileTraverse(
    idx2_ChunkTraverse(
      idx2_BrickTraverse(
        decode_state Ds;
        Ds.BrickInChunk = Top.BrickInChunk;
        Ds.Level = Level;
        Ds.Brick3 = Top.BrickFrom3;
        Ds.Brick = GetLinearBrick(Idx2, Level, Top.BrickFrom3);
        Ds.Subband = 0;
        Out->push_back(Ds);
        ,
        64,
        Idx2.BricksOrderInChunk[Level],
        ChunkTop.ChunkFrom3 * Idx2.BricksPerChunk3s[Level],
        Idx2.BricksPerChunk3s[Level],
        ExtentInBricks,
        VolExtentInBricks);
      ,
      64,
      Idx2.ChunksOrderInFile[Level],
      FileTop.FileFrom3 * Idx2.ChunksPerFile3s[Level],
      Idx2.ChunksPerFile3s[Level],
      ExtentInChunks,
      VolExtentInChunks);
    , 64, Idx2.FilesOrder[Level], v3i(0), Idx2.NFiles3[Level], ExtentInFiles, VolExtentInFiles);
}


error<idx2_err_code>
DecodeV11Global(const idx2_file& Idx2, const params& P, buffer* OutBuf)
{
  timer DecodeTimer;
  StartTimer(&DecodeTimer);
  if (P.OutMode == params::out_mode::HashMap)
    return idx2_Error(idx2_err_code::NotSupportedInVersion, "--brick_map is not supported with the global transform\n");
  grid OutGrid = GetGrid(Idx2, P.DecodeExtent);
  mmap_volume OutVol;
  volume OutVolMem;
  idx2_CleanUp(if (P.OutMode == params::out_mode::RegularGridFile) { Unmap(&OutVol); });
  if (P.OutMode == params::out_mode::RegularGridFile)
  {
    metadata Met;
    memcpy(Met.Name, Idx2.Name, sizeof(Met.Name));
    memcpy(Met.Field, Idx2.Field, sizeof(Met.Field));
    Met.Dims3 = Dims(OutGrid);
    Met.DType = Idx2.DType;
    cstr OutFile = P.OutFile ? idx2_PrintScratch("%s/%s", P.OutDir, P.OutFile)
                             : idx2_PrintScratch("%s/%s-tolerance-%f.raw", P.OutDir, ToRawFileName(Met), P.DecodeTolerance);
    MapVolume(OutFile, Met.Dims3, Met.DType, &OutVol, map_mode::Write);
    printf("writing output volume to %s\n", OutFile);
  }
  else if (P.OutMode == params::out_mode::RegularGridMem)
  {
    OutVolMem.Buffer = *OutBuf;
    SetDims(&OutVolMem, Dims(OutGrid));
    OutVolMem.Type = Idx2.DType;
  }

  idx2_RAII(decode_data, D, Init(&D, &Idx2, &Mallocator()));
  idx2_PropagateIfError(LoadSigModel(Idx2));
  const bool Parallel = P.NThreads > 1;
  if (Parallel)
    D.ThreadPool.reset(P.NThreads);
  SetLiftThreads(P.NThreads);
  const f64 Tolerance = Max(Idx2.Tolerance, P.DecodeTolerance);
  const int CutDec = DecodeCutV11(Idx2, Tolerance);
  const wavelet_kind Kind = wavelet_kind(Idx2.WaveletKind);
  const int Axes = TransformAxes(Idx2);
  const i8 Lc = Idx2.NLevels - 1;
  const int Margin = 12; // lifting support of the inverse 9/7 (with boundary extension), with slack
  const v3i BD3 = Idx2.BrickDims3;
  /* float32 data at moderate precision: windows and lifting in single precision */
  /* (v1.2) at the encoded precision, the precision of the encoder's transform (the metadata keeps the
  tolerance and the range in f32: deciding again right at the threshold could differ) */
  const bool F32 = (IsV12(Idx2) && Idx2.F32Transform >= 0 && !(P.DecodeTolerance > Idx2.Tolerance))
                     ? Idx2.F32Transform == 1
                     : (Idx2.DType == dtype::float32 || (IsV12(Idx2) && Idx2.DType == dtype::float64)) &&
                         UseF32Transform(Tolerance, Idx2.ValueRange.Max - Idx2.ValueRange.Min,
                                         Idx2.DType == dtype::float64, IsV12(Idx2));
  const dtype WT = F32 ? dtype::float32 : dtype::float64;
  const i64 WBytes = F32 ? 4 : 8;

  /* level dims */
  stack_array<v3i, idx2_file::MaxLevels + 1> LD;
  LD[0] = Idx2.Dims3;
  for (int L = 1; L <= Lc; ++L)
    for (int A = 0; A < 3; ++A)
      LD[L][A] = (Axes & (1 << A)) ? (LD[L - 1][A] + 1) / 2 : LD[L - 1][A];

  /* the output level (resolution) */
  v3i Strd3 = Strd(OutGrid);
  int Sl = 31;
  for (int A = 0; A < 3; ++A)
    if (Axes & (1 << A))
      Sl = Min(Sl, int(Log2Floor(Strd3[A])));
  if (Sl == 31)
    Sl = 0;
  Sl = Min(Sl, int(Lc));
  auto Shift = [&](int A, int L) { return (Axes & (1 << A)) ? L : 0; };

  /* exact regions and decoding windows, per level */
  stack_array<level_window, idx2_file::MaxLevels + 1> Ex, Win;
  v3i OutFrom3 = From(OutGrid), OutLast3 = Last(OutGrid);
  const int SepAxes = Idx2.SeparableAxes;
  for (int A = 0; A < 3; ++A)
  {
    Ex[Sl].Lo3[A] = OutFrom3[A] >> Shift(A, Sl);
    Ex[Sl].Hi3[A] = Min(LD[Sl][A] - 1, OutLast3[A] >> Shift(A, Sl));
    if (SepAxes & (1 << A)) // the 1D transform along a separable axis needs the whole axis
    {
      Ex[Sl].Lo3[A] = 0;
      Ex[Sl].Hi3[A] = LD[Sl][A] - 1;
    }
  }
  for (int L = Sl + 1; L <= Lc; ++L)
    for (int A = 0; A < 3; ++A)
    {
      int S = Shift(A, 1);
      Ex[L].Lo3[A] = Max(0, (Ex[L - 1].Lo3[A] - Margin) >> S);
      Ex[L].Hi3[A] = Min(LD[L][A] - 1, (Ex[L - 1].Hi3[A] + Margin + S) >> S);
    }
  for (int L = Sl; L <= Lc; ++L)
    for (int A = 0; A < 3; ++A)
    {
      if (L == Lc)
      {
        Win[L].Lo3[A] = 0;
        Win[L].Hi3[A] = LD[L][A] - 1;
        continue;
      }
      int Lo = Max(0, Ex[L].Lo3[A] - Margin), Hi = Min(LD[L][A] - 1, Ex[L].Hi3[A] + Margin);
      Win[L].Lo3[A] = (Lo / BD3[A]) * BD3[A];
      Win[L].Hi3[A] = Min(LD[L][A] - 1, (Hi / BD3[A] + 1) * BD3[A] - 1);
    }

  brick_volume Prev; // reconstructed level L+1 (window Win[L+1])
  v3i PrevLo3(0);
  for (int L = Lc; L >= Sl; --L)
  {
    const bool Coarsest = L == Lc;
    v3i WLo3 = Win[L].Lo3, WD3 = Win[L].Hi3 - Win[L].Lo3 + 1;
    brick_volume Cur;
    Resize(&Cur.Vol, WD3, WT, &Mallocator());
    {
      i64 Plane = i64(WD3.X) * WD3.Y;
      u8* Cz = (u8*)Cur.Vol.Buffer.Data;
      int NT = Max(1, P.NThreads);
#pragma omp parallel for num_threads(NT) schedule(dynamic) if (NT > 1)
      for (int Z = 0; Z < WD3.Z; ++Z)
        memset(Cz + Z * Plane * WBytes, 0, Plane * WBytes);
    }

    /* low pass positions from the coarser level */
    if (!Coarsest)
    {
      dprof_scope Ps(&DProfParent_);
      v3i S3(Shift(0, 1) ? 2 : 1, Shift(1, 1) ? 2 : 1, Shift(2, 1) ? 2 : 1);
      v3i PD3 = Dims(Prev.Vol);
      int NT = Max(1, P.NThreads);
      auto Fill = [&](auto* C, const auto* Pv) {
#pragma omp parallel for num_threads(NT) schedule(dynamic) if (NT > 1)
        for (int Z = 0; Z < WD3.Z; Z += S3.Z)
        {
          int Pz = (WLo3.Z + Z) / S3.Z - PrevLo3.Z;
          if (Pz < 0 || Pz >= PD3.Z)
            continue;
          for (int Y = 0; Y < WD3.Y; Y += S3.Y)
          {
            int Py = (WLo3.Y + Y) / S3.Y - PrevLo3.Y;
            if (Py < 0 || Py >= PD3.Y)
              continue;
            auto* Row = C + (i64(Z) * WD3.Y + Y) * WD3.X;
            const auto* PRow = Pv + (i64(Pz) * PD3.Y + Py) * PD3.X;
            for (int X = 0; X < WD3.X; X += S3.X)
            {
              int Px = (WLo3.X + X) / S3.X - PrevLo3.X;
              if (Px >= 0 && Px < PD3.X)
                Row[X] = PRow[Px];
            }
          }
        }
      };
      if (F32)
        Fill((f32*)Cur.Vol.Buffer.Data, (const f32*)Prev.Vol.Buffer.Data);
      else
        Fill((f64*)Cur.Vol.Buffer.Data, (const f64*)Prev.Vol.Buffer.Data);
      Dealloc(&Prev.Vol);
    }

    /* the bricks in the window */
    std::vector<decode_state> Bricks;
    extent BrickExt(WLo3 / BD3, (Win[L].Hi3 / BD3) - (WLo3 / BD3) + 1);
    CollectBricks(Idx2, i8(L), BrickExt, &Bricks);
    const array<subband>& Sbs = LevelSubbands(Idx2, L);
    std::atomic<int> Failed(0);
    auto DecodeOne = [&](decode_state Ds, bool Par) {
      v3i Origin3 = Ds.Brick3 * BD3;
      v3i Valid3 = Min(BD3, LD[L] - Origin3);
      /* the subbands are decoded straight into the window (where the low pass positions are already set and the
      others are zero; the bricks of the window do not overlap) */
      for (i8 Sb = 0; Sb < (i8)Size(Sbs); ++Sb)
      {
        if (Sb == 0 && !Coarsest)
          continue;
        Ds.Subband = Sb;
        auto Result = DecodeSubbandV11(Idx2, &D, Ds, CutDec, Sbs[Sb], &Cur.Vol, Valid3, Par, Origin3 - WLo3, &LD[L],
                                       Origin3);
        if (!Result)
          ++Failed;
      }
    };
    {
      dprof_scope Ps(&DProfBrick_);
      NewDecodeEpoch12();
      if (Parallel)
      {
        const i64 NB = i64(Bricks.size());
        const i64 Group = Max(i64(1), NB / (8 * i64(P.NThreads)));
        /* (v1.2) a task does not split a brick group (whose bricks are decoded in order) */
        const int Lbpc = Log2Ceil(Idx2.BricksPerChunk[L]), Gs = Idx2.BrickGroup;
        auto GroupId = [&](i64 I) {
          return std::make_pair(Bricks[I].Brick >> Lbpc, Bricks[I].BrickInChunk / Gs);
        };
        std::vector<i64> Starts;
        for (i64 G = 0; G < NB;)
        {
          Starts.push_back(G);
          i64 E = Min(NB, G + Group);
          while (IsV12(Idx2) && E < NB && GroupId(E) == GroupId(E - 1))
            ++E;
          G = E;
        }
        Starts.push_back(NB);
        std::vector<std::future<void>> Futures;
        for (size_t T = 0; T + 1 < Starts.size(); ++T)
          Futures.push_back(D.ThreadPool.submit([&, T]() {
            for (i64 I = Starts[T]; I < Starts[T + 1]; ++I)
              DecodeOne(Bricks[I], true);
          }));
        for (auto& F : Futures)
          F.get();
      }
      else
      {
        for (const decode_state& Ds : Bricks)
          DecodeOne(Ds, false);
      }
    }
    if (Failed > 0)
      return idx2_Error(idx2_err_code::ChunkNotFound, "failed to decode some bricks\n");

    /* inverse transform of the window */
    {
      dprof_scope Ps(&DProfLift_);
      InverseBrickLift(&Cur.Vol, WD3, LevelPasses(Idx2, L), Kind, Axes);
    }
    Prev = Cur;
    PrevLo3 = WLo3;
  }

  /* inverse transform along the separable axes */
  for (int A = 0; A < 3; ++A)
    if (SepAxes & (1 << A))
    {
      dprof_scope Ps(&DProfLift_);
      SeparableLift(false, &Prev.Vol, A, Idx2.SeparablePasses, Kind);
    }

  /* copy out (level Sl, window Win[Sl]) */
  if (P.OutMode == params::out_mode::RegularGridFile || P.OutMode == params::out_mode::RegularGridMem)
  {
    dprof_scope Ps(&DProfOut_);
    volume* OutputVol = P.OutMode == params::out_mode::RegularGridFile ? &OutVol.Vol : &OutVolMem;
    v3i F3 = From(OutGrid), N3 = Dims(OutGrid);
    v3i SF3, SS3;
    for (int A = 0; A < 3; ++A)
    {
      SF3[A] = (F3[A] >> Shift(A, Sl)) - PrevLo3[A];
      SS3[A] = Max(1, Strd3[A] >> Shift(A, Sl));
    }
    int NT = Max(1, P.NThreads);
    int NS = Min(N3.Z, NT * 4);
#pragma omp parallel for num_threads(NT) schedule(dynamic) if (NT > 1)
    for (int I = 0; I < NS; ++I)
    { // slabs of output z planes in parallel
      int Z0 = int(i64(N3.Z) * I / NS), Z1 = int(i64(N3.Z) * (I + 1) / NS);
      if (Z1 <= Z0)
        continue;
      grid Src(SF3 + v3i(0, 0, Z0 * SS3.Z), v3i(N3.X, N3.Y, Z1 - Z0), SS3);
      grid Dst(v3i(0, 0, Z0), v3i(N3.X, N3.Y, Z1 - Z0), v3i(1));
      const f64 C = Idx2.Center;
      if (F32 && OutputVol->Type == dtype::float32)
        CopyGridGridRows<f32, f32>(Src, Prev.Vol, Dst, OutputVol, C);
      else if (F32)
        CopyGridGridRows<f32, f64>(Src, Prev.Vol, Dst, OutputVol, C);
      else if (OutputVol->Type == dtype::float32)
        CopyGridGridRows<f64, f32>(Src, Prev.Vol, Dst, OutputVol, C);
      else
        CopyGridGridRows<f64, f64>(Src, Prev.Vol, Dst, OutputVol, C);
    }
  }
  Dealloc(&Prev.Vol);

  if (getenv("IDX2_PROF"))
    printf("dprof: exp %.3f locate %.3f tree %.3f scatter %.3f lift %.3f parent %.3f brick %.3f out %.3f\n",
           DProfExp_, DProfLocate_, DProfTree_, DProfScatter_, DProfLift_, DProfParent_, DProfBrick_, DProfOut_);
  printf("total decode time   = %f\n", Seconds(ElapsedTime(&DecodeTimer)));
  printf("total bytes decoded = %" PRIi64 "\n", D.BytesDecoded_.load() / 8);
  return idx2_Error(err_code::NoError);
}



error<idx2_err_code>
V12DecodeJob(const idx2_file& Idx2, const params& P, v12_decode_job* J)
{
  if (!IsV12(Idx2) || !Idx2.GlobalTransform || Idx2.BitPlanesPerChunk != 1)
    return idx2_Error(idx2_err_code::NotSupportedInVersion, "external v1.2 decoding: global transform, 1 plane per chunk\n");
  const auto T0 = std::chrono::steady_clock::now();
  idx2_RAII(decode_data, D, Init(&D, &Idx2, &Mallocator()));
  idx2_PropagateIfError(LoadSigModel(Idx2));
  const f64 Tolerance = Max(Idx2.Tolerance, P.DecodeTolerance);
  J->CutDec = DecodeCutV11(Idx2, Tolerance);
  const int Bpc = Idx2.BitPlanesPerChunk, Gs = Idx2.BrickGroup;
  const i8 Lc = Idx2.NLevels - 1;
  J->Bytes.clear();
  J->Units.clear();
  J->TaskUnit0.assign(1, 0);
  J->TaskKey0.assign(1, 0);
  J->TaskKeyHi.clear();
  J->TaskKeyLo.clear();
  J->KeyOff.clear();
  J->KeyBit.clear();
  /* 1. the tasks and the chunks they need (from the exponents) */
  struct chunk_ref
  {
    i8 Level, Subband;
    i16 Key;
    u64 Brick;
    const u8* Data = nullptr;
    i64 Bytes = 0;
    std::vector<i64> GroupBits;
    u64 Off = 0;
  };
  std::vector<chunk_ref> Chunks;
  std::map<std::tuple<int, int, int, u64>, int> ChunkId; // (level, subband, key, chunk)
  std::vector<int> EntryChunk, EntryGroup;              // per key entry: the chunk (-1: none), the brick group
  for (i8 L = 0; L <= Lc; ++L)
  {
    std::vector<decode_state> Bricks;
    CollectBricks(Idx2, L, extent(v3i(0), Idx2.NBricks3[L]), &Bricks);
    const int Lbpc = Log2Ceil(Idx2.BricksPerChunk[L]);
    const array<subband>& Sbs = LevelSubbands(Idx2, L);
    auto Gid = [&](size_t K) { return std::make_pair(Bricks[K].Brick >> Lbpc, Bricks[K].BrickInChunk / Gs); };
    for (i8 Sb = 0; Sb < (i8)Size(Sbs); ++Sb)
    {
      if (Sb == 0 && L != Lc)
        continue;
      for (size_t I = 0; I < Bricks.size();)
      {
        size_t E = I + 1;
        while (E < Bricks.size() && Gid(E) == Gid(I))
          ++E;
        auto Er = ReadChunkExponents(Idx2, &D, Bricks[I].Brick, L, Sb);
        if (!Er)
          return Error(Er);
        const u16* Ex = (const u16*)Value(Er)->ChunkExpStream.Stream.Data;
        int KeyHi = -32768, KeyLo = 32767;
        bool Need[128] = {};
        for (size_t K = I; K < E; ++K)
        {
          v12_decode_job::unit Un;
          Un.Level = L;
          Un.Subband = Sb;
          Un.Brick3 = Bricks[K].Brick3;
          Un.V = Ex[Bricks[K].BrickInChunk];
          J->Units.push_back(Un);
          if (!Un.V)
            continue;
          const int TopAbs = Idx2.MinBitPlane - 1 + Un.V, CutAbs = Max(Idx2.MinBitPlane, TopAbs - 61);
          const int LowKey = PlaneKey(Max(J->CutDec, CutAbs), Bpc), LowAbs = Max(CutAbs, LowKey * Bpc - 1024);
          if (LowAbs > TopAbs)
            continue;
          const int TopKey = PlaneKey(TopAbs, Bpc);
          KeyHi = Max(KeyHi, TopKey);
          KeyLo = Min(KeyLo, LowKey);
          for (int Key = LowKey; Key <= TopKey; ++Key)
            Need[Key & 127] = true;
        }
        if (KeyHi < KeyLo)
          KeyHi = KeyLo = 0;
        else if (KeyHi - KeyLo >= 128)
          return idx2_Error(idx2_err_code::NotSupportedInVersion, "a brick group spans more than 128 plane keys\n");
        J->TaskKeyHi.push_back(i16(KeyHi));
        J->TaskKeyLo.push_back(i16(KeyLo));
        for (int Key = KeyHi; Key >= KeyLo; --Key)
        {
          int C = -1;
          if (Need[Key & 127])
          {
            const auto Id = std::make_tuple(int(L), int(Sb), Key, Bricks[I].Brick >> Lbpc);
            auto It = ChunkId.find(Id);
            if (It == ChunkId.end())
            {
              C = int(Chunks.size());
              chunk_ref Cr;
              Cr.Level = L;
              Cr.Subband = Sb;
              Cr.Key = i16(Key);
              Cr.Brick = Bricks[I].Brick;
              Chunks.push_back(std::move(Cr));
              ChunkId[Id] = C;
            }
            else
              C = It->second;
          }
          EntryChunk.push_back(C);
          EntryGroup.push_back(Bricks[I].BrickInChunk / Gs);
        }
        J->TaskUnit0.push_back(i32(J->Units.size()));
        J->TaskKey0.push_back(i32(EntryChunk.size()));
        I = E;
      }
    }
  }
  const auto T1 = std::chrono::steady_clock::now();
  /* 2. the chunks (read and parsed in parallel; the decode data keeps them) */
  const int NT = P.NThreads > 1 ? P.NThreads : Min(16, omp_get_num_procs());
  std::atomic<int> Failed{ -1 };
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
  for (int C = 0; C < int(Chunks.size()); ++C)
  {
    chunk_ref& Cr = Chunks[size_t(C)];
    auto Rr = ParallelReadChunk(Idx2, &D, Cr.Brick, Cr.Level, Cr.Subband, Cr.Key);
    if (!Rr)
    {
      Failed = C;
      continue;
    }
    const chunk_cache Cc = Value(Rr);
    Cr.Data = Cc.ChunkStream.Stream.Data;
    Cr.Bytes = Size(Cc.ChunkStream.Stream);
    Cr.GroupBits.assign(Begin(Cc.GroupBits), End(Cc.GroupBits));
  }
  if (Failed >= 0)
    return idx2_Error(idx2_err_code::ChunkNotFound);
  const auto T2 = std::chrono::steady_clock::now();
  /* 3. the chunks' bytes in one buffer (8-aligned, zeros at the end); the entries */
  u64 Tot = 0;
  for (chunk_ref& Cr : Chunks)
  {
    Cr.Off = Tot;
    Tot += (u64(Cr.Bytes) + 7) / 8 * 8;
  }
  J->NBytes = size_t(Tot) + 16;
  if (J->AllocBytes)
    J->BytesPtr = J->AllocBytes(J->NBytes);
  else
  {
    J->Bytes.resize(J->NBytes);
    J->BytesPtr = J->Bytes.data();
  }
  if (!J->BytesPtr)
    return idx2_Error(idx2_err_code::OutOfMemory);
#pragma omp parallel for num_threads(NT) schedule(dynamic, 4) if (NT > 1)
  for (int C = 0; C < int(Chunks.size()); ++C)
  {
    const chunk_ref& Cr = Chunks[size_t(C)];
    u8* Dst = J->BytesPtr + Cr.Off;
    if (Cr.Bytes)
      memcpy(Dst, Cr.Data, size_t(Cr.Bytes));
    memset(Dst + Cr.Bytes, 0, size_t((u64(Cr.Bytes) + 7) / 8 * 8 - u64(Cr.Bytes)));
  }
  memset(J->BytesPtr + Tot, 0, 16);
  J->KeyOff.resize(EntryChunk.size());
  J->KeyBit.resize(EntryChunk.size());
  for (size_t K = 0; K < EntryChunk.size(); ++K)
  {
    const int C = EntryChunk[K];
    J->KeyOff[K] = C >= 0 ? Chunks[size_t(C)].Off : 0;
    J->KeyBit[K] = -1;
    if (C >= 0 && EntryGroup[K] < int(Chunks[size_t(C)].GroupBits.size()))
      J->KeyBit[K] = Chunks[size_t(C)].GroupBits[size_t(EntryGroup[K])];
  }
  if (getenv("IDX2GPU_V12PROF"))
  {
    const auto T3 = std::chrono::steady_clock::now();
    auto Ms = [](auto A, auto B) { return std::chrono::duration<double, std::milli>(B - A).count(); };
    fprintf(stderr, "v12job: tasks %.3f ms, %zu chunks read (%d threads) %.3f ms, %.1f MB assembled %.3f ms\n",
            Ms(T0, T1), Chunks.size(), NT, Ms(T1, T2), double(Tot) / 1048576.0, Ms(T2, T3));
  }
  return idx2_Error(idx2_err_code::NoError);
}


/* TODO: dealloc chunks after we are done with them */
error<idx2_err_code>
Decode(const idx2_file& Idx2, const params& P, buffer* OutBuf)
{
  NewDecodeEpoch12();
  idx2_PropagateIfError(LoadSigModel(Idx2));
  if (IsV11(Idx2) && Idx2.GlobalTransform)
    return DecodeV11Global(Idx2, P, OutBuf);
  timer DecodeTimer;
  StartTimer(&DecodeTimer);
  // TODO: we should add a --effective-mask
  grid OutGrid = GetGrid(Idx2, P.DecodeExtent);
  mmap_volume OutVol;
  volume OutVolMem;
  idx2_CleanUp(if (P.OutMode == params::out_mode::RegularGridFile) { Unmap(&OutVol); });

  if (P.OutMode == params::out_mode::RegularGridFile)
  {
    metadata Met;
    memcpy(Met.Name, Idx2.Name, sizeof(Met.Name));
    memcpy(Met.Field, Idx2.Field, sizeof(Met.Field));
    Met.Dims3 = Dims(OutGrid);
    Met.DType = Idx2.DType;
    //  printf("zfp decode time = %f\n", DecodeTime_);
    cstr OutFile = P.OutFile ? idx2_PrintScratch("%s/%s", P.OutDir, P.OutFile)
                             : idx2_PrintScratch("%s/%s-tolerance-%f.raw", P.OutDir, ToRawFileName(Met), P.DecodeTolerance);
    //    idx2_RAII(mmap_volume, OutVol, (void)OutVol, Unmap(&OutVol));
    MapVolume(OutFile, Met.Dims3, Met.DType, &OutVol, map_mode::Write);
    printf("writing output volume to %s\n", OutFile);
  }
  else if (P.OutMode == params::out_mode::RegularGridMem)
  {
    OutVolMem.Buffer = *OutBuf;
    SetDims(&OutVolMem, Dims(OutGrid));
    OutVolMem.Type = Idx2.DType;
  }

  const int BrickBytes = Prod(Idx2.BrickDimsExt3) * sizeof(f64);
  // TODO: make the free list allocator threadsafe
  //BrickAlloc_ = free_list_allocator(BrickBytes);
  // TODO: move the decode_data into idx2_file itself
  //idx2_RAII(decode_data, D, Init(&D, &BrickAlloc_));
  idx2_RAII(decode_data, D, Init(&D, &Idx2, &Mallocator())); // for now the allocator seems not a bottleneck
  //  D.QualityLevel = Dw->GetQuality();
  f64 Tolerance = Max(Idx2.Tolerance, P.DecodeTolerance);
  //  i64 CountZeroes = 0;

  decode_state Ds;
  idx2_InclusiveForBackward (i8, Level, Idx2.NLevels - 1, 0)
  {
    if (Idx2.DecodeSubbandMasks[Level] == 0)
      break;

    extent Ext = P.DecodeExtent;                  // this is in unit of samples
    v3i B3, Bf3, Bl3, C3, Cf3, Cl3, F3, Ff3, Fl3; // Brick dimensions, brick first, brick last
    B3 = Idx2.BrickDims3 * Pow(Idx2.GroupBrick3, Level);
    C3 = Idx2.BricksPerChunk3s[Level] * B3;
    F3 = C3 * Idx2.ChunksPerFile3s[Level];

    Bf3 = From(Ext) / B3;
    Bl3 = Last(Ext) / B3;
    Cf3 = From(Ext) / C3;
    Cl3 = Last(Ext) / C3;
    Ff3 = From(Ext) / F3;
    Fl3 = Last(Ext) / F3;

    extent ExtentInBricks(Bf3, Bl3 - Bf3 + 1);
    extent ExtentInChunks(Cf3, Cl3 - Cf3 + 1);
    extent ExtentInFiles(Ff3, Fl3 - Ff3 + 1);

    extent VolExt(Idx2.Dims3);
    v3i Vbf3, Vbl3, Vcf3, Vcl3, Vff3, Vfl3; // VolBrickFirst, VolBrickLast
    Vbf3 = From(VolExt) / B3;
    Vbl3 = Last(VolExt) / B3;
    Vcf3 = From(VolExt) / C3;
    Vcl3 = Last(VolExt) / C3;
    Vff3 = From(VolExt) / F3;
    Vfl3 = Last(VolExt) / F3;

    extent VolExtentInBricks(Vbf3, Vbl3 - Vbf3 + 1);
    extent VolExtentInChunks(Vcf3, Vcl3 - Vcf3 + 1);
    extent VolExtentInFiles(Vff3, Vfl3 - Vff3 + 1);

    idx2_FileTraverse(
      //      u64 FileAddr = FileTop.Address;
      //      idx2_Assert(FileAddr == GetLinearFile(Idx2, Level, FileTop.FileFrom3));
      idx2_ChunkTraverse(
        //        u64 ChunkAddr = (FileAddr * Idx2.ChunksPerFiles[Level]) + ChunkTop.Address;
        //        idx2_Assert(ChunkAddr == GetLinearChunk(Idx2, Level, ChunkTop.ChunkFrom3));
        //D.ChunkInFile = ChunkTop.ChunkInFile;
        idx2_BrickTraverse(
          Ds.BrickInChunk = Top.BrickInChunk;
          //          u64 BrickAddr = (ChunkAddr * Idx2.BricksPerChunks[Level]) + Top.Address;
          //          idx2_Assert(BrickAddr == GetLinearBrick(Idx2, Level, Top.BrickFrom3));
          brick_volume BVol;
          dprof_scope AllScope(&DProfAll_);
          Resize(&BVol.Vol, Idx2.BrickDimsExt3, dtype::float64, D.Alloc);
          // TODO: for progressive decompression, copy the data from BrickTable to BrickVol
          Fill(idx2_Range(f64, BVol.Vol), 0.0); // TODO: use memset
          Ds.Level = Level;
          Ds.Brick3 = Top.BrickFrom3;
          Ds.Brick = GetLinearBrick(Idx2, Level, Top.BrickFrom3);
          //printf("level = %d brick = %llu\n", Level, D.Brick[Level]);
          u64 BrickKey = GetBrickKey(Level, Ds.Brick);
          auto BrickIt = Insert(&D.BrickPool.BrickTable, BrickKey, BVol);
          // TODO: pass the brick iterator into the DecodeBrick function to avoid one extra lookup
          /* --------------- Decode the brick --------------- */
          if (IsV11(Idx2))
          {
            dprof_scope Ps(&DProfBrick_);
            idx2_PropagateIfError(DecodeBrickV11(Idx2, P, &D, Ds, Tolerance));
          }
          else
          {
            idx2_PropagateIfError(DecodeBrick(Idx2, P, &D, Ds, Tolerance));
          }
          // Copy the samples out to the output buffer (or file)
          // The Idx2.DecodeSubbandMasks[Level - 1] == 0 means that no subbands on the next level
          // will be decoded, so we can now just copy the result out
          /* -------------------- Copy wavelet inverse transform samples to the output --------------- */
          if (Level == 0 || Idx2.DecodeSubbandMasks[Level - 1] == 0)
          {// TODO: the 1 << level is only true for 1 transform pass per level
            grid BrickGrid(Top.BrickFrom3 * B3, Idx2.BrickDims3, v3i(1 << Level));
            grid OutBrickGrid = Crop(OutGrid, BrickGrid);
            grid BrickGridLocal = Relative(OutBrickGrid, BrickGrid);
            if (P.OutMode == params::out_mode::RegularGridFile ||
                P.OutMode == params::out_mode::RegularGridMem)
            {
              auto OutputVol = P.OutMode == params::out_mode::RegularGridFile ? &OutVol.Vol : &OutVolMem;
              auto CopyFunc = OutputVol->Type == dtype::float32 ? (CopyGridGridRows<f64, f32>)
                                                                : (CopyGridGridRows<f64, f64>);
              dprof_scope Ps(&DProfOut_);
              CopyFunc(BrickGridLocal, BVol.Vol, Relative(OutBrickGrid, OutGrid), OutputVol, 0.0);
              Dealloc(&BVol);
              Delete(&D.BrickPool.BrickTable, BrickKey);
            }
            else if (P.OutMode == params::out_mode::HashMap)
            {
              //printf("deleting\n");
              if (!BrickIt.Val->Significant)
              {
                Dealloc(&BVol);
                // TODO: can we delete straight from the iterator?
                Delete(&D.BrickPool.BrickTable, BrickKey);
              }
            }
          },
          64,
          Idx2.BricksOrderInChunk[Level],
          ChunkTop.ChunkFrom3 * Idx2.BricksPerChunk3s[Level],
          Idx2.BricksPerChunk3s[Level],
          ExtentInBricks,
          VolExtentInBricks);
        ,
        64,
        Idx2.ChunksOrderInFile[Level],
        FileTop.FileFrom3 * Idx2.ChunksPerFile3s[Level],
        Idx2.ChunksPerFile3s[Level],
        ExtentInChunks,
        VolExtentInChunks);
      , 64, Idx2.FilesOrder[Level], v3i(0), Idx2.NFiles3[Level], ExtentInFiles, VolExtentInFiles);
  } // end level loop

  if (P.OutMode == params::out_mode::HashMap)
  {
    PrintStatistics(&D.BrickPool);
    ComputeBrickResolution(&D.BrickPool);
    WriteBricks(&D.BrickPool, "bricks");
  }

  void PrintDecCycles();
  if (getenv("IDX2_PROF"))
    PrintDecCycles();
  if (getenv("IDX2_PROF"))
    printf("dprof: exp %.3f locate %.3f tree %.3f scatter %.3f lift %.3f parent %.3f brick %.3f out %.3f all %.3f\n",
           DProfExp_, DProfLocate_, DProfTree_, DProfScatter_, DProfLift_, DProfParent_, DProfBrick_, DProfOut_, DProfAll_);
  printf("total decode time   = %f\n", Seconds(ElapsedTime(&DecodeTimer)));
  printf("io time             = %f\n", Seconds(D.DecodeIOTime_.load()));
  printf("data movement time  = %f\n", Seconds(D.DataMovementTime_.load()));
  printf("exp   bytes read    = %" PRIi64 "\n", D.BytesExps_.load());
  printf("data  bytes read    = %" PRIi64 "\n", D.BytesData_.load());
  printf("total bytes read    = %" PRIi64 "\n", D.BytesExps_.load() + D.BytesData_.load());
  printf("total bytes decoded = %" PRIi64 "\n", D.BytesDecoded_.load() / 8);
  printf("final size of brick hashmap = %" PRIi64 "\n", Size(D.BrickPool.BrickTable));
  printf("number of significant blocks = %" PRIi64 "\n", D.NSignificantBlocks.load());
  printf("number of insignificant subbands = %" PRIi64 "\n", D.NInsignificantSubbands.load());

  return idx2_Error(err_code::NoError);
}

/*
* The structure of a chunk:
* A
* B
* C
* D
*
* A : varint = number of bricks in the chunk
* B : buffer = (unary encoded) delta stream that encodes which bricks are present
* C : buffer = size (in bytes) of each brick
* D : buffer = compressed data for each brick
*/
void
DecompressChunk(bitstream* ChunkStream, chunk_cache* ChunkCache, u64 ChunkAddress, int L)
{
  (void)L;
  u64 Brk = ((ChunkAddress >> 18) & 0x3FFFFFFFFFFull);
  (void)Brk;
  /* (v1.1) a chunk that starts with a zero byte is zstd-compressed (see MaybeCompressChunk); the
  buffer may hold a few bytes past the chunk, so the frame size is looked up first */
  if (Size(ChunkStream->Stream) > 1 && ChunkStream->Stream.Data[0] == 0)
  {
    const byte* Src = ChunkStream->Stream.Data + 1;
    size_t SrcCap = size_t(Size(ChunkStream->Stream) - 1);
    size_t FrameBytes = ZSTD_findFrameCompressedSize(Src, SrcCap);
    unsigned long long RawBytes = ZSTD_getFrameContentSize(Src, SrcCap);
    idx2_Assert(!ZSTD_isError(FrameBytes) && RawBytes != ZSTD_CONTENTSIZE_ERROR &&
                RawBytes != ZSTD_CONTENTSIZE_UNKNOWN);
    bitstream Raw;
    InitWrite(&Raw, i64(RawBytes) + 8); // zero padding: the bit readers refill 8 bytes at a time
    size_t Got = ZSTD_decompress(Raw.Stream.Data, size_t(RawBytes), Src, FrameBytes);
    idx2_Assert(!ZSTD_isError(Got) && Got == RawBytes);
    (void)Got;
    memset(Raw.Stream.Data + RawBytes, 0, size_t(Size(Raw.Stream)) - size_t(RawBytes));
    Dealloc(ChunkStream);
    *ChunkStream = Raw;
  }
  InitRead(ChunkStream, ChunkStream->Stream);
  int NBricks = (int)ReadVarByte(ChunkStream);
  idx2_Assert(NBricks > 0);

  /* decompress and store the brick ids */
  u64 Brick = ReadVarByte(ChunkStream);
  Resize(&ChunkCache->Bricks, NBricks);
  ChunkCache->Bricks[0] = Brick;
  idx2_For (int, I, 1, NBricks)
  {
    Brick += ReadUnary(ChunkStream) + 1;
    ChunkCache->Bricks[I] = Brick;
    idx2_Assert(Brk == (Brick >> L));
  }

  Resize(&ChunkCache->BrickOffsets, NBricks);
  /* decompress and store the brick sizes */
  i32 BrickSize = 0;
  SeekToNextByte(ChunkStream);
  ChunkCache->BrickOffsets[0] = 0;
  idx2_For (int, I, 1, Size(ChunkCache->BrickOffsets))
  {
    ChunkCache->BrickOffsets[I] = (BrickSize += (i32)ReadVarByte(ChunkStream));
  }
  ReadVarByte(ChunkStream); // the size of the last brick (ignored here)
  idx2_ForEach (BrickSzIt, ChunkCache->BrickOffsets)
    *BrickSzIt += (i32)Size(*ChunkStream);
  ChunkCache->ChunkStream = *ChunkStream;
}


} // namespace idx2

