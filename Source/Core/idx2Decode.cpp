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
#include "idx2BrickCoder.h"
#include "idx2Container12.h"
#include "idx2Lookup.h"
#include "idx2Read.h"
#include "zstd/zstd.h"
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
Init(decode_data* D)
{
  Init(&D->FileCacheTable);
#if VISUS_IDX2
  Init(&D->FileCache);
#endif
}


void
Dealloc(decode_data* D)
{
  DeallocFileCacheTable(&D->FileCacheTable);
#if VISUS_IDX2
  Dealloc(&D->FileCache);
#endif
}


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


void
DecompressExponentChunk(const buffer& Input, chunk_exp_cache* Cache)
{
  DecodeExponentChunk12(Input.Data, Size(Input), &Cache->ChunkExpStream);
  Cache->NExps = i32((Size(Cache->ChunkExpStream.Stream) - 16) / 2);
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
  if (Idx2.SigModel)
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


/* Undo the optional zstd stage of a chunk (it then starts with a zero byte) */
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



/* ------------------------------------------------------------------------------------------------
The coder (see idx2BrickCoder.h and idx2Container12.h)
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
           DProfParent_ = 0, DProfBrick_ = 0, DProfOut_ = 0;


/* The lowest absolute bit plane to decode for a given decode tolerance */
static int
DecodeCut(const idx2_file& Idx2, f64 Tolerance)
{
  if (!(Tolerance > Idx2.Tolerance))
    return Idx2.MinBitPlane;
  int Offset = Idx2.MinBitPlane - (Exponent(Idx2.Tolerance) - 1);
  return Max(Idx2.MinBitPlane, Exponent(Tolerance) - 1 + Offset);
}


int
DecodeOutputLevel(const idx2_file& Idx2, const grid& OutGrid)
{
  const int Axes = TransformAxes(Idx2);
  const v3i Strd3 = Strd(OutGrid);
  int Sl = 31;
  for (int A = 0; A < 3; ++A)
    if (Axes & (1 << A))
      Sl = Min(Sl, int(Log2Floor(Strd3[A])));
  if (Sl == 31)
    Sl = 0;
  return Min(Sl, int(Idx2.NLevels) - 1);
}


/* Per thread: where the next brick of a brick group continues in each bit plane chunk of a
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


/* decode the subband S of a brick (exponent V > 0), whose streams continue at the cursor (or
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
    DecodeSubbandTree(Ws, *T, SbValid3, i16(TopAbs), i16(CutAbs), i16(LowAbs), Bpc, Idx2.RecOffset,
                      Idx2.Rounding64 / 64.0, *Idx2.SigModel);
  }
  for (int Gr = 0; Gr < NGroups; ++Gr)
  {
    const int Slot = Keys[Gr] & 127;
    Cur->Tag[Slot] = Keys[Gr];
    Cur->Pos[Slot] = ReaderBitPos(Ws->Readers[Gr], Bases[Gr]);
  }
  return true;
}


/* Decode one subband of a brick into the decoding window BVol of its level (the brick starts at Origin3 in BVol,
at GlobalOrigin3 in the level array of dims LevelDims3). The bricks of a group are decoded in order: those before
this one are decoded (and dropped) first. Returns whether anything was decoded. */
static expected<bool, idx2_err_code>
DecodeSubband(const idx2_file& Idx2, decode_data* D, const decode_state& Ds, int CutDec, const subband& S, volume* BVol,
              const v3i& Valid3, bool Parallel, const v3i& Origin3, const v3i& LevelDims3, const v3i& GlobalOrigin3)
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

  { /* the bricks of a group are decoded in order: decode (and drop) those before this one first */
    dprof_scope* LocScope = new dprof_scope(&DProfLocate_);
    const int Gs = Idx2.BrickGroup;
    const v3i BD3 = Idx2.BrickDims3;
    const v3i NB3 = (LevelDims3 + BD3 - 1) / BD3;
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
        const v3i Valid3j = Min(BD3, LevelDims3 - Dj.Brick3 * BD3);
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
  const grid& G = S.Grid;
  v3i D3 = Dims(G);
  const subband_tree* T = GetSubbandTree(D3);
  v3i SbValid3 = SubbandValidDims(G, Valid3);
  dprof_scope ScatterScope(&DProfScatter_);

  /* scatter to the brick (which starts at Origin3 in BVol), the destination in raster order (rows), read from tree
  order through the inverse table (Vals fits in L1: cheaper than writing the destination at the tree's scattered
  positions); multiplications by the reciprocal weights (a division per value was most of this loop's time) */
  f64 Wbuf[3][256];
  f64* W3[3] = { Wbuf[0], Wbuf[1], Wbuf[2] };
  SubbandAxisWeightsGlobal(Ds.Level, S, Idx2.BrickDims3, GlobalOrigin3, LevelDims3, W3, Idx2.SeparableAxes,
                           Idx2.SeparablePasses);
  f64 Rbuf[3][256];
  for (int A = 0; A < 3; ++A)
    for (int I = 0; I < D3[A]; ++I)
      Rbuf[A][I] = 1.0 / W3[A][I];
  const f64* Vals = Begin(Ws->Vals);
  v3i N3 = Dims(*BVol);
  v3i F3 = From(G) + Origin3, S3 = Strd(G);
  i64 Sx = S3.X, Sy = i64(S3.Y) * N3.X, Sz = i64(S3.Z) * N3.X * N3.Y;
  i64 Base = F3.X + i64(F3.Y) * N3.X + i64(F3.Z) * N3.X * N3.Y;
  /* BVol: the decoding window of the level (f32 or f64) */
  auto Scatter = [&](auto* Dst) {
    using real = std::remove_pointer_t<decltype(Dst)>;
    const u32* Inv = Begin(T->RasterLeaf);
    for (int Z = 0; Z < SbValid3.Z; ++Z)
      for (int Y = 0; Y < SbValid3.Y; ++Y)
      {
        real* Row = Dst + Base + Y * Sy + Z * Sz;
        const u32* InvRow = Inv + (i64(Z) * D3.Y + Y) * D3.X;
        const f64 Ry = Rbuf[1][Y], Rz = Rbuf[2][Z];
        for (int X = 0; X < SbValid3.X; ++X)
          Row[X * Sx] = real(Vals[InvRow[X]] * ((Rbuf[0][X] * Ry) * Rz));
      }
  };
  if (BVol->Type == dtype::float32)
    Scatter((f32*)BVol->Buffer.Data);
  else
    Scatter((f64*)BVol->Buffer.Data);
  return true;
}


/* ------------------------------------------------------------------------------------------------
The decoder: level by level (coarsest first). On each level the bricks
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
Decode(const idx2_file& Idx2, const params& P, buffer* OutBuf)
{
  NewDecodeEpoch12();
  idx2_PropagateIfError(LoadSigModel(Idx2));
  timer DecodeTimer;
  StartTimer(&DecodeTimer);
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

  idx2_RAII(decode_data, D, Init(&D));
  const bool Parallel = P.NThreads > 1;
  if (Parallel)
    D.ThreadPool.reset(P.NThreads);
  SetLiftThreads(P.NThreads);
  const f64 Tolerance = Max(Idx2.Tolerance, P.DecodeTolerance);
  const int CutDec = DecodeCut(Idx2, Tolerance);
  const int Axes = TransformAxes(Idx2);
  const i8 Lc = Idx2.NLevels - 1;
  const int Margin = 12; // lifting support of the inverse 9/7 (with boundary extension), with slack
  const v3i BD3 = Idx2.BrickDims3;
  /* moderate precision: windows and lifting in single precision. At the encoded precision, the precision of the
  encoder's transform (the metadata keeps the tolerance and the range in f32: deciding again right at the threshold
  could differ) */
  const bool F32 = (Idx2.F32Transform >= 0 && !(P.DecodeTolerance > Idx2.Tolerance))
                     ? Idx2.F32Transform == 1
                     : (Idx2.DType == dtype::float32 || Idx2.DType == dtype::float64) &&
                         UseF32Transform(Tolerance, Idx2.ValueRange.Max - Idx2.ValueRange.Min,
                                         Idx2.DType == dtype::float64, true);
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
  const int Sl = DecodeOutputLevel(Idx2, OutGrid);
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

  volume Prev; // reconstructed level L+1 (window Win[L+1])
  v3i PrevLo3(0);
  for (int L = Lc; L >= Sl; --L)
  {
    const bool Coarsest = L == Lc;
    v3i WLo3 = Win[L].Lo3, WD3 = Win[L].Hi3 - Win[L].Lo3 + 1;
    volume Cur;
    Resize(&Cur, WD3, WT, &Mallocator());
    {
      i64 Plane = i64(WD3.X) * WD3.Y;
      u8* Cz = (u8*)Cur.Buffer.Data;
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
      v3i PD3 = Dims(Prev);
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
        Fill((f32*)Cur.Buffer.Data, (const f32*)Prev.Buffer.Data);
      else
        Fill((f64*)Cur.Buffer.Data, (const f64*)Prev.Buffer.Data);
      Dealloc(&Prev);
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
        auto Result = DecodeSubband(Idx2, &D, Ds, CutDec, Sbs[Sb], &Cur, Valid3, Par, Origin3 - WLo3, LD[L], Origin3);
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
        /* a task does not split a brick group (whose bricks are decoded in order) */
        const int Lbpc = Log2Ceil(Idx2.BricksPerChunk[L]), Gs = Idx2.BrickGroup;
        auto GroupId = [&](i64 I) {
          return std::make_pair(Bricks[I].Brick >> Lbpc, Bricks[I].BrickInChunk / Gs);
        };
        std::vector<i64> Starts;
        for (i64 G = 0; G < NB;)
        {
          Starts.push_back(G);
          i64 E = Min(NB, G + Group);
          while (E < NB && GroupId(E) == GroupId(E - 1))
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
      InverseBrickLift(&Cur, WD3, LevelPasses(Idx2, L), Axes);
    }
    Prev = Cur;
    PrevLo3 = WLo3;
  }

  /* inverse transform along the separable axes */
  for (int A = 0; A < 3; ++A)
    if (SepAxes & (1 << A))
    {
      dprof_scope Ps(&DProfLift_);
      SeparableLift(false, &Prev, A, Idx2.SeparablePasses);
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
        CopyGridGridRows<f32, f32>(Src, Prev, Dst, OutputVol, C);
      else if (F32)
        CopyGridGridRows<f32, f64>(Src, Prev, Dst, OutputVol, C);
      else if (OutputVol->Type == dtype::float32)
        CopyGridGridRows<f64, f32>(Src, Prev, Dst, OutputVol, C);
      else
        CopyGridGridRows<f64, f64>(Src, Prev, Dst, OutputVol, C);
    }
  }
  Dealloc(&Prev);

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
  if (Idx2.BitPlanesPerChunk != 1)
    return idx2_Error(idx2_err_code::NotSupportedInVersion, "external decoding: 1 plane per chunk only\n");
  const auto T0 = std::chrono::steady_clock::now();
  idx2_RAII(decode_data, D, Init(&D));
  idx2_PropagateIfError(LoadSigModel(Idx2));
  const f64 Tolerance = Max(Idx2.Tolerance, P.DecodeTolerance);
  J->CutDec = DecodeCut(Idx2, Tolerance);
  const extent Ext = Dims(P.DecodeExtent) == v3i(0) ? extent(Idx2.Dims3) : P.DecodeExtent;
  J->OutLevel = DecodeOutputLevel(Idx2, GetGrid(Idx2, Ext));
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
  for (i8 L = i8(J->OutLevel); L <= Lc; ++L) // (the finer levels are not needed at the output resolution)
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
      /* the groups of a chunk are consecutive: its exponents and its plane chunks' ids are looked up once per chunk
      (CurC[Key & 127]: the id of plane key CurKey[Key & 127] of the current chunk, -1: not looked up yet) */
      u64 CurChunk = ~u64(0);
      const u16* Ex = nullptr;
      int CurC[128], CurKey[128];
      for (size_t I = 0; I < Bricks.size();)
      {
        size_t E = I + 1;
        while (E < Bricks.size() && Gid(E) == Gid(I))
          ++E;
        if ((Bricks[I].Brick >> Lbpc) != CurChunk)
        {
          auto Er = ReadChunkExponents(Idx2, &D, Bricks[I].Brick, L, Sb);
          if (!Er)
            return Error(Er);
          Ex = (const u16*)Value(Er)->ChunkExpStream.Stream.Data;
          CurChunk = Bricks[I].Brick >> Lbpc;
          for (int K = 0; K < 128; ++K)
            CurC[K] = -1;
        }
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
          if (Need[Key & 127] && CurC[Key & 127] >= 0 && CurKey[Key & 127] == Key)
            C = CurC[Key & 127];
          else if (Need[Key & 127])
          {
            const auto Id = std::make_tuple(int(L), int(Sb), Key, CurChunk);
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
            CurC[Key & 127] = C;
            CurKey[Key & 127] = Key;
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


} // namespace idx2
