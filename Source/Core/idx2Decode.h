#pragma once

#include "Expected.h"
#include "HashTable.h"
#include "Volume.h"
#include "idx2Common.h"
#include "idx2Read.h"
#include "idx2SparseBricks.h"
#include "thread-pool/BS_thread_pool.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>


namespace idx2
{


/* ---------------------- TYPES ----------------------*/

struct decode_state
{
  brick_volume ParentBrick;
  v3i Brick3;
  u64 Brick;
  i32 BrickInChunk;
  i8 Level;
  i8 Subband;
};


struct decode_data
{
  allocator* Alloc = nullptr;
  file_cache_table FileCacheTable;
#if (VISUS_IDX2)
  file_cache FileCache; // if using openvisus, we need to cache only the chunks, not the files
#endif
  brick_pool BrickPool;
  BS::thread_pool ThreadPool;

  std::mutex FileCacheMutex;
  std::condition_variable ChunkLoaded; // signaled when a chunk has been decompressed
  std::mutex BrickPoolMutex;
  std::mutex Mutex;
  std::condition_variable AllTasksDone;
  i64 NTasks = 0;

  std::atomic<u64> DecodeIOTime_ = 0;
  std::atomic<u64> BytesExps_ = 0;
  std::atomic<u64> BytesData_ = 0;
  std::atomic<u64> BytesDecoded_ = 0;
  std::atomic<u64> DataMovementTime_ = 0;
  std::atomic<i64> NSignificantBlocks = 0;
  std::atomic<i64> NInsignificantSubbands = 0;
};


/* ---------------------- FUNCTIONS ----------------------*/

void
Init(decode_data* D, const idx2_file* Idx2, allocator* Alloc = nullptr);

void
Dealloc(decode_data* D);

void
DecompressChunk(bitstream* ChunkStream, chunk_cache* ChunkCache, u64 ChunkAddress, int L);

// TODO: return an error code?
error<idx2_err_code>
Decode(const idx2_file& Idx2, const params& P, buffer* OutBuf = nullptr);

error<idx2_err_code>
ParallelDecode(const idx2_file& Idx2, const params& P, buffer* OutBuf = nullptr);

void
DecompressBufZstd(const buffer& Input, buffer* Output);

/* v1.1 helpers shared by the serial and the parallel decoders (see idx2BrickCoder.h) */
int
DecodeCutV11(const idx2_file& Idx2, f64 Tolerance);

error<idx2_err_code>
DecodeV11Global(const idx2_file& Idx2, const params& P, buffer* OutBuf);

expected<bool, idx2_err_code>
DecodeSubbandV11(const idx2_file& Idx2, decode_data* D, const decode_state& Ds, int CutDec,
                 const subband& S, volume* BVol, const v3i& Valid3, bool Parallel,
                 const v3i& Origin3 = v3i(0), const v3i* LevelDims3 = nullptr,
                 const v3i& GlobalOrigin3 = v3i(0));

void
CopyFromParentV11(const idx2_file& Idx2, const subband& S, const v3i& Brick3, const v3i& Valid3,
                  const volume& PVol, volume* BVol);

void
DecompressBufZstd(const buffer& Input, bitstream* Output);

/* An exponent chunk as stored -> 16-bit exponents in Cache->ChunkExpStream (zstd for v1.1, range coded v1.2) */
void
DecompressExponentChunk(const idx2_file& Idx2, const buffer& Input, chunk_exp_cache* Cache);

/* (v1.2) a bit plane chunk as stored (possibly zstd-compressed) -> ChunkCache (stream and group offsets);
the exponent chunk of the same bricks tells which groups have streams */
void
DecompressChunk12(const idx2_file& Idx2, const chunk_exp_cache& Exps, i16 BpKey, bitstream* ChunkStream,
                  chunk_cache* ChunkCache);

/* (v1.2) load the significance model of a file (sig-coder 2: <dir>/<name>/<field>/model.bin) */
error<idx2_err_code>
LoadSigModel(const idx2_file& Idx2);

/* (v1.2) start a new decoding pass: the per-thread brick group cursors are reset */
void
NewDecodeEpoch12();

} // namespace idx2

