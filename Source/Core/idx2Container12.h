#pragma once

/*
Format 1.2 container (files of chunks, one chunk per level, subband, plane group and BricksPerChunk bricks;
see idx2BrickCoder.h for the coder):
- Exponent chunk (level, subband, BricksPerChunk bricks): varint N, then the N exponents (one per brick, in
  brick order) coded with an adaptive binary range coder.
- Bit plane chunk (level, subband, plane key, BricksPerChunk bricks): a marker byte (1; a zstd-compressed chunk
  starts with 0 instead), the sizes of the pairs of brick streams, then the pairs. Which bricks have a stream in
  the chunk follows from their exponents (a brick subband with exponent V codes every plane group from its top
  plane down to its lowest plane), so the chunk stores neither the brick list nor per-brick sizes. The streams, in
  brick order, form pairs (streams 0 and 1, 2 and 3, ...; the last pair may have one stream); the chunk stores the
  size in bits of every pair but the last (Rice code, best parameter per chunk). From the next byte on, the pairs
  follow each other bit-packed; in a pair the first stream is written forward from the pair's start and the second
  bit-reversed from the pair's end (its first bit is the pair's last bit), so every stream starts at a known
  position: a decoder reads any brick without the others. The last pair ends at the chunk's last bit (padding bits
  go between its two streams). Metadata `(brick-pairs 1)`; files of the older layout (groups of bricks decoded in
  order, `(brick-group N)`) are refused.
*/

#include "Common.h"
#include "BitStream.h"
#include "idx2BrickCoder.h"
#include <vector>


namespace idx2
{


/* exponent chunk: Exps[0 .. N-1] -> Out (bytes) */
void
EncodeExponentChunk12(const u16* Exps, i64 N, std::vector<u8>* Out);

/* exponent chunk -> 16-bit exponents (little endian) in Out (allocated here, readable with Read(&Out, 16)) */
void
DecodeExponentChunk12(const u8* In, i64 Bytes, bitstream* Out);


/* Rice code of the pair sizes (all but the last pair, which is implied) */
void
WritePairSizes12(bitstream* Bs, const u64* Sizes, int N);

void
ReadPairSizes12(bitstream* Bs, u64* Sizes, int N);


/* A bit plane chunk's body after its marker byte: the pair sizes, then (from the next byte) the pairs (see above).
Streams: N streams bit-packed back to back, Bits[I] bits each (readable 8 bytes past their end). Out must have room
for the sizes; it is grown for the streams. */
void
WritePairs12(bitstream* Out, const u8* Streams, const u64* Bits, i64 N);

/* Where the N streams of a chunk are (Bs: after the marker byte; ChunkBits: the chunk's size in bits): Pos[I] >= 0:
stream I starts at bit Pos[I]; < 0: it ends at bit ~Pos[I] (its first bit is bit ~Pos[I] - 1, read downwards). False
if the sizes do not fit in the chunk. */
bool
LocatePairs12(bitstream* Bs, i64 ChunkBits, i64 N, i64* Pos);

/* (a brick position of no stream) */
constexpr i64 NoStream12 = i64(~(u64(~0ull) >> 1)); // INT64_MIN


/* Whether a brick subband with exponent V (0 = empty) has a stream in the chunk of plane key Key */
idx2_Inline bool
HasPlaneStream12(int V, int MinBitPlane, int Bpc, int Key)
{
  if (V == 0)
    return false;
  const int TopAbs = MinBitPlane - 1 + V;
  const int CutAbs = TopAbs - 61 > MinBitPlane ? TopAbs - 61 : MinBitPlane;
  const int TopKey = (TopAbs + 1024) / Bpc, LowKey = (CutAbs + 1024) / Bpc;
  return LowKey <= Key && Key <= TopKey;
}

/* The exponents V that have a stream in the chunk of plane key Key (HasPlaneStream12) are those of [*Lo, *Hi] (none
if *Lo > *Hi): a brick's top key and its lowest key both grow with V */
idx2_Inline void
PlaneStreamRange12(int MinBitPlane, int Bpc, int Key, int* Lo, int* Hi)
{
  auto TopKey = [&](int V) { return (MinBitPlane - 1 + V + 1024) / Bpc; };
  auto LowKey = [&](int V) {
    const int TopAbs = MinBitPlane - 1 + V;
    return ((TopAbs - 61 > MinBitPlane ? TopAbs - 61 : MinBitPlane) + 1024) / Bpc;
  };
  int A = 1, B = 65536; // the first V >= 1 whose top key is >= Key (65536: none)
  while (A < B)
  {
    const int M = (A + B) / 2;
    if (TopKey(M) >= Key)
      B = M;
    else
      A = M + 1;
  }
  *Lo = A;
  A = 0, B = 65535; // the last V <= 65535 whose lowest key is <= Key (0: none)
  while (A < B)
  {
    const int M = (A + B + 1) / 2;
    if (LowKey(M) <= Key)
      A = M;
    else
      B = M - 1;
  }
  *Hi = A;
}


/* The significance model (Huffman code lengths per context) <-> bytes (after decoding: FinishSigModel) */
void
EncodeSigModel12(const sig_model& M, std::vector<u8>* Out, u32 PriorHash);

/* (models whose contexts use the default model: Prior must be the default model with hash PriorHash) */
bool
DecodeSigModel12(const u8* In, i64 Bytes, sig_model* M, const sig_model* Prior = nullptr, u32 PriorHash = 0);


/* Append NBits bits (LSB first) from Data to a bitstream (which must have room) */
void
AppendBits(bitstream* Bs, const u8* Data, i64 NBits);

/* Append the bits [From, From + NBits) of Data (readable 8 bytes past them), in order or reversed (the last first) */
void
AppendBitRange(bitstream* Bs, const u8* Data, i64 From, i64 NBits, bool Reversed);


} // namespace idx2
