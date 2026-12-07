#pragma once

/*
Format 1.2 container (files of chunks, one chunk per level, subband, plane group and BricksPerChunk bricks;
see idx2BrickCoder.h for the coder):
- Exponent chunk (level, subband, BricksPerChunk bricks): varint N, then the N exponents (one per brick, in
  brick order) coded with an adaptive binary range coder.
- Bit plane chunk (level, subband, plane key, BricksPerChunk bricks): a marker byte (1; a zstd-compressed chunk
  starts with 0 instead), the bit offsets of the brick groups, then the streams of the bricks, bit-packed, in
  brick order. Which bricks have a stream in the chunk follows from their exponents (a brick subband with
  exponent V codes every plane group from its top plane down to its lowest plane), so the chunk stores neither
  the brick list nor per-brick sizes: only the size in bits of each group of BrickGroup consecutive bricks that
  has at least one stream in the chunk (Rice code, best parameter per chunk), except the last one. A decoder
  decodes the bricks of a group in order (a brick's stream starts where the previous one ended).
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


/* Rice code of the group sizes (all but the last group, which is implied) */
void
WriteGroupSizes12(bitstream* Bs, const u64* Sizes, int N);

void
ReadGroupSizes12(bitstream* Bs, u64* Sizes, int N);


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


/* The significance model (Huffman code lengths per context) <-> bytes (after decoding: FinishSigModel) */
void
EncodeSigModel12(const sig_model& M, std::vector<u8>* Out, u32 PriorHash);

/* (models whose contexts use the default model: Prior must be the default model with hash PriorHash) */
bool
DecodeSigModel12(const u8* In, i64 Bytes, sig_model* M, const sig_model* Prior = nullptr, u32 PriorHash = 0);


/* Append NBits bits (LSB first) from Data to a bitstream (which must have room) */
void
AppendBits(bitstream* Bs, const u8* Data, i64 NBits);


} // namespace idx2
