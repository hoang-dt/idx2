#pragma once

/* The idx2 GPU codec. Progressive off: stream v7 (Source/Core/idx2Stream.h, idx2V7Format.h), the same stream the CPU
codec (Source/Core/idx2V7Codec.h) writes and reads. Progressive on: the v1.2 files, coded and decoded on the GPU through
the low-level calls below (idx2GpuV12.h drives them). The transform, weights and quantizer are the CPU's (the same
plan: Source/Core/idx2Plan.h).

Data stay on the GPU: Compress takes a device array (float or double) and produces a device buffer;
Decompress the reverse. */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "../Core/idx2Stream.h"
#include "../Core/idx2Plan.h"
#include "../Core/idx2V7Codec.h"

namespace idx2gpu
{



struct codec_impl;

/* progressive (v1.2) decoding (DecodeV12 in idx2GpuV12.h builds it from the files): the layout, the
dequantization, the significance model and the work (v12_decode_job of idx2Decode.h: a task per brick subband, its
plane streams read forward or, the second brick of a pair, backward) */
struct v12_dec_desc
{
  int Dims[3] = { 0, 0, 0 };
  bool F64 = false;      // float64 samples
  bool F32 = true;       // the encoder's transform precision (F32Transform)
  int SepAxes = 0, SepPasses = 0, NLevels = 0, SepBrick = 0;
  int BrickDims[3] = { 0, 0, 0 };
  double Center = 0, RecOffset = 0;
  int Rounding64 = 0, MinBitPlane = 0, CutDec = 0;
  /* the model: per context (SigNCtxAll) codes or raw, the longest code, the decoding table's offset; the tables */
  const uint8_t* Has = nullptr;
  const uint8_t* MaxLen = nullptr;
  const uint32_t* TabOff = nullptr;
  const uint16_t* Tab = nullptr;
  size_t NTab = 0;
  int AnySign = 0, JointRef = 0;
  /* the chunks (8-aligned, 16 zero bytes at the end) */
  const uint8_t* Bytes = nullptr;
  size_t NBytes = 0;
  /* the units (bricks of a level's subband) in task order: level, subband (the CPU's index), brick, exponent */
  int NUnits = 0;
  const int8_t* ULevel = nullptr;
  const int8_t* USb = nullptr;
  const int* UBrick3 = nullptr; // x, y, z per unit
  const uint16_t* UV = nullptr;
  /* tasks: first unit (NTasks + 1), plane keys KeyHi .. KeyLo, first key entry (NTasks + 1); per key entry the
  chunk's offset in Bytes and the group's first bit (-1: none) */
  int NTasks = 0;
  const int* TaskUnit0 = nullptr;
  const int16_t* TaskKeyHi = nullptr;
  const int16_t* TaskKeyLo = nullptr;
  const int* TaskKey0 = nullptr;
  const uint64_t* KeyOff = nullptr;
  const int64_t* KeyBit = nullptr;
  int NKeys = 0;
  /* the output (DOut: OutDims samples): level OutLevel's reconstruction (the tasks hold no finer level), sampled at
  OutFrom + i * OutStrd (coordinates of that level; the full resolution along the axes the levels do not halve) */
  int OutLevel = 0;
  int OutFrom[3] = { 0, 0, 0 }, OutDims[3] = { 0, 0, 0 }, OutStrd[3] = { 1, 1, 1 };
};

class codec
{
public:
  codec();
  ~codec();
  /* Plan the layout for an array (x fastest). SepAxes: -1 = the CPU's automatic proposal. */
  bool Init(const int Dims[3], bool F64Input, int SepAxes = -1, int NLevels = 0);
  /* Compress a device array; returns the size of the compressed buffer (0 on error) and its device
  address (owned by the codec, valid until the next call) */
  size_t Compress(const void* DIn, double Tolerance, cudaStream_t S, const uint8_t** DOut);
  /* Decompress a buffer produced by Compress (the header is read from the device unless given) */
  bool Decompress(const uint8_t* DComp, size_t Bytes, void* DOut, cudaStream_t S,
                  const stream_header* Header = nullptr);
  /* Decompress a part of the volume (idx2V7Codec.h: a region at a resolution) into DOut, its output grid
  (idx2v7::PartGrid's dims): only the warps holding a brick of the part's windows are decoded */
  bool DecompressPart(const uint8_t* DComp, size_t Bytes, const idx2v7::part& P, void* DOut, cudaStream_t S,
                      const stream_header* Header = nullptr);
  const stream_header& Header() const;
  std::string Stats() const;
  std::string Error() const;

  /* progressive (v1.2) encoding, low level (EncodeV12 in idx2GpuV12.h drives it): the value range and the CPU's
  centre sample; the units of the CPU layout on the device (v5 pipeline); the masks of the model's sample (Cnt:
  host [2][contexts][257]); the units' records (EncodeSubbandV11's recorder format) in the given order (Off: per order
  position, the record offsets) */
  bool V12Stats(const void* DIn, const int Dims[3], bool F64, double* Lo, double* Hi, double* Mean, cudaStream_t S);
  bool V12Units(const void* DIn, const int Dims[3], bool F64, int SepAxes, int NLevels, int SepBrick, double Tolerance,
                int Cut, double Center, double Lo, double Hi, bool F32, cudaStream_t S);
  const host_plan& Plan() const;
  bool V12Count(const uint8_t* SampleH, int JR, int Signs, uint32_t* Cnt, cudaStream_t S);
  bool V12Code(const uint8_t* Has, const uint8_t* Len, const uint16_t* Code, int AnySign, int JointRef,
               const uint8_t* ULevel, const uint8_t* USb, const uint64_t* UBrick, const int* Order,
               std::vector<uint8_t>* Rec, std::vector<uint64_t>* Off, cudaStream_t S);
  /* progressive (v1.2) decoding into DOut (device, float or double samples); V12HostBuffer: a pinned buffer of at
  least N bytes for the chunks (owned by the codec, reused) */
  bool V12Decode(const v12_dec_desc& J, void* DOut, cudaStream_t S);
  uint8_t* V12HostBuffer(size_t N);

private:
  codec_impl* I;
};

} // namespace idx2gpu
