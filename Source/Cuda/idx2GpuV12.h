#pragma once

/* Progressive (v1.2) encoding on the GPU: the files of the CPU format (bit plane chunks, model.bin, metadata) from a
device array. The units are coded on the GPU (the v5 pipeline with the CPU layout, then the v1.2 plane streams); the
host builds the significance model from the GPU's mask counts and writes the files with the CPU encoder's code. */

#include "idx2Gpu.h"

#include <string>

namespace idx2
{
struct idx2_file;
struct params;
} // namespace idx2

namespace idx2gpu
{

/* Idx2 set up as for the CPU encoder (SetParams / Finalize, separable axes chosen); DIn: the input on the device
(Idx2->DType). Sets Center, F32Transform, ValueRange, SigModel; writes model.bin, the chunks and the metadata. */
bool
EncodeV12(codec& C, const void* DIn, idx2::idx2_file* Idx2, const idx2::params& P, cudaStream_t S, std::string* Err);

/* Idx2 read from the metadata (Init); decodes the output grid of P (GetGrid(Idx2, P.DecodeExtent): the volume or a
region, at the resolution of the downsampling Init took from P) at precision P.DecodeTolerance into DOut (device,
Idx2->DType samples, Dims of the grid), as the CPU's Decode. A coarser resolution reads and decodes only the levels
it needs; a region is cut from the decoded level (the whole level is decoded). Times (ms, optional): reading the
chunks on the host, the GPU work. */
bool
DecodeV12(codec& C, const idx2::idx2_file& Idx2, const idx2::params& P, void* DOut, cudaStream_t S, std::string* Err,
          double* HostMs = nullptr, double* GpuMs = nullptr);

} // namespace idx2gpu
