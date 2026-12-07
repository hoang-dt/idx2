/* ------------------------------------------------------------------------------------------------
Version 6: frame and symbol helpers (see Source/Core/idx2V6.h), shared by KEncode5 (the histogram) and the v6
kernels (idx2GpuV6.cuh). Included by idx2Gpu.cu inside namespace idx2gpu.
------------------------------------------------------------------------------------------------ */

/* shared-memory sections start at 16-byte boundaries (the tree table has 8-byte fields) */
__host__ __device__ __forceinline__ size_t
V6Pad16(size_t B)
{
  return (B + 15) / 16 * 16;
}

/* nibble tables (shared memory): pext / pdep of a 4-bit value by a 4-bit mask, byte masks of 4 bits */
struct v6_bits
{
  uint8_t Pext[256]; // [mask * 16 + value]
  uint8_t Pdep[256]; // [mask * 16 + value]
  uint32_t Spread[16];
};

__device__ __forceinline__ void
V6BitsInit(v6_bits* T)
{
  for (int I = threadIdx.x; I < 256; I += blockDim.x)
  {
    const uint32_t M = uint32_t(I) >> 4, V = uint32_t(I) & 15u;
    uint32_t C = 0, E = 0;
    int J = 0;
    for (int K = 0; K < 4; ++K)
      if ((M >> K) & 1u)
      {
        C |= ((V >> K) & 1u) << J;
        E |= ((V >> J) & 1u) << K;
        ++J;
      }
    T->Pext[I] = uint8_t(C);
    T->Pdep[I] = uint8_t(E);
  }
  for (int I = threadIdx.x; I < 16; I += blockDim.x)
    T->Spread[I] = ((I & 1) ? 0xFFu : 0u) | ((I & 2) ? 0xFF00u : 0u) | ((I & 4) ? 0xFF0000u : 0u) | ((I & 8) ? 0xFF000000u : 0u);
}

__device__ __forceinline__ uint32_t
V6Pext8(const v6_bits& T, uint32_t M, uint32_t V)
{
  return uint32_t(T.Pext[((M & 15u) << 4) | (V & 15u)]) |
         (uint32_t(T.Pext[((M >> 4) << 4) | ((V >> 4) & 15u)]) << __popc(M & 15u));
}

__device__ __forceinline__ uint32_t
V6Pdep8(const v6_bits& T, uint32_t M, uint32_t X)
{
  return uint32_t(T.Pdep[((M & 15u) << 4) | (X & 15u)]) |
         (uint32_t(T.Pdep[((M >> 4) << 4) | ((X >> __popc(M & 15u)) & 15u)]) << 4);
}

/* bits of the bytes whose top bit is set (bytes 0..3 -> bits 0..3) */
__device__ __forceinline__ uint32_t V6Bits4(uint32_t M);

/* bits of the bytes whose top bit is set (bytes 0..3 -> bits 0..3) */
__device__ __forceinline__ uint32_t
V6Bits4(uint32_t M)
{
  return ((((M & 0x80808080u) >> 7) * 0x00204081u) >> 21) & 0xFu;
}

