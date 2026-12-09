/* ------------------------------------------------------------------------------------------------
Small bit helpers shared by the v7 kernels (idx2GpuV7.cuh: shared-memory sections) and the v1.2 kernels
(idx2GpuV12.cuh: nibble pext tables). Included by idx2Gpu.cu inside namespace idx2gpu.
------------------------------------------------------------------------------------------------ */

/* shared-memory sections start at 16-byte boundaries (the tree table has 8-byte fields) */
__host__ __device__ __forceinline__ size_t
Pad16(size_t B)
{
  return (B + 15) / 16 * 16;
}

/* nibble tables (shared memory): pext of a 4-bit value by a 4-bit mask */
struct nib_tabs
{
  uint8_t Pext[256]; // [mask * 16 + value]
};

__device__ __forceinline__ void
NibTabsInit(nib_tabs* T)
{
  for (int I = threadIdx.x; I < 256; I += blockDim.x)
  {
    const uint32_t M = uint32_t(I) >> 4, V = uint32_t(I) & 15u;
    uint32_t C = 0;
    int J = 0;
    for (int K = 0; K < 4; ++K)
      if ((M >> K) & 1u)
      {
        C |= ((V >> K) & 1u) << J;
        ++J;
      }
    T->Pext[I] = uint8_t(C);
  }
}

/* the bits of V selected by the mask M (8 bits), packed */
__device__ __forceinline__ uint32_t
NibPext8(const nib_tabs& T, uint32_t M, uint32_t V)
{
  return uint32_t(T.Pext[((M & 15u) << 4) | (V & 15u)]) |
         (uint32_t(T.Pext[((M >> 4) << 4) | ((V >> 4) & 15u)]) << __popc(M & 15u));
}
