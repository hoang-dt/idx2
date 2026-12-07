/* ------------------------------------------------------------------------------------------------
Stream v6 (progressive off): the model of symbol set D (Source/Core/idx2V6.h) on the device. Included by idx2Gpu.cu
(uses its helpers: WarpExcl, GammaLen, GammaCode, OrBits, BlockExcl64).
Encoder: KEncode5 (V6: counts, tails) -> KRecordD (idx2GpuV6D.cuh: frame records + histogram by compact key) ->
KNormFreq6 (frequencies, KRansEncD's table entries, serialized lengths) -> KTabScan6 + KTabWrite6 (the model's
tables) and KRansEncD (warps backwards). Decoder: ParseModel6 (host, packed tables) -> KBfsD.
------------------------------------------------------------------------------------------------ */

/* encoder model, one warp per context: the stored table (normalized 12-bit frequencies: every seen symbol >= 1, the excess taken from the largest, the deficit to the most
frequent) or the
default model (Prior, + patches: the symbols it lacks get frequency 1, taken from its most frequent symbol), whichever
codes the context's symbols with fewer bits (tables included). Out: the chosen frequencies (Fq, 256 per context), the
choice (Pres: 0 absent, 1 default, 2 stored), KRansEncD's entries by compact key (ETab4: 16 bytes: magic, emit
threshold, cumulative, M - F | shifts), the serialized bits (Len). */
__global__ void __launch_bounds__(32)
KNormFreq6(const unsigned* Hist, const uint16_t* Prior, uint16_t* Fq, uint8_t* Pres, uint32_t* Len, uint4* ETab4)
{
  const int Cx = blockIdx.x, Lane = threadIdx.x;
  int CBits;
  const int KB = dset::KeyBase(Cx, &CBits);
  uint16_t* Fo = Fq + size_t(Cx) * 256;
  if (KB < 0)
  { // never occurs: not serialized
    if (Lane == 0)
    {
      Pres[Cx] = 0;
      Len[Cx] = 0;
    }
    return;
  }
  const int N = 1 << CBits;
  unsigned C[8];
  int F[8], Fd[8];
  uint64_t Tot = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    C[K] = Sy < N ? Hist[KB + Sy] : 0u;
    Fd[K] = Sy < N ? int(Prior[KB + Sy]) : 0;
    Tot += C[K];
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
    Tot += __shfl_xor_sync(0xFFFFFFFFu, Tot, D);
  if (!Tot)
  {
    if (Lane == 0)
    {
      Pres[Cx] = 0;
      Len[Cx] = 1;
    }
    return;
  }
  /* the stored table */
  int Sum = 0;
  uint64_t BigKey = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    F[K] = C[K] ? int(max(uint64_t(1), (uint64_t(C[K]) * (1u << RansQ) + Tot / 2) / Tot)) : 0;
    Sum += F[K];
    if (Sy < N)
      BigKey = max(BigKey, (uint64_t(C[K]) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(Sy)));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    Sum += __shfl_xor_sync(0xFFFFFFFFu, Sum, D);
    BigKey = max(BigKey, __shfl_xor_sync(0xFFFFFFFFu, BigKey, D));
  }
  while (Sum > (1 << RansQ))
  {
    uint32_t Key = 0;
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (F[K] > 1)
        Key = max(Key, (uint32_t(F[K]) << 16) | (0xFFFFu - uint32_t(Lane + 32 * K)));
#pragma unroll
    for (int D = 16; D > 0; D >>= 1)
      Key = max(Key, __shfl_xor_sync(0xFFFFFFFFu, Key, D));
    const int Bs = int(0xFFFFu - (Key & 0xFFFFu)), Fb = int(Key >> 16);
    const int Take = min(Sum - (1 << RansQ), Fb - 1);
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (Lane + 32 * K == Bs)
        F[K] -= Take;
    Sum -= Take;
  }
  const int Big = int(0xFFFFFFFFu - uint32_t(BigKey & 0xFFFFFFFFu));
#pragma unroll
  for (int K = 0; K < 8; ++K)
    if (Lane + 32 * K == Big)
      F[K] += (1 << RansQ) - Sum;
  /* the default model, patched: its most frequent symbol (the first if tied) gives up one per missing symbol */
  int NPatch = 0;
  uint32_t DBig = 0; // (frequency << 16) | (0xFFFF - symbol)
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    NPatch += (C[K] && !Fd[K]) ? 1 : 0;
    DBig = max(DBig, (uint32_t(Fd[K]) << 16) | (0xFFFFu - uint32_t(Lane + 32 * K)));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    NPatch += __shfl_xor_sync(0xFFFFFFFFu, NPatch, D);
    DBig = max(DBig, __shfl_xor_sync(0xFFFFFFFFu, DBig, D));
  }
  const int DBs = int(0xFFFFu - (DBig & 0xFFFFu)), DBf = int(DBig >> 16);
  const bool DefOk = DBf > NPatch;
  /* the costs (bits): symbols + tables */
  float BitsS = 0.f, BitsD = 0.f;
  int LenS = 0, LenD = 0, Nz = 0, Prev = -1, PrevP = -1;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    int Fdk = (C[K] && !Fd[K]) ? 1 : Fd[K];
    if (Sy == DBs)
      Fdk -= NPatch;
    Fd[K] = Fdk;
    if (C[K])
    {
      BitsS += float(C[K]) * (float(RansQ) - __log2f(float(F[K])));
      BitsD += float(C[K]) * (float(RansQ) - __log2f(float(max(Fdk, 1))));
    }
    const unsigned M = __ballot_sync(0xFFFFFFFFu, F[K] != 0);
    const uint32_t Below = M & ((1u << Lane) - 1u);
    const int Pv = Below ? 32 * K + (31 - __clz(Below)) : Prev;
    int Lb = F[K] ? GammaLen(uint32_t(Sy - Pv)) + GammaLen(uint32_t(F[K])) : 0;
    const bool Pt = C[K] && !Prior[KB + Sy];
    const unsigned MP = __ballot_sync(0xFFFFFFFFu, Pt);
    const uint32_t BelowP = MP & ((1u << Lane) - 1u);
    const int PvP = BelowP ? 32 * K + (31 - __clz(BelowP)) : PrevP;
    int Lp = Pt ? GammaLen(uint32_t(Sy - PvP)) : 0;
#pragma unroll
    for (int D = 16; D > 0; D >>= 1)
    {
      Lb += __shfl_xor_sync(0xFFFFFFFFu, Lb, D);
      Lp += __shfl_xor_sync(0xFFFFFFFFu, Lp, D);
    }
    LenS += Lb;
    LenD += Lp;
    Nz += __popc(M);
    if (M)
      Prev = 32 * K + (31 - __clz(M));
    if (MP)
      PrevP = 32 * K + (31 - __clz(MP));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    BitsS += __shfl_xor_sync(0xFFFFFFFFu, BitsS, D);
    BitsD += __shfl_xor_sync(0xFFFFFFFFu, BitsD, D);
  }
  LenS += 2 + GammaLen(uint32_t(Nz));
  LenD += 2 + GammaLen(uint32_t(NPatch + 1));
  const bool UseD = DefOk && BitsD + float(LenD) <= BitsS + float(LenS);
  if (Lane == 0)
  {
    Pres[Cx] = UseD ? 1 : 2;
    Len[Cx] = uint32_t(UseD ? LenD : LenS);
  }
  int Acc = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Fk = UseD ? Fd[K] : F[K];
    int Tk;
    const int Ex = WarpExcl(Fk, &Tk);
    const int Sy = Lane + 32 * K;
    Fo[Sy] = uint16_t(Fk);
    if (Fk && C[K])
    {
      const uint32_t Fu = uint32_t(Fk);
      const int L = Fu > 1 ? 32 - __clz(Fu - 1) : 0;
      const uint32_t Mg = uint32_t(((uint64_t(1) << 32) * ((uint64_t(1) << L) - Fu)) / Fu + 1);
      ETab4[KB + Sy] = make_uint4(Mg, (Fu << (32 - RansQ)) - 1u, uint32_t(Acc + Ex),
                                  ((1u << RansQ) - Fu) | (uint32_t(min(L, 1)) << 16) | (uint32_t(max(L - 1, 0)) << 24));
    }
    Acc += Tk;
  }
}

/* the tables' offsets (exclusive scan of the lengths), the zeroed output words, the size in bytes (-1: overflow).
One block. Bytes[1] = MaxPs (the largest smallest-Ps of the contexts present); the region starts with gamma(MaxPs + 1)
and holds only the contexts whose smallest Ps is <= MaxPs. */
__global__ void __launch_bounds__(1024)
KTabScan6(const uint32_t* Len, uint64_t* Off, uint32_t* Out, int TabCapWords, int* Bytes, const uint8_t* Pres)
{
  __shared__ uint64_t Sm64[32];
  __shared__ uint64_t STot;
  __shared__ int SMax;
  const int NC = dset::NCtx;
  if (threadIdx.x == 0)
    SMax = 0;
  __syncthreads();
  {
    int M = 0;
    for (int I = threadIdx.x; I < NC; I += blockDim.x)
      if (Pres[I])
        M = max(M, dset::CtxMinPs(I));
    atomicMax(&SMax, M);
  }
  __syncthreads();
  const int MaxPs = SMax;
  uint64_t Carry = uint64_t(GammaLen(uint32_t(MaxPs + 1)));
  if (threadIdx.x == 0)
    Bytes[1] = MaxPs;
  for (int I0 = 0; I0 < NC; I0 += blockDim.x)
  {
    const int I = I0 + threadIdx.x;
    const uint64_t V = (I < NC && dset::CtxMinPs(I) <= MaxPs) ? uint64_t(Len[I]) : 0;
    uint64_t Tt;
    const uint64_t E = BlockExcl64(V, &Tt, Sm64);
    if (I < NC)
      Off[I] = Carry + E;
    Carry += Tt;
  }
  if (threadIdx.x == 0)
    STot = Carry;
  __syncthreads();
  const uint64_t Total = STot;
  const uint64_t NeedW = (Total + 31) / 32 + 1;
  const int NWords = NeedW < uint64_t(TabCapWords) ? int(NeedW) : TabCapWords;
  for (int I = threadIdx.x; I < NWords; I += blockDim.x)
    Out[I] = 0;
  if (threadIdx.x == 0)
    *Bytes = NeedW <= uint64_t(TabCapWords) ? int((Total + 7) / 8) : -1;
}

/* one warp per context: its table at Off (idx2V6.h: presence bit, stored / default bit, then the patches or the
table) */
__global__ void __launch_bounds__(256)
KTabWrite6(const uint16_t* Fq, const uint8_t* Pres, const uint64_t* Off, uint32_t* Out, const int* Bytes,
           const uint16_t* Prior)
{
  const int Cx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), Lane = threadIdx.x & 31;
  const int NC = dset::NCtx;
  if (Cx == 0 && Lane == 0 && Bytes[0] >= 0)
    OrBits(Out, 0, GammaCode(uint32_t(Bytes[1] + 1)), GammaLen(uint32_t(Bytes[1] + 1))); // (MaxPs)
  int CBits = 0;
  const int KB = Cx < NC ? dset::KeyBase(Cx, &CBits) : -1;
  if (Cx >= NC || *Bytes < 0 || KB < 0 || !Pres[Cx] || dset::CtxMinPs(Cx) > Bytes[1])
    return;
  const uint64_t P0 = Off[Cx];
  const bool Def = Pres[Cx] == 1;
  if (Lane == 0)
    OrBits(Out, P0, Def ? 1u : 3u, 2); // present, then stored (1) / default (0)
  const uint16_t* Fo = Fq + size_t(Cx) * 256;
  const int N = 1 << CBits;
  uint32_t M[8];
  int Nz = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = 32 * K + Lane;
    const bool On = Def ? (Sy < N && Fo[Sy] && !Prior[KB + Sy]) : Fo[Sy] != 0;
    M[K] = __ballot_sync(0xFFFFFFFFu, On);
    Nz += __popc(M[K]);
  }
  uint64_t Pos = 2;
  const uint32_t Hd = Def ? uint32_t(Nz + 1) : uint32_t(Nz);
  const int Lz = GammaLen(Hd);
  if (Lane == 0)
    OrBits(Out, P0 + Pos, GammaCode(Hd), Lz);
  Pos += uint64_t(Lz);
  int Prev = -1;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = 32 * K + Lane;
    const bool On = (M[K] >> Lane) & 1u;
    const uint32_t Below = M[K] & ((1u << Lane) - 1u);
    const int Pv = Below ? 32 * K + (31 - __clz(Below)) : Prev;
    const uint32_t Gp = uint32_t(Sy - Pv), F = Fo[Sy];
    const int L1 = On ? GammaLen(Gp) : 0, L2 = (On && !Def) ? GammaLen(F) : 0;
    int Tl;
    const int Ex = WarpExcl(L1 + L2, &Tl);
    if (On)
    {
      OrBits(Out, P0 + Pos + uint64_t(Ex), GammaCode(Gp), L1);
      if (!Def)
        OrBits(Out, P0 + Pos + uint64_t(Ex + L1), GammaCode(F), L2);
    }
    Pos += uint64_t(Tl);
    if (M[K])
      Prev = 32 * K + (31 - __clz(M[K]));
  }
}

/* the decoder's tables (ParseModel6): per context Off = cumulative offset | LUT offset / 8 << 16 | (LUT bits - 1) << 29,
the packed cumulative tables (each up to its last symbol with a frequency) and LUTs */
struct v6_dec_tabs
{
  const uint32_t* Off;  // [NCtx]
  const uint16_t* Cum;  // packed
  const uint8_t* Lut;   // packed
  int CumN, LutN;       // entries
  int InShared;         // copied to shared memory by KBfsD
  int NCtx;             // contexts (dset::NCtx)
  const uint8_t* LB;    // (unused: the LUT bits are in Off)
};
