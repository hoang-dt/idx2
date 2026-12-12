#include "idx2Container12.h"
#include "Assert.h"
#include "BitOps.h"
#include "Memory.h"
#include "VarInt.h"
#include <string.h>
#include <stdlib.h>


namespace idx2
{


/* ------------------------------------------------------------------------------------------------
Adaptive binary range coder (LZMA style: 11-bit probabilities, shift-5 adaptation, carry through a
cached byte). The first byte the LZMA encoder emits is always zero: it is not stored.
------------------------------------------------------------------------------------------------ */
struct rc_encoder
{
  u64 Low = 0;
  u32 Range = 0xFFFFFFFFu;
  u8 Cache = 0;
  u64 CacheSize = 1;
  bool First = true;
  std::vector<u8>* Out = nullptr;
};


static void
ShiftLow(rc_encoder* E)
{
  if (u32(E->Low) < 0xFF000000u || (E->Low >> 32) != 0)
  {
    u8 Carry = u8(E->Low >> 32);
    u8 Temp = E->Cache;
    do
    {
      if (!E->First)
        E->Out->push_back(u8(Temp + Carry));
      E->First = false;
      Temp = 0xFF;
    } while (--E->CacheSize != 0);
    E->Cache = u8(E->Low >> 24);
  }
  ++E->CacheSize;
  E->Low = (E->Low & 0x00FFFFFFu) << 8;
}


static idx2_Inline void
EncodeBit(rc_encoder* E, u16* P, int Bit)
{
  u32 Bound = (E->Range >> 11) * u32(*P);
  if (Bit == 0)
  {
    E->Range = Bound;
    *P = u16(*P + ((2048 - *P) >> 5));
  }
  else
  {
    E->Low += Bound;
    E->Range -= Bound;
    *P = u16(*P - (*P >> 5));
  }
  while (E->Range < (1u << 24))
  {
    E->Range <<= 8;
    ShiftLow(E);
  }
}


static void
EncodeDirect(rc_encoder* E, u32 Bits, int N)
{
  for (int I = N - 1; I >= 0; --I)
  {
    E->Range >>= 1;
    if ((Bits >> I) & 1)
      E->Low += E->Range;
    while (E->Range < (1u << 24))
    {
      E->Range <<= 8;
      ShiftLow(E);
    }
  }
}


static void
FlushEncoder(rc_encoder* E)
{
  for (int I = 0; I < 5; ++I)
    ShiftLow(E);
}


struct rc_decoder
{
  u32 Range = 0xFFFFFFFFu;
  u32 Code = 0;
  const u8* P = nullptr;
  const u8* End = nullptr;
};


static idx2_Inline u32
NextByte(rc_decoder* D)
{
  return D->P < D->End ? *D->P++ : 0u;
}


static void
InitDecoder(rc_decoder* D, const u8* Begin, const u8* End)
{
  D->P = Begin;
  D->End = End;
  D->Range = 0xFFFFFFFFu;
  D->Code = 0;
  for (int I = 0; I < 4; ++I) // the first (zero) byte is not stored
    D->Code = (D->Code << 8) | NextByte(D);
}


static idx2_Inline int
DecodeBit(rc_decoder* D, u16* P)
{
  u32 Bound = (D->Range >> 11) * u32(*P);
  int Bit;
  if (D->Code < Bound)
  {
    D->Range = Bound;
    *P = u16(*P + ((2048 - *P) >> 5));
    Bit = 0;
  }
  else
  {
    D->Code -= Bound;
    D->Range -= Bound;
    *P = u16(*P - (*P >> 5));
    Bit = 1;
  }
  while (D->Range < (1u << 24))
  {
    D->Range <<= 8;
    D->Code = (D->Code << 8) | NextByte(D);
  }
  return Bit;
}


static u32
DecodeDirect(rc_decoder* D, int N)
{
  u32 R = 0;
  for (int I = 0; I < N; ++I)
  {
    D->Range >>= 1;
    u32 Bit = D->Code >= D->Range;
    if (Bit)
      D->Code -= D->Range;
    R = (R << 1) | Bit;
    while (D->Range < (1u << 24))
    {
      D->Range <<= 8;
      D->Code = (D->Code << 8) | NextByte(D);
    }
  }
  return R;
}


/* ------------------------------------------------------------------------------------------------
Exponents: per brick "V == 0?" (context: whether the previous brick's V is 0), then V - 1 with a 6-bit
adaptive bit tree (63 = escape: V - 64 follows as a 5-bit length and that many direct bits).
------------------------------------------------------------------------------------------------ */
struct exp_model
{
  u16 Zero[2];
  u16 Tree[64];
  exp_model()
  {
    for (u16& P : Zero)
      P = 1024;
    for (u16& P : Tree)
      P = 1024;
  }
};


void
EncodeExponentChunk12(const u16* Exps, i64 N, std::vector<u8>* Out)
{
  Out->clear();
  u8 Vb[10];
  int NVb = 0;
  for (u64 X = u64(N);; X >>= 7)
  { // varint (7 bits per byte, high bit = more)
    Vb[NVb++] = u8((X & 0x7F) | (X >= 0x80 ? 0x80 : 0));
    if (X < 0x80)
      break;
  }
  Out->insert(Out->end(), Vb, Vb + NVb);
  rc_encoder E;
  E.Out = Out;
  exp_model M;
  int Prev = 0;
  for (i64 I = 0; I < N; ++I)
  {
    const int V = Exps[I];
    EncodeBit(&E, &M.Zero[Prev != 0], V != 0);
    Prev = V;
    if (V == 0)
      continue;
    const int S = Min(V - 1, 63);
    int Node = 1;
    for (int B = 5; B >= 0; --B)
    {
      int Bit = (S >> B) & 1;
      EncodeBit(&E, &M.Tree[Node], Bit);
      Node = (Node << 1) | Bit;
    }
    if (S == 63)
    {
      u32 R = u32(V - 64);
      int L = R ? int(Msb(u64(R))) + 1 : 0;
      EncodeDirect(&E, u32(L), 5);
      EncodeDirect(&E, R, L);
    }
  }
  FlushEncoder(&E);
}


void
DecodeExponentChunk12(const u8* In, i64 Bytes, bitstream* Out)
{
  const u8* P = In;
  const u8* End = In + Bytes;
  u64 N = 0;
  for (int Shift = 0; P < End; Shift += 7)
  {
    u8 B = *P++;
    N |= u64(B & 0x7F) << Shift;
    if (!(B & 0x80))
      break;
  }
  buffer Buf;
  AllocBuf(&Buf, i64(N) * 2 + 16);
  memset(Buf.Data, 0, size_t(Buf.Bytes));
  u16* Exps = (u16*)Buf.Data;
  rc_decoder D;
  InitDecoder(&D, P, End);
  exp_model M;
  int Prev = 0;
  for (u64 I = 0; I < N; ++I)
  {
    int V = 0;
    if (DecodeBit(&D, &M.Zero[Prev != 0]))
    {
      int Node = 1;
      for (int B = 0; B < 6; ++B)
        Node = (Node << 1) | DecodeBit(&D, &M.Tree[Node]);
      int S = Node - 64;
      V = S + 1;
      if (S == 63)
      {
        int L = int(DecodeDirect(&D, 5));
        V = 64 + int(DecodeDirect(&D, L));
      }
    }
    Exps[I] = u16(V);
    Prev = V;
  }
  Out->Stream = Buf;
  InitRead(Out, Out->Stream);
}


/* ------------------------------------------------------------------------------------------------
Significance model (sig_model): "IDXM", a version byte, then range coded: per context (with candidates) a choice,
and for the contexts with stored codes, the code length (0..15) of every mask and of the escape (4-bit tree; context:
number of candidates, whether the previous length was 0)
------------------------------------------------------------------------------------------------ */
struct sig_model_coder
{
  u16 Choice[11][4]; // [9]: sign contexts, [10]: joint first refinement contexts
  u16 Tree[11][2][16];
  sig_model_coder()
  {
    for (auto& A : Choice)
      for (u16& P : A)
        P = 1024;
    for (auto& A : Tree)
      for (auto& B : A)
        for (u16& P : B)
          P = 1024;
  }
};


/* version 4 (the only one read and written; 1-3 were earlier models without the sign contexts, the joint first
refinement contexts or the default model): the default model's hash (4 bytes, 0: none), then range coded, per context
(masks, signs, joint first refinement) a choice (0 raw, 1 the default model, 2 stored lengths, 2-bit tree) and the
lengths of the stored ones */
static int
SigModelCoderIndex(int Ctx)
{
  return Ctx < SigNCtx ? SigCtxBits(Ctx) : Ctx < RefJCtx0 ? 9 : 10;
}

void
EncodeSigModel12(const sig_model& M, std::vector<u8>* Out, u32 PriorHash)
{
  Out->assign({ 'I', 'D', 'X', 'M', 4 });
  for (int B = 0; B < 4; ++B)
    Out->push_back(u8(PriorHash >> (8 * B)));
  rc_encoder E;
  E.Out = Out;
  sig_model_coder Mc;
  for (int Ctx = 0; Ctx < SigNCtxAll; ++Ctx)
  {
    const int NCand = SigCtxBits(Ctx);
    const int Mc9 = SigModelCoderIndex(Ctx); // the model of the choice / lengths
    if (NCand == 0)
      continue;
    const int Ch = M.Choice[Ctx];
    EncodeBit(&E, &Mc.Choice[Mc9][1], Ch >> 1);
    EncodeBit(&E, &Mc.Choice[Mc9][2 + (Ch >> 1)], Ch & 1);
    if (Ch != 2)
      continue;
    int Prev0 = 0;
    for (int S = 0; S <= (1 << NCand); ++S)
    {
      const int L = M.Len[Ctx][S == (1 << NCand) ? SigEsc : S];
      int Node = 1;
      for (int B = 3; B >= 0; --B)
      {
        int Bit = (L >> B) & 1;
        EncodeBit(&E, &Mc.Tree[Mc9][Prev0][Node], Bit);
        Node = (Node << 1) | Bit;
      }
      Prev0 = L == 0;
    }
  }
  FlushEncoder(&E);
}


bool
DecodeSigModel12(const u8* In, i64 Bytes, sig_model* M, const sig_model* Prior, u32 PriorHash)
{
  if (Bytes < 9 || memcmp(In, "IDXM", 4) != 0 || In[4] != 4)
    return false;
  u32 H = u32(In[5]) | (u32(In[6]) << 8) | (u32(In[7]) << 16) | (u32(In[8]) << 24);
  if (H && (!Prior || H != PriorHash))
    return false; // written with another default model
  rc_decoder D;
  InitDecoder(&D, In + 9, In + Bytes);
  sig_model_coder Mc;
  for (int Ctx = 0; Ctx < SigNCtxAll; ++Ctx)
  {
    M->Has[Ctx] = false;
    M->Choice[Ctx] = 0;
  }
  for (int Ctx = 0; Ctx < SigNCtxAll; ++Ctx)
  {
    const int NCand = SigCtxBits(Ctx);
    const int Mc9 = SigModelCoderIndex(Ctx);
    if (NCand == 0)
      continue;
    const int Hi = DecodeBit(&D, &Mc.Choice[Mc9][1]);
    const int Ch = (Hi << 1) | DecodeBit(&D, &Mc.Choice[Mc9][2 + Hi]);
    M->Choice[Ctx] = u8(Ch);
    M->Has[Ctx] = Ch != 0;
    if (Ch == 1)
    {
      if (!Prior || !Prior->Has[Ctx])
        return false;
      for (int S = 0; S < 257; ++S)
        M->Len[Ctx][S] = Prior->Len[Ctx][S];
    }
    if (Ch != 2)
      continue;
    int Prev0 = 0;
    for (int S = 0; S <= (1 << NCand); ++S)
    {
      int Node = 1;
      for (int B = 0; B < 4; ++B)
        Node = (Node << 1) | DecodeBit(&D, &Mc.Tree[Mc9][Prev0][Node]);
      const int L = Node - 16;
      M->Len[Ctx][S == (1 << NCand) ? SigEsc : S] = u8(L);
      Prev0 = L == 0;
    }
  }
  return true; // (the caller fills the codes and tables: FinishSigModel)
}


/* ------------------------------------------------------------------------------------------------
Pair sizes: Rice code with the best parameter K for the list (5 bits); quotients >= 20 escape to 20 ones
followed by the value in 48 bits. (Rice decodes 2-3x faster than binary interpolative coding of the same sizes,
bench/sizecoder_bench.cpp, for about the same bits.)
------------------------------------------------------------------------------------------------ */
static constexpr int RiceEscape12 = 20;


void
WritePairSizes12(bitstream* Bs, const u64* Sizes, int N)
{
  if (N <= 0)
    return;
  int BestK = 0;
  u64 BestCost = ~u64(0);
  for (int K = 0; K < 31; ++K)
  {
    u64 Cost = 0;
    for (int I = 0; I < N; ++I)
    {
      u64 Q = Sizes[I] >> K;
      Cost += Q < RiceEscape12 ? Q + 1 + K : RiceEscape12 + 48;
    }
    if (Cost < BestCost)
    {
      BestCost = Cost;
      BestK = K;
    }
  }
  GrowToAccomodate(Bs, i64(BestCost / 8) + 16);
  Write(Bs, u64(BestK), 5);
  for (int I = 0; I < N; ++I)
  {
    u64 Q = Sizes[I] >> BestK;
    if (Q < RiceEscape12)
    {
      Write(Bs, (u64(1) << Q) - 1, int(Q) + 1); // Q ones then a zero
      if (BestK)
        Write(Bs, Sizes[I] & ((u64(1) << BestK) - 1), BestK);
    }
    else
    {
      Write(Bs, (u64(1) << RiceEscape12) - 1, RiceEscape12);
      WriteLong(Bs, Sizes[I], 48);
    }
  }
}


void
ReadPairSizes12(bitstream* Bs, u64* Sizes, int N)
{
  if (N <= 0)
    return;
  const int K = int(Read(Bs, 5)); // (<= 31)
  const u64 Mk = (u64(1) << K) - 1;
  for (int I = 0; I < N; ++I)
  {
    if (Bs->BitPos + RiceEscape12 + 1 + K > 64)
      Refill(Bs); // (BitPos < 8 after a refill: the unary part and the low bits are in the buffer)
    const u64 X = Bs->BitBuf >> Bs->BitPos;
    const int Q = Lsb(~X, 64); // the ones before the first zero
    if (Q < RiceEscape12)
    {
      Sizes[I] = (u64(Q) << K) | ((X >> (Q + 1)) & Mk);
      Bs->BitPos += Q + 1 + K;
    }
    else
    {
      Bs->BitPos += RiceEscape12;
      Refill(Bs);
      Sizes[I] = ReadLong(Bs, 48);
    }
  }
}


void
WritePairs12(bitstream* Out, const u8* Streams, const u64* Bits, i64 N)
{
  const i64 NP = (N + 1) / 2;
  std::vector<u64> Sizes(size_t(NP > 0 ? NP - 1 : 0));
  i64 Total = 0;
  for (i64 I = 0; I < N; ++I)
  {
    if (I / 2 < NP - 1)
      Sizes[size_t(I / 2)] += Bits[I];
    Total += i64(Bits[I]);
  }
  WritePairSizes12(Out, Sizes.data(), int(Sizes.size()));
  FlushAndMoveToNextByte(Out); // the pairs start at the next byte
  GrowToAccomodate(Out, (Total + 7) / 8 + 24);
  i64 From = 0;
  for (i64 I = 0; I < N; I += 2)
  {
    AppendBitRange(Out, Streams, From, i64(Bits[I]), false);
    From += i64(Bits[I]);
    if (I + 1 < N)
    {
      const i64 Nb = i64(Bits[I + 1]);
      if (I + 2 >= N) // the last pair ends at the chunk's last bit
        Write(Out, 0, int((8 - ((BitSize(*Out) + Nb) & 7)) & 7));
      AppendBitRange(Out, Streams, From, Nb, true);
      From += Nb;
    }
  }
  Flush(Out);
}


bool
LocatePairs12(bitstream* Bs, i64 ChunkBits, i64 N, i64* Pos)
{
  const i64 NP = (N + 1) / 2;
  static thread_local std::vector<u64> Sizes;
  Sizes.resize(size_t(NP > 0 ? NP - 1 : 0));
  ReadPairSizes12(Bs, Sizes.data(), int(Sizes.size()));
  i64 Start = ((BitSize(*Bs) + 7) / 8) * 8; // the pairs start at the next byte
  for (i64 I = 0; I < N; I += 2)
  {
    const i64 P = I / 2;
    const i64 End = P + 1 < NP ? Start + i64(Sizes[size_t(P)]) : ChunkBits;
    if (End > ChunkBits || End < Start)
      return false;
    Pos[I] = Start;
    if (I + 1 < N)
      Pos[I + 1] = ~End;
    Start = End;
  }
  return Start <= ChunkBits;
}


void
AppendBitRange(bitstream* Bs, const u8* Data, i64 From, i64 NBits, bool Reversed)
{
  auto Bits = [&](i64 At, int M) { // bits [At, At + M) of Data, M <= 56
    u64 W;
    memcpy(&W, Data + (At >> 3), 8);
    return (W >> (At & 7)) & ((u64(1) << M) - 1);
  };
  if (!Reversed)
  {
    for (i64 K = 0; K < NBits; K += 56)
    {
      const int M = int(Min(i64(56), NBits - K));
      Write(Bs, Bits(From + K, M), M);
    }
    return;
  }
  for (i64 K = 0; K < NBits; K += 56) // the last bits first, each piece reversed
  {
    const int M = int(Min(i64(56), NBits - K));
    Write(Bs, BitReverse64(Bits(From + NBits - K - M, M)) >> (64 - M), M);
  }
}


/* ------------------------------------------------------------------------------------------------
The default significance model (idx2SigPrior.cpp)
------------------------------------------------------------------------------------------------ */
extern const u8 SigPriorData[];
extern const u32 SigPriorSize;

u32
SigPriorHash()
{
  u32 H = 2166136261u; // FNV-1a
  for (u32 I = 0; I < SigPriorSize; ++I)
    H = (H ^ SigPriorData[I]) * 16777619u;
  return SigPriorSize ? (H | 1u) : 0;
}

const sig_model*
GetSigPrior()
{
  static const sig_model* Prior = []() -> const sig_model* {
    if (SigPriorSize == 0)
      return nullptr;
    sig_model* M = new sig_model();
    if (!DecodeSigModel12(SigPriorData, SigPriorSize, M))
    {
      delete M;
      return nullptr;
    }
    FinishSigModel(M);
    return M;
  }();
  return Prior;
}


void
AppendBits(bitstream* Bs, const u8* Data, i64 NBits)
{
  /* whole 64-bit words: one store each (after Flush, BitBuf holds BitPos < 8 pending bits that go to BitPtr) */
  Flush(Bs);
  const int Pos = Bs->BitPos;
  u8* P = Bs->BitPtr;
  u64 Buf = Bs->BitBuf;
  const i64 NW = NBits >> 6;
  for (i64 I = 0; I < NW; ++I)
  {
    u64 W;
    memcpy(&W, Data + I * 8, 8);
    u64 Out = Buf | (W << Pos);
    memcpy(P, &Out, 8);
    P += 8;
    Buf = Pos ? (W >> (64 - Pos)) : 0;
  }
  Bs->BitPtr = P;
  Bs->BitBuf = Buf;
  const int R = int(NBits & 63);
  if (R)
  {
    u64 W = 0;
    memcpy(&W, Data + NW * 8, size_t((R + 7) >> 3));
    if (R < 64)
      W &= (u64(1) << R) - 1;
    if (R > 32)
    {
      Write(Bs, W & 0xFFFFFFFFu, 32);
      Write(Bs, W >> 32, R - 32);
    }
    else
      Write(Bs, W, R);
  }
}


} // namespace idx2
