// Round-trip tests of the v1.2 container pieces (idx2Container12.cpp):
//   g++ -O2 -std=c++17 -mavx2 -I Source/Core bench/test_container12.cpp Source/Core/idx2Container12.cpp \
//       Source/Core/Memory.cpp Source/Core/BitOps.cpp(if any) -o /tmp/tc12 && /tmp/tc12
#include "idx2Container12.h"
#include <random>
#include <stdio.h>
#include <vector>

using namespace idx2;

int
main()
{
  std::mt19937_64 Rng(12345);
  int Fail = 0;
  /* exponents */
  for (int T = 0; T < 200; ++T)
  {
    int N = int(Rng() % 5000) + 1;
    std::vector<u16> E(N);
    int Mode = T % 4;
    for (int I = 0; I < N; ++I)
    {
      u64 R = Rng();
      if (Mode == 0)
        E[I] = u16(R % 70);
      else if (Mode == 1)
        E[I] = (R % 3) ? 0 : u16(1 + (R >> 8) % 12);
      else if (Mode == 2)
        E[I] = u16((R >> 4) % 2 ? 0 : (R % 65535) + 1);
      else
        E[I] = u16(20 + (R % 5));
    }
    std::vector<u8> Out;
    EncodeExponentChunk12(E.data(), N, &Out);
    bitstream Bs;
    DecodeExponentChunk12(Out.data(), i64(Out.size()), &Bs);
    const u16* D = (const u16*)Bs.Stream.Data;
    i64 NE = (Size(Bs.Stream) - 16) / 2;
    if (NE != N)
    {
      printf("exp count mismatch %lld %d\n", (long long)NE, N);
      ++Fail;
    }
    for (int I = 0; I < N; ++I)
      if (D[I] != E[I])
      {
        printf("exp mismatch test %d at %d: %d vs %d\n", T, I, D[I], E[I]);
        ++Fail;
        break;
      }
    if (T < 4)
      printf("mode %d: N %d -> %zu bytes\n", Mode, N, Out.size());
  }
  /* group sizes + bit packing */
  for (int T = 0; T < 200; ++T)
  {
    int N = int(Rng() % 300);
    std::vector<u64> S(N);
    for (int I = 0; I < N; ++I)
      S[I] = (T % 3 == 0) ? Rng() % 50 : (T % 3 == 1) ? Rng() % 100000 : ((Rng() % 10) ? Rng() % 30 : Rng() % (u64(1) << 40));
    bitstream W;
    InitWrite(&W, 64);
    Write(&W, 1, 8);
    WriteGroupSizes12(&W, S.data(), N);
    /* bit-packed payload of random lengths */
    std::vector<u8> Src(4096);
    for (auto& B : Src)
      B = u8(Rng());
    int NB = int(Rng() % 2000);
    bitstream P;
    InitWrite(&P, 64);
    GrowToAccomodate(&P, 512);
    AppendBits(&P, Src.data(), NB);
    i64 NB2 = int(Rng() % 1000);
    GrowToAccomodate(&P, 512);
    AppendBits(&P, Src.data() + 7, NB2);
    GrowToAccomodate(&W, Size(P) + 64);
    WriteStream(&W, &P);
    Flush(&W);
    bitstream R;
    InitRead(&R, ToBuffer(W));
    if (Read(&R, 8) != 1)
    {
      printf("marker\n");
      ++Fail;
    }
    std::vector<u64> S2(N);
    ReadGroupSizes12(&R, S2.data(), N);
    for (int I = 0; I < N; ++I)
      if (S2[I] != S[I])
      {
        printf("size mismatch test %d at %d: %llu vs %llu\n", T, I, (unsigned long long)S2[I], (unsigned long long)S[I]);
        ++Fail;
        break;
      }
    i64 Pos = ((BitSize(R) + 7) / 8) * 8;
    const u8* Base = W.Stream.Data;
    auto Bit = [&](i64 I) { return (Base[I >> 3] >> (I & 7)) & 1; };
    auto SrcBit = [&](const u8* S0, i64 I) { return (S0[I >> 3] >> (I & 7)) & 1; };
    for (i64 I = 0; I < NB; ++I)
      if (Bit(Pos + I) != SrcBit(Src.data(), I))
      {
        printf("payload1 mismatch test %d at %lld\n", T, (long long)I);
        ++Fail;
        break;
      }
    for (i64 I = 0; I < NB2; ++I)
      if (Bit(Pos + NB + I) != SrcBit(Src.data() + 7, I))
      {
        printf("payload2 mismatch test %d at %lld (NB %d)\n", T, (long long)I, NB);
        ++Fail;
        break;
      }
  }
  printf(Fail ? "FAILED %d\n" : "ALL OK\n", Fail);
  return Fail != 0;
}
