// Round-trip tests of the v1.2 container pieces (idx2Container12.cpp):
//   g++ -O2 -std=c++17 -mavx2 -I Source/Core bench/test_container12.cpp Source/Core/idx2Container12.cpp \
//       Source/Core/Memory.cpp Source/Core/String.cpp Source/Core/idx2SigPrior.cpp Source/Core/idx2BrickCoder.cpp \
//       Source/Core/Format.cpp Source/Core/StackTrace.cpp -fopenmp -o /tmp/tc12 && /tmp/tc12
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
  /* the exponents with a stream in a plane key: an interval */
  for (int Mb : { -40, -12, 0, 7, 30 })
    for (int Bpc : { 1, 2, 3, 8 })
      for (int Key = (Mb + 1024) / Bpc - 3; Key <= (Mb + 1024 + 200) / Bpc + 3; ++Key)
      {
        int Lo, Hi;
        PlaneStreamRange12(Mb, Bpc, Key, &Lo, &Hi);
        for (int V = 0; V < 3000; ++V)
          if (HasPlaneStream12(V, Mb, Bpc, Key) != (Lo <= V && V <= Hi))
          {
            printf("stream range mismatch: min plane %d bpc %d key %d V %d [%d, %d]\n", Mb, Bpc, Key, V, Lo, Hi);
            ++Fail;
            break;
          }
      }
  /* pair sizes (Rice, the fast reader) */
  for (int T = 0; T < 300; ++T)
  {
    int N = int(Rng() % 300);
    std::vector<u64> S(N);
    for (int I = 0; I < N; ++I)
      S[I] = (T % 3 == 0) ? Rng() % 50 : (T % 3 == 1) ? Rng() % 100000 : ((Rng() % 10) ? Rng() % 30 : Rng() % (u64(1) << 40));
    bitstream W;
    InitWrite(&W, 64);
    Write(&W, u64(T % 7), 3); // (any bit position)
    WritePairSizes12(&W, S.data(), N);
    Flush(&W);
    bitstream R;
    InitRead(&R, ToBuffer(W));
    if (Read(&R, 3) != u64(T % 7))
    {
      printf("prefix\n");
      ++Fail;
    }
    std::vector<u64> S2(N);
    ReadPairSizes12(&R, S2.data(), N);
    for (int I = 0; I < N; ++I)
      if (S2[I] != S[I])
      {
        printf("size mismatch test %d at %d: %llu vs %llu\n", T, I, (unsigned long long)S2[I], (unsigned long long)S[I]);
        ++Fail;
        break;
      }
  }
  /* chunks of brick pairs: every stream at its position, forward or backward */
  for (int T = 0; T < 400; ++T)
  {
    int N = T < 8 ? T : int(Rng() % 300);
    std::vector<u64> Bits(N);
    std::vector<std::vector<u8>> Data(N);
    bitstream P; // the streams back to back (as a channel's BrickStream)
    InitWrite(&P, 64);
    for (int I = 0; I < N; ++I)
    {
      Bits[I] = (Rng() % 8 == 0) ? 0 : (T % 2) ? Rng() % 3000 : Rng() % 70;
      Data[I].resize(Bits[I] / 8 + 16);
      for (auto& B : Data[I])
        B = u8(Rng());
      GrowToAccomodate(&P, i64(Bits[I] / 8) + 32);
      AppendBits(&P, Data[I].data(), i64(Bits[I]));
    }
    GrowToAccomodate(&P, 32);
    Flush(&P);
    bitstream W;
    InitWrite(&W, 64);
    GrowToAccomodate(&W, i64(N) * 8 + 64);
    Write(&W, 1, 8);
    WritePairs12(&W, P.Stream.Data, Bits.data(), N);
    const i64 Bytes = Size(W);
    bitstream R;
    InitRead(&R, ToBuffer(W)); // (W's buffer has room past Bytes)
    Read(&R, 8);
    std::vector<i64> Pos(N);
    if (!LocatePairs12(&R, Bytes * 8, N, Pos.data()))
    {
      printf("locate failed test %d\n", T);
      ++Fail;
      continue;
    }
    const u8* Base = W.Stream.Data;
    auto Bit = [&](i64 I) { return (Base[I >> 3] >> (I & 7)) & 1; };
    for (int I = 0; I < N; ++I)
    {
      const bool Back = Pos[I] < 0;
      if (Back != (I % 2 == 1))
      {
        printf("direction test %d stream %d\n", T, I);
        ++Fail;
        break;
      }
      for (u64 K = 0; K < Bits[I]; ++K)
      {
        const i64 At = Back ? ~Pos[I] - 1 - i64(K) : Pos[I] + i64(K);
        if (At < 8 || At >= Bytes * 8 || Bit(At) != ((Data[I][K >> 3] >> (K & 7)) & 1))
        {
          printf("stream mismatch test %d stream %d bit %llu (%s)\n", T, I, (unsigned long long)K, Back ? "back" : "fwd");
          ++Fail;
          break;
        }
      }
    }
    if (N % 2 == 0 && N > 0 && ~Pos[N - 1] != Bytes * 8)
    {
      printf("the last pair does not end at the chunk's end, test %d\n", T);
      ++Fail;
    }
  }
  printf(Fail ? "FAILED %d\n" : "ALL OK\n", Fail);
  return Fail != 0;
}
