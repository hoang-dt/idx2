/* sizecoder_bench.cpp: decode speed of the chunk size headers, Rice vs binary interpolative coding (BIC), on the
real pair sizes of a v1.2 encode (study dump: IDX2_DUMP_BRICKBITS lines "<header bits> <n> <idx>:<bits> ...", one per
bit plane chunk; bench/brick_offsets.sh of the brick-offset-study branch writes them).
Per chunk the pairs of consecutive bricks with streams have one size each (the sum of their bits); all but the last
are coded (the last is implied by the chunk's size), as the v1.2 container's header would code them.
Coders:
  rice-bit : idx2Container12.cpp WriteGroupSizes12 / ReadGroupSizes12 (K in 5 bits, quotient in unary, escape at 20
             ones + 48 bits), decoded one unary bit at a time (as ReadGroupSizes12)
  rice-ctz : the same bits, the unary part decoded with a count of trailing ones of the bit buffer
  bic      : new-codec src/codec_gpu.cu macro_speck_{en,de}code_lane_lengths_bic_delta without the delta: sum tree
             of the values + 1 (heap layout), gamma root, a minimal binary (bsbin) code per internal node
  bic-dz   : the same with the leaves zigzag(value - previous value) + 1 (new-codec's delta variant)
Build: g++ -O3 -std=c++17 -o sizecoder_bench sizecoder_bench.cpp
Run:   taskset -c <core> ./sizecoder_bench <dump> [reps]
Prints per coder: header bits, decode ns per coded value and ms for the whole dataset (best of 7 timings of reps
passes), after checking every chunk decodes to its values. */
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

typedef uint64_t u64;
typedef uint32_t u32;

/* LSB-first bit writer / reader (as idx2's bit_writer / bit_reader) */
struct writer
{
  std::vector<u64> W;
  u64 Buf = 0;
  int N = 0;
  void Put(u64 V, int Bits) // Bits <= 57
  {
    if (!Bits)
      return;
    Buf |= V << N;
    N += Bits;
    if (N >= 64)
    {
      W.push_back(Buf);
      N -= 64;
      Buf = N ? V >> (Bits - N) : 0;
    }
  }
  void PutLong(u64 V, int Bits)
  {
    if (Bits > 32)
    {
      Put(V & 0xFFFFFFFFu, 32);
      Put(V >> 32, Bits - 32);
    }
    else
      Put(V, Bits);
  }
  void AlignByte() { Put(0, (8 - (N & 7)) & 7); }
  u64 Bits() const { return u64(W.size()) * 64 + u64(N); }
  void Flush()
  {
    if (N)
      W.push_back(Buf);
    Buf = 0;
    N = 0;
  }
};

struct reader
{
  const uint8_t* Ptr;
  const uint8_t* End;
  u64 Buf;
  int N;
};

static inline void
Init(reader* R, const uint8_t* B, const uint8_t* E)
{
  R->Ptr = B;
  R->End = E;
  R->Buf = 0;
  R->N = 0;
}

static inline void
Refill(reader* R)
{
  if (R->Ptr + 8 <= R->End)
  {
    u64 W;
    memcpy(&W, R->Ptr, 8);
    R->Buf |= W << R->N;
    int Bytes = (63 - R->N) >> 3;
    R->Ptr += Bytes;
    R->N += Bytes * 8;
  }
  else
    while (R->N <= 56)
    {
      u64 B = R->Ptr < R->End ? *R->Ptr : 0;
      ++R->Ptr;
      R->Buf |= B << R->N;
      R->N += 8;
    }
}

static inline u64
Peek(reader* R, int N)
{
  if (R->N < N)
    Refill(R);
  return R->Buf & ((u64(1) << N) - 1);
}

static inline void
Consume(reader* R, int N)
{
  R->Buf >>= N;
  R->N -= N;
}

static inline u64
Read(reader* R, int N)
{
  u64 V = Peek(R, N);
  Consume(R, N);
  return V;
}

static inline u64
Get(reader* R)
{
  if (R->N == 0)
    Refill(R);
  u64 B = R->Buf & 1;
  R->Buf >>= 1;
  --R->N;
  return B;
}

/* ---- Rice (WriteGroupSizes12) ---- */
static const int RiceEsc = 20;

static void
RiceWrite(writer* W, const u64* V, int N)
{
  if (N <= 0)
    return;
  int BestK = 0;
  u64 Best = ~u64(0);
  for (int K = 0; K < 31; ++K)
  {
    u64 C = 0;
    for (int I = 0; I < N; ++I)
    {
      u64 Q = V[I] >> K;
      C += Q < RiceEsc ? Q + 1 + K : RiceEsc + 48;
    }
    if (C < Best)
    {
      Best = C;
      BestK = K;
    }
  }
  W->Put(u64(BestK), 5);
  for (int I = 0; I < N; ++I)
  {
    u64 Q = V[I] >> BestK;
    if (Q < RiceEsc)
    {
      W->Put((u64(1) << Q) - 1, int(Q) + 1);
      W->Put(V[I] & ((u64(1) << BestK) - 1), BestK);
    }
    else
    {
      W->Put((u64(1) << RiceEsc) - 1, RiceEsc);
      W->PutLong(V[I], 48);
    }
  }
}

static void
RiceReadBit(reader* R, u64* V, int N)
{
  if (N <= 0)
    return;
  int K = int(Read(R, 5));
  for (int I = 0; I < N; ++I)
  {
    u64 Q = 0;
    while (Q < RiceEsc && Get(R))
      ++Q;
    if (Q < RiceEsc)
      V[I] = (Q << K) | (K ? Read(R, K) : 0);
    else
      V[I] = Read(R, 24) | (Read(R, 24) << 24);
  }
}

static void
RiceReadCtz(reader* R, u64* V, int N)
{
  if (N <= 0)
    return;
  const int K = int(Read(R, 5));
  const u64 Mk = (u64(1) << K) - 1;
  for (int I = 0; I < N; ++I)
  {
    if (R->N < RiceEsc + 1 + K) // (<= 51 bits)
      Refill(R);
    const int Q = __builtin_ctzll(~R->Buf); // ones before the first zero
    if (Q < RiceEsc)
    {
      const u64 X = R->Buf >> (Q + 1);
      V[I] = (u64(Q) << K) | (X & Mk);
      Consume(R, Q + 1 + K);
    }
    else
    {
      Consume(R, RiceEsc);
      V[I] = Read(R, 24) | (Read(R, 24) << 24);
    }
  }
}

/* ---- BIC (new-codec macro_speck_*_lane_lengths_bic_delta) ---- */
static inline u32
ValueBits(u32 X) // bits of X (X >= 1)
{
  return 32u - u32(__builtin_clz(X));
}

static void
GammaWrite(writer* W, u32 X) // X >= 1: (bits - 1) zeros, then X's bits LSB first... as new-codec: a one, then the low bits
{
  const u32 K = ValueBits(X) - 1;
  W->Put(u64(1) << K, int(K) + 1); // K zeros then a one
  W->Put(X & ((1u << K) - 1u), int(K));
}

static inline u32
GammaRead(reader* R)
{
  if (R->N < 32)
    Refill(R);
  const int K = __builtin_ctzll(R->Buf);
  Consume(R, K + 1);
  const u32 Low = K ? u32(Read(R, K)) : 0;
  return (1u << K) | Low;
}

static void
BsbinWrite(writer* W, u32 Value, u32 Range) // 1 <= Value <= Range
{
  if (Range <= 1u)
    return;
  const u32 K = ValueBits(Range);
  const u32 Short = (1u << K) - Range;
  if (Value <= Short)
    W->Put(Value - 1u, int(K) - 1);
  else
  {
    const u32 L = Value - 1u - Short;
    const u32 Low = Short + (L >> 1u), Top = L & 1u;
    W->Put((u64(Top) << (K - 1u)) | Low, int(K));
  }
}

static inline u32
BsbinRead(reader* R, u32 Range)
{
  if (Range <= 1u)
    return 1u;
  const u32 K = ValueBits(Range);
  const u32 Short = (1u << K) - Range;
  if (R->N < 33)
    Refill(R);
  const u32 X = u32(R->Buf & ((u64(1) << (K - 1u)) - 1u));
  if (X < Short)
  {
    Consume(R, int(K) - 1);
    return X + 1u;
  }
  const u32 Top = u32(R->Buf >> (K - 1u)) & 1u;
  Consume(R, int(K));
  return (((X - Short) << 1u) | Top) + Short + 1u;
}

static void
BicWrite(writer* W, const u64* V, int N, bool Dz)
{
  if (N <= 0)
    return;
  std::vector<u32> T(size_t(2 * N - 1));
  u64 Prev = 0;
  for (int I = 0; I < N; ++I)
  {
    u64 Leaf = V[I];
    if (Dz && I > 0)
    {
      const int64_t D = int64_t(V[I]) - int64_t(Prev);
      Leaf = D >= 0 ? u64(2 * D) : u64(-2 * D - 1);
    }
    Prev = V[I];
    T[size_t(N - 1 + I)] = u32(Leaf + 1);
  }
  for (int P = N - 2; P >= 0; --P)
    T[size_t(P)] = T[size_t(2 * P + 1)] + T[size_t(2 * P + 2)] - 1u;
  GammaWrite(W, T[0]);
  for (int P = 0; P + 1 < N; ++P)
  {
    const u32 Pa = T[size_t(P)], L = T[size_t(2 * P + 1)], Rr = T[size_t(2 * P + 2)];
    BsbinWrite(W, L <= Rr ? Rr - L + 1u : L - Rr, Pa);
  }
}

template <bool Dz>
static void
BicRead(reader* R, u64* V, int N, u32* T)
{
  if (N <= 0)
    return;
  T[0] = GammaRead(R);
  for (int P = 0; P + 1 < N; ++P)
  {
    const u32 Pa = T[P];
    const u32 X = BsbinRead(R, Pa);
    u32 L, Rr;
    if (((X + Pa) & 1u) == 0u)
      L = 1u + (Pa - X) / 2u;
    else
      L = (Pa + X + 1u) / 2u;
    Rr = Pa - L + 1u;
    T[2 * P + 1] = L;
    T[2 * P + 2] = Rr;
  }
  u64 Prev = 0;
  for (int I = 0; I < N; ++I)
  {
    u64 X = T[N - 1 + I] - 1u;
    if (Dz && I > 0)
    {
      const int64_t D = (X & 1u) ? -int64_t((X + 1) >> 1) : int64_t(X >> 1);
      X = u64(int64_t(Prev) + D);
    }
    V[I] = X;
    Prev = X;
  }
}

int
main(int Argc, char** Argv)
{
  if (Argc < 2)
  {
    fprintf(stderr, "usage: %s <dump> [reps]\n", Argv[0]);
    return 1;
  }
  const int Reps = Argc > 2 ? atoi(Argv[2]) : 20;
  std::ifstream In(Argv[1]);
  std::vector<std::vector<u64>> Chunks; // the coded pair sizes of each chunk (all but the last pair)
  std::string Line;
  u64 NVals = 0, Streams = 0;
  while (std::getline(In, Line))
  {
    std::istringstream Ss(Line);
    long long Hdr, N;
    if (!(Ss >> Hdr >> N))
      continue;
    std::vector<u64> Bits;
    for (long long I = 0; I < N; ++I)
    {
      std::string It;
      Ss >> It;
      Bits.push_back(std::stoull(It.substr(It.find(':') + 1)));
    }
    Streams += u64(N);
    std::vector<u64> Pairs;
    for (size_t I = 0; I < Bits.size(); I += 2)
      Pairs.push_back(Bits[I] + (I + 1 < Bits.size() ? Bits[I + 1] : 0));
    if (!Pairs.empty())
      Pairs.pop_back();
    NVals += Pairs.size();
    Chunks.push_back(Pairs);
  }
  printf("%s: %zu chunks, %llu streams, %llu coded pair sizes\n", Argv[1], Chunks.size(), (unsigned long long)Streams,
         (unsigned long long)NVals);
  struct coder
  {
    const char* Name;
    int Enc; // 0 rice, 1 bic, 2 bic-dz
    int Dec; // 0 rice-bit, 1 rice-ctz, 2 bic, 3 bic-dz
  };
  const coder Coders[] = { { "rice-bit", 0, 0 }, { "rice-ctz", 0, 1 }, { "bic", 1, 2 }, { "bic-dz", 2, 3 } };
  size_t MaxN = 1;
  for (auto& C : Chunks)
    MaxN = std::max(MaxN, C.size());
  std::vector<u64> Out(MaxN);
  std::vector<u32> Tree(2 * MaxN);
  for (const coder& Cd : Coders)
  {
    writer W;
    std::vector<size_t> Off; // byte offset of each chunk's header (each starts at a byte, as in a chunk)
    for (auto& C : Chunks)
    {
      W.AlignByte();
      Off.push_back(size_t(W.Bits() / 8));
      if (Cd.Enc == 0)
        RiceWrite(&W, C.data(), int(C.size()));
      else
        BicWrite(&W, C.data(), int(C.size()), Cd.Enc == 2);
    }
    const u64 TotBits = W.Bits();
    W.Flush();
    std::vector<uint8_t> Buf(W.W.size() * 8 + 16, 0);
    memcpy(Buf.data(), W.W.data(), W.W.size() * 8);
    const uint8_t* E = Buf.data() + Buf.size();
    auto Pass = [&](bool Check) -> u64 {
      u64 Sum = 0;
      for (size_t K = 0; K < Chunks.size(); ++K)
      {
        reader R;
        Init(&R, Buf.data() + Off[K], E);
        const int N = int(Chunks[K].size());
        switch (Cd.Dec)
        {
          case 0: RiceReadBit(&R, Out.data(), N); break;
          case 1: RiceReadCtz(&R, Out.data(), N); break;
          case 2: BicRead<false>(&R, Out.data(), N, Tree.data()); break;
          default: BicRead<true>(&R, Out.data(), N, Tree.data()); break;
        }
        if (Check)
          for (int I = 0; I < N; ++I)
            if (Out[size_t(I)] != Chunks[K][size_t(I)])
            {
              fprintf(stderr, "%s: chunk %zu value %d: %llu != %llu\n", Cd.Name, K, I,
                      (unsigned long long)Out[size_t(I)], (unsigned long long)Chunks[K][size_t(I)]);
              exit(1);
            }
        for (int I = 0; I < N; ++I)
          Sum += Out[size_t(I)];
      }
      return Sum;
    };
    Pass(true);
    double Best = 1e30;
    volatile u64 Sink = 0;
    for (int T = 0; T < 7; ++T)
    {
      auto T0 = std::chrono::steady_clock::now();
      for (int Rp = 0; Rp < Reps; ++Rp)
        Sink = Sink + Pass(false);
      auto T1 = std::chrono::steady_clock::now();
      Best = std::min(Best, std::chrono::duration<double>(T1 - T0).count() / Reps);
    }
    printf("  %-9s %10llu bits (%5.2f per value)  decode %6.2f ns/value  %8.3f ms per dataset\n", Cd.Name,
           (unsigned long long)TotBits, double(TotBits) / double(std::max<u64>(NVals, 1)),
           1e9 * Best / double(std::max<u64>(NVals, 1)), 1e3 * Best);
  }
  return 0;
}
