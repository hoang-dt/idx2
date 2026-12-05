/* Progressive (v1.2) encoding on the GPU: the host side (see idx2GpuV12.h). */

#include "idx2GpuV12.h"

#include "../Core/idx2BrickCoder.h"
#include "../Core/idx2Common.h"
#include "../Core/idx2Container12.h"
#include "../Core/idx2Encode.h"
#include "../Core/idx2Lookup.h"

#include <cstdlib>
#include <memory>
#include <vector>

namespace idx2gpu
{

/* KCode12's contexts (idx2GpuV12.cuh) are those of idx2BrickCoder.h */
static_assert(idx2::SigNCtxAll == 8 * 8 * 9 * 6 + 8 * 3 + 9 * 6, "v1.2 contexts changed: update idx2GpuV12.cuh");
static_assert(idx2::SigEsc == 256, "v1.2 escape symbol changed: update idx2GpuV12.cuh");

bool
EncodeV12(codec& C, const void* DIn, idx2::idx2_file* Idx2, const idx2::params& P, cudaStream_t S, std::string* Err)
{
  using namespace idx2;
  if (!IsV12(*Idx2) || Idx2->SigCoder != 2 || !Idx2->GlobalTransform || Idx2->BitPlanesPerChunk != 1)
  {
    *Err = "GPU progressive encoding: v1.2 with Huffman significance coding, the global transform and 1 bit plane per "
           "chunk only";
    return false;
  }
  const int Dims[3] = { Idx2->Dims3.X, Idx2->Dims3.Y, Idx2->Dims3.Z };
  const bool F64 = Idx2->DType == dtype::float64;
  /* statistics: the exact range and the centre (EncodeV11Global: the mean of every 1021st value, an f32 value) */
  double Lo = 0, Hi = 0, Mean = 0;
  if (!C.V12Stats(DIn, Dims, F64, &Lo, &Hi, &Mean, S))
  {
    *Err = C.Error();
    return false;
  }
  const bool Centered = !(getenv("IDX2_CENTER") && atoi(getenv("IDX2_CENTER")) == 0);
  Idx2->Center = Centered ? f64(f32(Mean)) : 0.0;
  Idx2->ValueRange.Min = Lo;
  Idx2->ValueRange.Max = Hi;
  const bool F32 = UseF32Transform(Idx2->Tolerance, Hi - Lo, F64, true);
  Idx2->F32Transform = i8(F32);
  int SepBrick = 32;
  for (int A = 0; A < 3; ++A)
    if (Idx2->SeparableAxes & (1 << A))
      SepBrick = Idx2->BrickDims3[A];
  if (!C.V12Units(DIn, Dims, F64, Idx2->SeparableAxes, Idx2->NLevels, SepBrick, Idx2->Tolerance, Idx2->MinBitPlane,
                  Idx2->Center, Lo, Hi, F32, S))
  {
    *Err = C.Error();
    return false;
  }
  /* the units: level, subband (the CPU's index), linear brick, sample half, and the encoder's order */
  const host_plan& Pl = C.Plan();
  const int NU = Pl.Desc.NUnits, Lc = Idx2->NLevels - 1;
  if (Pl.Desc.NLevels != Idx2->NLevels)
  {
    *Err = "GPU progressive encoding: the plan's levels differ from the file's";
    return false;
  }
  std::vector<uint8_t> ULevel(size_t(std::max(NU, 1))), USb(ULevel.size()), SampleH(ULevel.size(), 0);
  std::vector<uint64_t> UBrick(ULevel.size());
  std::vector<int> Order;
  Order.reserve(size_t(NU));
  std::vector<size_t> LevelEnd(size_t(Lc) + 1, 0);
  std::vector<std::vector<u8>> Flags;
  int Shift = 0;
  V12Sample(*Idx2, &Flags, &Shift);
  for (int L = 0; L <= Lc; ++L)
  {
    std::vector<const chunk_desc*> Cs;
    for (const chunk_desc& Cd : Pl.Chunks)
      if (Cd.Level == L)
        Cs.push_back(&Cd);
    const level_desc& Lv = Pl.Desc.Levels[L];
    const std::vector<v3i> Bricks = V12LevelBricks(*Idx2, i8(L));
    for (size_t I = 0; I < Bricks.size(); ++I)
    {
      const v3i& B3 = Bricks[I];
      const int Bk = B3.X + Lv.NB[0] * (B3.Y + Lv.NB[1] * B3.Z);
      const u64 Lin = GetLinearBrick(*Idx2, L, B3);
      for (size_t K = 0; K < Cs.size(); ++K)
      {
        if (Bk >= Cs[K]->NUnits)
        {
          *Err = "GPU progressive encoding: a brick outside the plan";
          return false;
        }
        const int U = Cs[K]->UnitBase + Bk;
        ULevel[size_t(U)] = uint8_t(L);
        USb[size_t(U)] = uint8_t(K + (L == Lc ? 0 : 1));
        UBrick[size_t(U)] = Lin;
        SampleH[size_t(U)] = Flags[size_t(L)][I];
        Order.push_back(U);
      }
    }
    LevelEnd[size_t(L)] = Order.size();
  }
  if (int(Order.size()) != NU)
  {
    *Err = "GPU progressive encoding: the plan's units differ from the file's bricks";
    return false;
  }
  /* the model from the sample's counts (EncodeV11Global's procedure) */
  const size_t NC = size_t(SigNCtxAll) * 257;
  std::vector<uint32_t> Cnt(2 * NC);
  const int Signs = !(getenv("IDX2_SIG_SIGNS") && atoi(getenv("IDX2_SIG_SIGNS")) == 0);
  if (!C.V12Count(SampleH.data(), SigJointRefEnabled() ? 1 : 0, Signs, Cnt.data(), S))
  {
    *Err = C.Error();
    return false;
  }
  struct free_deleter
  {
    void operator()(sig_counts* Q) const { free(Q); }
  };
  std::unique_ptr<sig_counts, free_deleter> Ca((sig_counts*)calloc(1, sizeof(sig_counts))),
    Cb((sig_counts*)calloc(1, sizeof(sig_counts)));
  for (int Cx = 0; Cx < SigNCtxAll; ++Cx)
    for (int Sy = 0; Sy < 257; ++Sy)
    {
      const uint32_t A = Cnt[size_t(Cx) * 257 + Sy], B = Cnt[NC + size_t(Cx) * 257 + Sy];
      Ca->N[Cx][Sy] = Shift == 0 ? A + B : A;
      Cb->N[Cx][Sy] = Shift == 0 ? 0 : B;
      if (A || B)
        Ca->Used[Cx] = Cb->Used[Cx] = 1;
    }
  static std::unique_ptr<sig_model> Model;
  Model.reset(new sig_model());
  BuildSigModel(*Ca, Shift == 0 ? nullptr : Cb.get(), f64(u64(1) << Shift), Model.get(), GetSigPrior());
  Model->JointRef = SigJointRefEnabled();
  Idx2->SigModel = Model.get();
  std::vector<u8> ModelBytes;
  EncodeSigModel12(*Model, &ModelBytes, GetSigPrior() ? SigPriorHash() : 0);
  /* the records */
  std::vector<uint8_t> Has(SigNCtxAll), Len(NC);
  std::vector<uint16_t> Code(NC);
  for (int Cx = 0; Cx < SigNCtxAll; ++Cx)
  {
    Has[size_t(Cx)] = Model->Has[Cx] ? 1 : 0;
    for (int Sy = 0; Sy < 257; ++Sy)
    {
      Len[size_t(Cx) * 257 + Sy] = Model->Len[Cx][Sy];
      Code[size_t(Cx) * 257 + Sy] = Model->Code[Cx][Sy];
    }
  }
  std::vector<uint8_t> Rec;
  std::vector<uint64_t> Off;
  if (!C.V12Code(Has.data(), Len.data(), Code.data(), Model->AnySign ? 1 : 0, Model->JointRef ? 1 : 0, ULevel.data(),
                 USb.data(), UBrick.data(), Order.data(), &Rec, &Off, S))
  {
    *Err = C.Error();
    return false;
  }
  std::vector<std::vector<u8>> Records(size_t(Lc) + 1);
  size_t K0 = 0;
  for (int L = 0; L <= Lc; ++L)
  {
    const size_t K1 = LevelEnd[size_t(L)];
    Records[size_t(L)].assign(Rec.begin() + ptrdiff_t(Off[K0]), Rec.begin() + ptrdiff_t(Off[K1]));
    K0 = K1;
  }
  auto Res = EncodeV12Records(Idx2, P, Records, ModelBytes);
  if (ErrorExists(Res))
  {
    *Err = "writing the files failed";
    return false;
  }
  return true;
}

} // namespace idx2gpu
