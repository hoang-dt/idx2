/* Host plan of the GPU codec, built with the idx2 core so that the layout (levels, subbands, octrees,
weights) is exactly the CPU v1.1 one. */

#include "idx2Plan.h"

#include "idx2Common.h"
#include "idx2BrickCoder.h"
#include "Math.h"

#include <cstring>
#include <map>

namespace idx2gpu
{

using namespace idx2;


int
DefaultSepBrick()
{
  static const int SepBrickEnv = getenv("IDX2GPU_SEPBRICK") ? atoi(getenv("IDX2GPU_SEPBRICK")) : 16;
  return SepBrickEnv;
}

int
CutFromTolerance(double Tolerance)
{
  return Exponent(Tolerance) - 1;
}


bool
UseF32(double Tolerance, double Range)
{
  return UseF32Transform(Tolerance, Range);
}


static bool BuildPlanB(const int InDims[3], bool F64Input, int SepAxes, int NLevels, host_plan* Plan, int SepBrick);

bool
BuildPlan(const int InDims[3], bool F64Input, int SepAxes, int NLevels, host_plan* Plan, int SepBrickIn)
{
  /* bricks along the separable axes: SepBrick samples (default 16: the units of level 0 are then 16^3 like the
  others, which suits the GPU coder; the CPU layout uses 32). SepBrickIn > 0: as given (a stream's header) */
  static const int SepBrickEnv = getenv("IDX2GPU_SEPBRICK") ? atoi(getenv("IDX2GPU_SEPBRICK")) : 16;
  return BuildPlanB(InDims, F64Input, SepAxes, NLevels, Plan, SepBrickIn > 0 ? SepBrickIn : SepBrickEnv);
}

static bool
BuildPlanB(const int InDims[3], bool F64Input, int SepAxes, int NLevels, host_plan* Plan, int SepBrick)
{
  idx2_file Idx2;
  params P;
  P.Action = action::Encode;
  P.Meta.Dims3 = v3i(InDims[0], InDims[1], InDims[2]);
  P.Meta.DType = F64Input ? dtype::float64 : dtype::float32;
  P.BrickDims3 = v3i(InDims[0] > 1 ? 32 : 1, InDims[1] > 1 ? 32 : 1, InDims[2] > 1 ? 32 : 1);
  if (SepAxes > 0 && SepBrick > 0)
    for (int A = 0; A < 3; ++A)
      if ((SepAxes & (1 << A)) && InDims[A] > 1)
        P.BrickDims3[A] = SepBrick;
  P.Tolerance = 1; // the layout does not depend on the tolerance (the cut is set per compression)
  P.WaveletKind = 1;
  P.GlobalTransform = 1;
  P.SeparableAxes = SepAxes;
  P.NLevels = NLevels;
  snprintf(P.Meta.Name, sizeof(P.Meta.Name), "gpu");
  snprintf(P.Meta.Field, sizeof(P.Meta.Field), "f");
  SetName(&Idx2, P.Meta.Name);
  SetField(&Idx2, P.Meta.Field);
  SetVersion(&Idx2, v2i(1, 1));
  Idx2.WaveletKind = 1;
  Idx2.GlobalTransform = 1;
  SetDimensions(&Idx2, P.Meta.Dims3);
  SetDataType(&Idx2, P.Meta.DType);
  SetBrickSize(&Idx2, P.BrickDims3);
  SetBricksPerChunk(&Idx2, P.BricksPerChunk);
  SetChunksPerFile(&Idx2, P.ChunksPerFile);
  SetBitPlanesPerChunk(&Idx2, 1);
  SetNumLevels(&Idx2, i8(P.NLevels));
  SetTolerance(&Idx2, P.Tolerance);
  SetFilesPerDirectory(&Idx2, P.FilesPerDir);
  SetDir(&Idx2, ".");
  auto Ok = Finalize(&Idx2, &P);
  if (Ok.Code != idx2_err_code::NoError)
    return false;
  if (SepAxes < 0 && Idx2.SeparableAxes && SepBrick > 0 && SepBrick != 32)
  { // the automatic choice found separable axes: plan again with them fixed and SepBrick bricks along them
    const int Sa = Idx2.SeparableAxes;
    Dealloc(&Idx2);
    return BuildPlanB(InDims, F64Input, Sa, NLevels, Plan, SepBrick);
  }

  plan_desc& D = Plan->Desc;
  memset(&D, 0, sizeof(D));
  for (int A = 0; A < 3; ++A)
  {
    D.Dims[A] = InDims[A];
    D.BrickD[A] = Idx2.BrickDims3[A];
  }
  D.F64Input = F64Input;
  D.Wavelet = 1;
  D.NLevels = Idx2.NLevels;
  D.Axes = TransformAxes(Idx2);
  D.SepAxes = Idx2.SeparableAxes;
  D.SepPasses = Idx2.SeparablePasses;
  D.Rounding64 = 21; // the CPU encoder default (Finalize sets it only for action::Encode with v1.1)
  if (Idx2.Rounding64 > 0)
    D.Rounding64 = Idx2.Rounding64;
  D.RecOffset = Idx2.RecOffset;

  Plan->Subbands.clear();
  Plan->Trees.clear();
  Plan->LeafPos.clear();
  Plan->Chunks.clear();
  Plan->Weights.clear();
  std::map<int, int> TreeIds; // key: lx | ly << 4 | lz << 8

  auto TreeOf = [&](const v3i& D3) -> int {
    int Key = int(Log2Floor(D3.X)) | (int(Log2Floor(D3.Y)) << 4) | (int(Log2Floor(D3.Z)) << 8);
    auto It = TreeIds.find(Key);
    if (It != TreeIds.end())
      return It->second;
    const subband_tree* T = GetSubbandTree(D3);
    tree_desc Td;
    memset(&Td, 0, sizeof(Td));
    for (int A = 0; A < 3; ++A)
      Td.D[A] = D3[A];
    Td.Height = T->Height;
    Td.NLeaves = T->NLeaves;
    int Base = 0;
    for (int Dp = 0; Dp <= T->Height; ++Dp)
    {
      Td.NodeLeaves[Dp] = T->NodeLeaves[Dp];
      Td.NChildren[Dp] = Dp < T->Height ? T->NChildren[Dp] : 0;
      Td.NodeBase[Dp] = Base;
      Base += T->NLeaves / T->NodeLeaves[Dp];
    }
    Td.NodeBase[T->Height + 1] = Base;
    Td.NNodes = Base;
    Td.LeafPosBase = int64_t(Plan->LeafPos.size());
    for (int I = 0; I < T->NLeaves; ++I)
      Plan->LeafPos.push_back(T->LeafPos[I]);
    int Id = int(Plan->Trees.size());
    Plan->Trees.push_back(Td);
    TreeIds[Key] = Id;
    D.MaxLeaves = std::max(D.MaxLeaves, Td.NLeaves);
    D.MaxNodes = std::max(D.MaxNodes, Td.NNodes);
    return Id;
  };

  v3i LD = Idx2.Dims3;
  int UnitBase = 0;
  for (int L = 0; L < Idx2.NLevels; ++L)
  {
    level_desc& Lv = D.Levels[L];
    for (int A = 0; A < 3; ++A)
    {
      Lv.D[A] = LD[A];
      Lv.NB[A] = Idx2.NBricks3[L][A];
    }
    Lv.Passes = LevelPasses(Idx2, L);
    const bool Coarsest = L + 1 == Idx2.NLevels;
    const array<subband>& Sbs = LevelSubbands(Idx2, L);
    /* per-axis weight tables: scatter the weights of every coded subband position */
    for (int Sb = 0; Sb < (int)Size(Sbs); ++Sb)
    {
      if (Sb == 0 && !Coarsest)
        continue;
      const subband& S = Sbs[Sb];
      v3i F3 = From(S.Grid), S3 = Strd(S.Grid), D3 = Dims(S.Grid);
      subband_desc Sd;
      for (int A = 0; A < 3; ++A)
      {
        Sd.From[A] = F3[A];
        Sd.Strd[A] = S3[A];
        Sd.Dims[A] = D3[A];
      }
      Sd.Tree = TreeOf(D3);
      int SubId = int(Plan->Subbands.size());
      Plan->Subbands.push_back(Sd);
      chunk_desc Cd;
      Cd.Level = L;
      Cd.Sub = SubId;
      Cd.UnitBase = UnitBase;
      Cd.NUnits = Lv.NB[0] * Lv.NB[1] * Lv.NB[2];
      UnitBase += Cd.NUnits;
      /* per-axis weight tables of this subband (subbands of the coarsest level share positions along an axis
      with different depths, so the tables cannot be shared by the subbands of a level) */
      for (int A = 0; A < 3; ++A)
      {
        Cd.WBase[A] = int64_t(Plan->Weights.size());
        Plan->Weights.resize(Plan->Weights.size() + LD[A], 0.0);
      }
      Plan->Chunks.push_back(Cd);
      std::vector<f64> Wb[3];
      f64* W3[3];
      for (int A = 0; A < 3; ++A)
      {
        Wb[A].resize(std::max(1, D3[A]));
        W3[A] = Wb[A].data();
      }
      for (int A = 0; A < 3; ++A)
        for (int B = 0; B < Lv.NB[A]; ++B)
        {
          v3i Origin3(0);
          Origin3[A] = B * Idx2.BrickDims3[A];
          SubbandAxisWeightsGlobal(wavelet_kind(Idx2.WaveletKind), L, S, Idx2.BrickDims3, Origin3, LD, W3,
                                   Idx2.SeparableAxes, Idx2.SeparablePasses);
          if (B == 0 && Coarsest && getenv("IDX2GPU_PLAN_PRINT"))
            printf("plan L%d sb%d axis %d: level3rev %d lowhigh %d w0 %.9g LD %d npc %d sep %d seppasses %d\n", L, Sb, A,
                   int(S.Level3Rev[A]), int(S.LowHigh3[A]), W3[A][0], LD[A], Idx2.NPassesCoarse, int(Idx2.SeparableAxes),
                   Idx2.SeparablePasses);
          for (int I = 0; I < D3[A]; ++I)
          {
            int K = Origin3[A] + F3[A] + I * S3[A];
            if (K < LD[A])
              Plan->Weights[Cd.WBase[A] + K] = W3[A][I];
          }
        }
    }
    if (!Coarsest)
      for (int A = 0; A < 3; ++A)
        if (D.Axes & (1 << A))
          LD[A] = (LD[A] + 1) / 2;
  }
  D.NChunks = int(Plan->Chunks.size());
  D.NUnits = UnitBase;
  D.NSubbands = int(Plan->Subbands.size());
  D.NTrees = int(Plan->Trees.size());
  Dealloc(&Idx2);
  return true;
}

} // namespace idx2gpu
