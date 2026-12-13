# What is idx2?
idx2 is a compressed file format for scientific data represented as 2D or 3D regular grids of data samples.
From a single idx2 dataset, you can retrieve data at different resolution and tolerance levels that best suit your needs at hand.
<!-- TODO: what is the speed? -->
<!-- idx2 supports adaptive, coarse-scale data retrieval in both resolution and precision. -->
<!-- idx2 is the next version of the idx file format, which is handled by [OpenVisus](https://github.com/sci-visus/OpenVisus) (alternatively, a less extensive but lightweight idx reader and writer is [hana](https://github.com/hoangthaiduong/hana)). Compared to idx, idx2 features better compression (leveraging [zfp](https://github.com/LLNL/zfp)) and the capability to retrieve coarse-precision data. -->
<!-- Currently there is an executable (named `idx2App`) for 2-way conversion between raw binary and the idx2 format, and a library (`idx2.h`) for working with the format at a lower level. -->

# Compilation
`idx2` can be built using CMake. The dependencies are:

- CMake (>= 3.8)
- A C++ compiler supporting C++17
- (Optional) nanobind (do `git submodule update --recursive --init` to pull it from GitHub)
- (Optional) Python 3

The optional dependencies are only needed if `BUILD_IDX2PY` is set to `ON` in CMake.

# Using the `idx2App` command line tool to encode raw to idx2
```
idx2App --encode Miranda-Viscosity-[384-384-256]-Float64.raw
```

For convenience, the dimensions of the input are automatically parsed if the input file is named in the `Name-Field-[DimX-DimY-DimZ]-Type.raw` format.
<!-- <!-- , where `Name` and `Field` can be anything, `DimX`, `DimY`, `DimZ` are the field's dimensions (any of which can be 1), and  -->
Note that `Type` can only be either `Float32` or `Float64` (currently idx2 only supports **floating-point** scalar fields).
If the input raw file name is not in this form, please additionally provide `--name`, `--field`, `--dims`, and `--type`.
<!-- Most of the time, the only options that should be customized are `--input` (the input raw file), `--out_dir` (the output directory), `--num_levels` (the number of resolution levels) and `--tolerance` (the absolute error tolerance).
The outputs will be multiple files written to the `out_dir/Name` directory, and the main metadata is stored in `out_dir/Name/Field.idx2`. -->

# Formats: progressive on / off
`idx2App` writes one of two formats:

- `--progressive 1` (the default): bit-plane progressive files (format 1.2: compact chunk container, Huffman-coded
  joint significance masks, CDF 9/7 transform of whole levels). Decoding can stop at a coarser precision
  (`--tolerance`), resolution (`--downsampling`) or region (`--first` / `--last`).
- `--progressive 0`: one stream file (stream v7: rANS-coded significance symbols in warps of 32 lanes, raw leaf
  tails), the fastest to encode and decode, always at the encoded precision. Decoding can stop at a coarser
  resolution (`--downsampling`) or a region (`--first` / `--last`): only the warps holding the needed bricks are
  decoded (a warp codes many bricks together, so a small region still decodes whole warps) and only the needed
  part of each level is inverse transformed (C++: `idx2v7::DecompressPart`).

Each format has exactly one variant. `--threads N` encodes / decodes with N CPU threads; in builds with the CUDA codec
(`-DIDX2_CUDA=ON`), `--gpu` encodes or decodes on the GPU (either format; the CPU and the GPU read each other's files).
A progressive decode on the GPU takes the same `--tolerance`, `--downsampling` and `--first` / `--last` options as on
the CPU; a coarser resolution reads and decodes only the levels it needs, while a region is cut from the decoded data.
A stream (`--progressive 0`) decoded on the GPU takes `--downsampling` and `--first` / `--last` as on the CPU.
Files written by earlier versions of idx2 (formats 1.0 and 1.1, streams v6 and older) cannot be read.

# Using the `idx2App` command line tool to decode idx2 to raw
```
idx2App --decode Miranda/Viscosity.idx2 --downsampling 1 1 1 --tolerance 0.001
```

`--downsampling` specifies the desired downsampling passes along each axis (each pass halves the number of samples along an axis), and `--tolerance` to specify the desired absolute error tolerance.
<!-- The output will be written to a raw file in the current directory. -->
Optionally, use `--first x_begin y_begin z_begin` and `--last x_end y_end z_end` (the end points are inclusive) to specify the region of interest instead of decoding the whole field.

# Using the C++ API to read from an idx2 dataset to memory

See the `Source/Applications/idx2Samples.cpp` file for an example of how to use idx2's C++ API.
With CMake, build the `idx2` library and link it against your project. Then, just `#include <idx2.h>` to use it.

Multi-threaded encoding and decoding runs best under `OMP_WAIT_POLICY=passive`. On a shared machine, 16-thread runs
under libgomp's default policy were up to 1.7x slower, and the same run repeated could take up to 4-6x longer. On Linux, executables that link
the static `idx2` library get the passive policy without doing anything, unless `OMP_WAIT_POLICY` is already set
(`Source/Core/idx2WaitPolicy.cpp`). A shared library or Python module that links idx2 cannot change the policy of
its host process: set `OMP_WAIT_POLICY=passive` in the environment before the process starts.

<!-- For instructions on using the library, please refer to the code examples with comments in `Source/Applications/Examples.cpp`. -->

# References
[Efficient and flexible hierarchical data layouts for a unified encoding of scalar field precision and resolution](https://ieeexplore.ieee.org/document/9222049)
D. Hoang, B. Summa, H. Bhatia, P. Lindstrom, P. Klacansky, W. Usher, P-T. Bremer, and V. Pascucci.
2021 - IEEE Transactions on Visualization and Computer Graphics

For the paper preprint and presentation slides, see http://www.sci.utah.edu/~duong
