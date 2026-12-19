# cuda-stereo-occupancy

[![build](https://github.com/yin-ye/cuda-stereo-occupancy/actions/workflows/build.yml/badge.svg)](https://github.com/yin-ye/cuda-stereo-occupancy/actions/workflows/build.yml)

**Stereo depth estimation and a bird's-eye occupancy grid, written from scratch in CUDA.**

Two rectified camera images go in. The program computes a census transform, a Hamming matching-cost volume, 8-path Semi-Global Matching, and winner-takes-all with sub-pixel refinement. It then runs a left-right consistency check and a median filter, reprojects every pixel to 3D, and votes the points into a 10 cm occupancy grid. Every stage is a hand-written CUDA kernel with no CUDA libraries, and every one matches a plain C++ reference **bit for bit**.

C++17 · CUDA · OpenCV (image I/O only) · GoogleTest · CMake · Ubuntu (Windows supported) · evaluated on KITTI 2015

![Pipeline overview](docs/diagrams/pipeline.svg)

---

## Highlights

- **SGM with one warp per path.** Each of the 8 directional passes is a dynamic-programming sweep. A warp walks one path, its 32 lanes hold the 128 disparities in registers, neighbouring disparities come from warp shuffles, and the per-pixel minimum is a shuffle butterfly. There is no shared memory and no `__syncthreads` ([`sgm.cu`](src/stereo/sgm.cu)).
- **Coalesced memory layout.** The cost volume is stored `[y][x][d]`, so at every step of every path, in any direction, a warp reads one pixel's 128 costs as a single 128-byte transaction.
- **Census transform with a shared-memory tile** and a 62-bit descriptor per pixel, so the matching cost is one `__popcll` ([`census.cu`](src/stereo/census.cu)).
- **Cleanup that is cheap and principled.** Uniqueness test, sub-pixel parabola fit, and a left-right check that gets the right-image disparity from the *same* aggregated volume, so no second SGM pass is needed. Then a 3×3 median over valid pixels only ([`disparity.cu`](src/stereo/disparity.cu)).
- **From depth to a map.** A fused kernel reprojects each pixel (`Z = f·B/d`) and votes it into a road or obstacle bin with `atomicAdd`. A second kernel classifies the 400×400 grid into free, occupied or unknown ([`occupancy.cu`](src/mapping/occupancy.cu)).
- **Bit-exact against a CPU reference.** Census, cost volume, aggregated volume, final float disparity and occupancy grid are all compared exactly against [`cpu_reference.cpp`](src/cpu_reference/cpu_reference.cpp) for D = 64, 128 and 256, with 4 and 8 paths, on odd image sizes.
- **Measured against a known baseline.** `cso_eval_kitti` scores the KITTI 2015 training set with the official D1 metric, and can run the same images through OpenCV's `StereoSGBM` for comparison.

## Results

> KITTI 2015 training set (200 pairs, about 1242×375), 128 disparities. Produced with [`scripts/bench.sh`](scripts/bench.sh). Raw logs are in [`bench/`](bench/).

| Method | Hardware | D1-all (%) | Density (%) | Time per pair (ms) |
|---|---|---|---|---|
| This repo, 8 paths | RTX 4070 | – | – | – |
| This repo, 4 paths | RTX 4070 | – | – | – |
| Same algorithm, C++ reference | CPU (1 thread) | – | – | – |
| OpenCV `StereoSGBM` (MODE_HH) | CPU | – | – | – |

<!-- Fill from bench/results/... after running scripts/bench.sh, and add a disparity + occupancy example image to docs/images/. -->

D1-all counts pixels that are wrong (error over 3 px *and* over 5 %) **or missing**, so the left-right check trades a little density for fewer bad matches.

## How it works

### 1. Census transform and matching cost

![Census transform](docs/diagrams/census.svg)

Census compares each pixel with its 62 neighbours in a 9×7 window and stores one bit per comparison. Two pixels match well when their bit patterns agree, so the cost for disparity *d* is `popcount(census_L(x) XOR census_R(x − d))`. Because only the *ordering* of intensities matters, the cost is unaffected by brightness and gain differences between the two cameras.

Each 32×8 block loads its pixels plus a 4/3-pixel apron into shared memory once. Without that, every pixel would be read up to 63 times. The cost kernel writes four disparities per thread as one 32-bit word, so a warp writes 128 contiguous bytes.

### 2. Semi-Global Matching

![SGM aggregation](docs/diagrams/sgm.svg)

Picking the cheapest disparity per pixel on its own gives a noisy map. SGM adds a smoothness term along 8 straight paths through the image: a small penalty P1 for changing disparity by 1, which allows slanted surfaces, and a large penalty P2 for bigger jumps, which allows real depth edges. Each path is a 1D dynamic program, and the 8 results are summed.

Paths are independent, so **one warp walks one path**. A row pass uses 375 warps, a column pass 1242, and each diagonal pass 1616 at KITTI size. At each pixel, lane *k* holds disparities 4k to 4k+3 in registers. The `d ± 1` terms that cross a lane boundary come from `__shfl_up_sync` and `__shfl_down_sync`, and `min_k L` is a 5-step `__shfl_xor_sync` reduction. The previous minimum is subtracted at every step, which keeps the 8-path sum comfortably inside `uint16`.

### 3. Choosing and cleaning the disparity

- **Winner takes all.** One warp per pixel reads the 128 aggregated costs (coalesced) and finds the minimum by packing `cost << 16 | d` into one integer, so ties go to the smaller disparity, as on the CPU.
- **Uniqueness.** The pixel is rejected unless the best cost beats the runner-up (excluding *d* ± 1) by 5 %.
- **Sub-pixel.** A parabola through the costs at *d* − 1, *d* and *d* + 1 places the minimum between integers.
- **Left-right check.** The right image's disparity is `argmin_d S(x + d, d)`, read from the *same* volume, so no second matching pass is needed. Pixels where left and right disagree by more than 1 px, which are typically occlusions and mismatches, are rejected.
- **Median.** A 3×3 median over valid neighbours only removes isolated outliers without spreading invalid holes.

### 4. Occupancy grid

![Occupancy grid](docs/diagrams/occupancy.svg)

With the calibration (focal length *f*, baseline *B*, principal point), each valid pixel becomes a 3D point. Its height above the road (camera height minus *Y*) decides its vote:

- within ±0.2 m of the road plane → **free**;
- between 0.3 and 2.5 m → **obstacle**;
- anything else (overhanging trees, noise below the road) is ignored.

Votes are accumulated with `atomicAdd` into a 40 m × 40 m grid of 10 cm cells. A cell is **occupied** with 3 or more obstacle votes, **free** if the road was seen there, and **unknown** otherwise, which includes the shadow behind every obstacle.

## Correctness

The integer stages and the floating-point maths are written identically on both sides. Exact IEEE division is used, and fused multiply-add is disabled with `--fmad=false` on the GPU and `-ffp-contract=off` on the CPU. That lets the tests demand **exact** equality rather than a tolerance:

| Test | Checks |
|---|---|
| `StereoGpuTest.EveryStageMatchesCpuExactly` | census, cost volume, aggregated volume, final disparity and occupancy are identical to the CPU, for D = 64/128/256, 4 and 8 paths, odd sizes |
| `StereoGpu.RecoversShiftedPlane` | a synthetic plane with a known shift of 23 px is recovered for more than 98 % of pixels |
| `StereoGpu.OccupancyFromKnownPlaneMatchesCpu` | a flat-road disparity ramp produces the same votes and cells on both sides, and comes out mostly "free" |
| `test_cpu_reference` | census bit layout, cost edge cases, sub-pixel vertex, LR check, median, KITTI calibration parsing, the D1 rule |

## Build and run (Ubuntu 22.04 / 24.04)

Requirements: an NVIDIA GPU with compute capability 8.0 or newer, CUDA Toolkit 12.x, and OpenCV (any 4.x).

```bash
scripts/install_deps_ubuntu.sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89    # 89 = RTX 40xx; omit to build for 80/86/89/90
cmake --build build -j
ctest --test-dir build --output-on-failure

scripts/download_kitti.sh                            # KITTI 2015 stereo (about 2 GB), see its licence
```

```bash
# One pair: disparity, occupancy grid, point cloud, D1 against ground truth
./build/cso_run --left  data/kitti2015/training/image_2/000000_10.png \
                --right data/kitti2015/training/image_3/000000_10.png \
                --gt    data/kitti2015/training/disp_occ_0/000000_10.png \
                --calib data/kitti2015/training/calib_cam_to_cam/000000.txt --ply

# The whole training set
./build/cso_eval_kitti --root data/kitti2015/training --calib-root data/kitti2015/training

# Same images through OpenCV's StereoSGBM, or the single-threaded reference
./build/cso_eval_kitti --root data/kitti2015/training --count 20 --backend opencv
```

`cso_run` writes `disparity.png` (colour-mapped), `disparity_kitti.png` (16-bit, KITTI format), `occupancy.png` and, with `--ply`, `cloud.ply`, which you can open in MeshLab or CloudCompare.

### Windows

Install the CUDA Toolkit and OpenCV (the official Windows release works), then:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -DCMAKE_CUDA_ARCHITECTURES=89 -DOpenCV_DIR=C:/opencv/build
cmake --build build --config Release
```

Add OpenCV's `bin` folder to `PATH` before running.

## Profiling

```bash
nsys profile -t cuda,osrt -o cso ./build/cso_run --left L.png --right R.png --repeat 50
ncu --kernel-name regex:"sgmPath|census|matchingCost|wta" --set full -o cso_kernels \
    ./build/cso_run --left L.png --right R.png --repeat 1
```

Configure with `-DCSO_PTXAS_VERBOSE=ON` to see register and shared memory use per kernel.

## Project layout

```
src/
  stereo/          census.cu, sgm.cu, disparity.cu (+ shared types and launchers)
  mapping/         occupancy.cu: reprojection, voting, classification
  stereo_pipeline  owns the buffers, runs the chain, times each stage with CUDA events
  cpu_reference/   bit-exact single-threaded C++ version of every stage
  io/              images, KITTI disparity/calibration, PLY, D1 scoring (OpenCV)
  apps/            cso_run (one pair) and cso_eval_kitti (benchmark)
tests/             GoogleTest: CPU maths + exact GPU-vs-CPU comparison
scripts/           dependencies, KITTI download, benchmark
docs/              design notes and diagrams
```

More detail on the design decisions is in [`docs/design.md`](docs/design.md).

## Limitations and next steps

- The 8 path passes run one after another into a single sum. Running them concurrently on separate streams, each with its own buffer, would raise GPU occupancy, especially for row passes, which only have 375 warps.
- The road is assumed flat, with the camera level at a known height. Fitting the ground plane with RANSAC on the GPU would handle slopes and pitch.
- The occupancy grid is rebuilt from each frame. Fusing frames over time (log-odds updates with ego-motion) is the natural next step.
- No speckle filter yet. Small invalid islands remain after the median.

## Credits and licence

MIT licence (see [LICENSE](LICENSE)). SGM is from H. Hirschmüller, *Stereo Processing by Semiglobal Matching and Mutual Information* (PAMI 2008). The warp-per-path mapping follows D. Hernandez-Juarez et al., *Embedded real-time stereo estimation via Semi-Global Matching on the GPU* (ICCS 2016). KITTI 2015 is by M. Menze and A. Geiger, and is not included in this repository.
