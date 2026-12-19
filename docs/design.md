# Design notes

## 1. Census + Hamming instead of absolute differences or mutual information

**Decision.** Use a 9×7 census transform and Hamming distance as the matching cost.

**Why.** Census only depends on the ordering of intensities, so exposure or gain differences between the two cameras don't change it. KITTI has plenty of both. The cost is a single `popcount`, and 62 bits fit in one register.

**Alternative.** Mutual information, as in the original SGM paper, is more accurate but needs an iterative estimate per image pair. AD-census blends both at extra cost.

## 2. Cost volume layout `[y][x][d]`

**Decision.** Store each pixel's D costs contiguously.

**Why.** Every SGM direction walks *pixels*, so at each step a warp needs all D costs of one pixel. With this layout that is one 128-byte transaction, whatever the direction. A `[d][y][x]` layout would favour WTA-style per-pixel kernels but make diagonal paths gather from D separate rows.

**Cost.** WTA also benefits, since one warp reads one pixel's costs coalesced, so no transpose is needed anywhere.

## 3. One warp per SGM path, disparities in registers

**Decision.** A path is sequential, but paths are independent. Map one path to one warp, D/32 disparities per lane, and pass neighbours with shuffles.

**Why.** There is no shared memory, no block-level synchronisation, and the per-step minimum is a 5-step shuffle reduction. Register use is small (about 4×D/32 values), so occupancy is limited by how many paths there are, not by resources.

**Known limit.** A row pass has only H = 375 paths, which is too few warps to fill a large GPU. Running the eight directions concurrently, each into its own buffer, and summing afterwards is the documented next step.

## 4. Right disparity from the same volume

**Decision.** Compute `dR(x) = argmin_d S(x + d, d)` from the left-referenced aggregated volume.

**Why.** It gives the left-right check without a second census, cost and SGM pass on swapped images, which would roughly double the work. The result is not identical to a full right-referenced SGM, but it is standard practice (it is what OpenCV's SGBM does) and catches the same occlusion errors.

## 5. Bit-exact CPU reference

**Decision.** Write the CPU reference with the *same* formulas, tie-breaking and rounding, and compile both sides without FMA contraction (`--fmad=false`, `-ffp-contract=off`).

**Why.** Tolerance-based tests can hide off-by-one indexing bugs in the aggregation, which is where SGM implementations usually go wrong. Exact equality on random images, odd sizes and all D and path settings leaves no room for those.

**Cost.** Disabling FMA slightly slows the few floating-point kernels (sub-pixel and reprojection). They are a tiny share of the runtime. Integer stages are unaffected.

## 6. Occupancy from height bands

**Decision.** Classify points by height above an assumed flat road (camera height known), vote with `atomicAdd`, then threshold.

**Why.** It is simple, fully parallel and easy to check. The flat-road assumption holds well on KITTI. A RANSAC ground-plane fit is the next step for hilly roads or a pitching vehicle.
