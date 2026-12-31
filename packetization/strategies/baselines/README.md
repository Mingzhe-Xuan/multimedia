# Fixed controls

`layout(name, spec)` returns the packet ID of each coding unit. Spatial orders traverse sites in raster order, rectangular blocks, interleaved rows, a factored 2D grid, padded Hilbert order with outside positions removed, quantized low discrepancy order, or a seeded site permutation. A cut through a long sequence may split a site on the scalar video track. Boundaries use the same floor rule for all layouts. Motion and residual budgets are proportional with exact rounding.

`element_random` shuffles all motion and residual elements jointly. `cross_channel` stripes channels with a cyclic phase offset over sites. `channel_interleave` groups whole channels by their index modulo the number of packets before applying the common cut. These are transplanted rules, not reproductions of separately trained codecs. The paper-level cross-channel label is an operational choice, not an assertion about unpublished code.

For a 4×4 grid and four packets, `grid` recovers the 2×2 parity groups. `qlds` matches upstream site ranking. Its balanced capacity differs slightly from the inclusive first threshold in the original script. Both are checked separately.

The [ReLViC ablation](https://arxiv.org/html/2608.30202v1) cycles packet IDs along each row. Thus `row` orders by column modulo K. The additional `row_groups` groups entire rows by row modulo K. Equations 12–13 give the fixed permutation and the two-dimensional grid. `fixed_random` uses NumPy seed 0 for a common spatial permutation at a given size. `random` redraws a spatial order per frame. For unequal class sizes the stable group order is cut to satisfy the common capacities. This can move boundary elements to a neighboring packet.

The [GRACE early paper](https://arxiv.org/abs/2210.16639) describes contiguous latent blocks. `flat_block` cuts the complete MV then residual CHW vector, whereas `block` uses spatial rectangles in both planes. `flat_interleave` cycles scalar positions over K, filling the final incomplete cycle in order of the common extra slots. All fourteen video controls are eligible for the common ranking. The nine spatial controls apply to ResiComp.
