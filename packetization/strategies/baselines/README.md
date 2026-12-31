# Fixed controls

`layout(name, spec)` returns the packet ID of each coding unit. Spatial orders traverse sites in raster order, rectangular blocks, interleaved rows, a factored 2D grid, padded Hilbert order with outside positions removed, quantized low discrepancy order, or a seeded site permutation. A cut through a long sequence may split a site on the scalar video track. Boundaries use the same floor rule for all layouts. Motion and residual budgets are proportional with exact rounding.

`element_random` shuffles all motion and residual elements jointly. `cross_channel` stripes channels with a cyclic phase offset over sites. `channel_interleave` groups whole channels by their index modulo the number of packets before applying the common cut. These are transplanted rules, not reproductions of separately trained codecs. The paper-level cross-channel label is an operational choice, not an assertion about unpublished code.

For a 4×4 grid and four packets, `grid` recovers the 2×2 parity groups. `qlds` matches upstream site ranking. Its balanced capacity differs slightly from the inclusive first threshold in the original script. Both are checked separately.
