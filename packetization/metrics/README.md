# Quality and paired analysis

`scores(clean, damaged, ssim, lpips, reason)` consumes RGB MSE values. A failed decode has a reason, null MSE, and a false flag. PSNR is null for failure or zero MSE. A failure never leaves the denominator.

`Panel(methods, samples, channels, repeats, frames).matrix(rows)` requires the full rectangular design, unique indices and exactly paired sources, clean errors and erased packets. Frames are 1-based and repetitions 0-based. Its axes are method, source, channel, repetition and frame. `summary` reports equal-weight scores in percent and diagnostics. Each oracle chooses a single method per source, channel, source/channel or complete trace.

`compare` returns the preregistered difference in percentage points with a paired 10,000-draw video bootstrap. The numerical gate alone does not certify success. Freeze the candidate, applicable baselines, scope and code before held-out evaluation.
