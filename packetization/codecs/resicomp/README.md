# ResiComp

Use the published alpha 0.1, lambda 0.0017 checkpoint and IntraSlice. The loader strips the data-parallel prefix and omits resolution-specific attention masks as in the upstream loader. It checks all learned tensors. Input RGB is padded centrally to a multiple of 64. Rates use the native four-step entropy model per packet with the same CPU seed across layouts. No bitstream is transmitted.

One assignment entry controls all channels at one site. The decoder receives a zero-filled latent and a mask. Evaluate the same masked Transformer and synthesis network, retaining the original unclamped RGB range. Report padded-domain quality and a separate crop. The native QLDS audit replays three masks via the pinned built-in ten-packet path, compares estimated BPP and average PSNR, and checks exact all-received reconstruction. The balanced comparison uses the same order with the common integer capacities.
