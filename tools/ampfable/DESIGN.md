# AMPFABLE design (Fable's independent AI+ ladder attempt), 2026-11-25

Target: RTX 3090 (sm_86, GDDR6X, 936 GB/s peak), 300 W. Branch `fn/v08-ampfable` (local, off int/v0.8-cand 5308007a5),
worktree /home/jakek/ampfable/wt. Type IDs are dev-only placeholders; nothing public.

Independence: I read only the header (lines 1-13) of OPUS_OPEN_SOURCE_AI_LADDER_CRITIQUE.md, plus a grep for the four
shipped-baseline names to get their numbers. That grep also printed the one-line summary rows of the other team's
candidates (names, bpw, verdict). I did not open H1/H2/H3 or any of their code. Everything below was derived from our
shipped code and my own lab runs.

## What the shipped code does (read first)

- AIF25_U2 / AIF175_U2: sliding-window trellis code. A 16-bit state is hashed with one multiply per weight and the
  four product bytes are summed (dp4a) to a near-Gaussian int8 level; two weights per state (multiplier C and C^2).
  5 bits per pair (2.5 bpw) or 3/4 bits alternating (1.75 bpw). 128-weight circular tiles (16 rows x 8 columns),
  sign + Hadamard rotation per 256 columns, one fp16 row scale per 512 or 640 columns.
- Decode (k_aif_decode_fast): per thread and IMMA, 2 funnel shifts + 14 extract + 16 imul + 16 dp4a + 12 byte_perm,
  about 3.7 integer ops per weight. It is ALU-bound, not bandwidth-bound.
- The CPU reference encoder is plain MSE Viterbi, scale = row rms / codebook rms, two passes for the circular seam.
- Shipped fixed scale blocks need K % 512 == 0 or K % 640 == 0, so K = 1152 and 2304 (all Inkling expert and
  attention-gate shapes) cannot be encoded at 2.5 or 1.75 bpw. AIF175_U2 also skips K = 640.

## Tier 1 and 2 (about 2.5 and 1.75 bpw): the budget says "do not touch the level math"

Bandwidth: at 2.5 bpw the card can deliver 3.0e12 weights/s, at 1.75 bpw 4.3e12. The shipped kernel reaches roughly
a third to a half of that, so every integer op per weight counts and quality must come at zero decode cost.

Rate-distortion: the shipped pair code is 0.57 dB (2.5) and 0.42 dB (1.75) from the Gaussian Shannon bound. So no
format can gain more than about half a dB of reconstruction error at equal bytes. I tested the obvious speed trade:

| idea | ALU per weight (est.) | lab result vs shipped (1 tensor) | verdict |
|---|---|---|---|
| quad state: 4 weights per state, product bytes used directly as the IMMA word (1 imul / 4 w) | ~0.6 | -2.0 dB at 2.5 | rejected, shaping loss |
| quad state, 3-4 hashed terms per byte | ~2.4-3.1 | -0.65 dB at 2.5, -0.27 dB at 1.75 | rejected, trellis memory too short at L=16; needs L=20 (16x encode) to tie |
| pair from one product (2 bytes per level) | ~3.2 | -0.25 to -0.36 dB | rejected |
| sum the hash bytes inside the tensor core (4x IMMA, x replicated) | ~2.9 + 4 IMMA | not run | rejected on paper: an IMMA costs far more issue slots than the 28 ops it saves |

So the level map stays (imul + dp4a is already the cheapest near-Gaussian level on this card). The candidate keeps the
decode op count identical and changes three things the decoder gets for free:

1. **Longer state**: L = 18 at 1.75 bpw (mask constant 0x3FFFF instead of 0xFFFF) and L = 17 at 2.5 bpw (the four
   states of a row share one 32-bit window, so 15 + L <= 32 at 2.5 and 11 + L <= 32 at 1.75; L = 18 at 2.5 would
   cost a second funnel shift per row). Same ops. Encoder cost 4x (L18) / 2x (L17). L = 20 measured no further
   gain at 1.75.
2. **Chained streams**: one circular bit stream per 128-column chunk (16 tiles) instead of per tile. The decoder's
   window wrap changes from "mod tile words" to "mod chunk words", same ops; 16x fewer seams for the encoder.
3. **Scale-block rule for any K % 128 == 0**: n = K/128 chunks split into ceil(n/5) blocks of 4 or 5 chunks
   (640 -> 5; 1152 -> 5+4; 2304 -> 5+5+4+4; 5120 -> 8x5; 6144 -> 10 blocks). Never more scale bytes than the shipped
   512/640 layouts, and it covers K = 640 / 1152 / 2304. The kernel reads a per-chunk offset table (2 words per
   chunk step) instead of the fixed SCALE_CHUNKS template argument.
   Plus encoder-only: codebook stretch 1.04 at 2.5 bpw.

Expected: +0.15 to +0.2 dB at 2.5, +0.1 dB at 1.75, same or fewer bytes, decode ops unchanged (so "at least as
fast" holds by construction; to be confirmed by microbench). This is a small quality win. The honest reading is that
the shipped pair code sits near the frontier; the larger KLD levers at these rates are outside the format
(Hessian error feedback in the encoder, per-tensor bit allocation) and are listed as rows, not claimed.

Dev names: `AMPF25` (pair, 5 bits, L17, chained, chunk rule), `AMPF175` (pair, 3/4 bits, same).

## Tier 3 (8 and 6.5 bpw): fragment-native int8, integer sub-scales, zero or near-zero decode ALU

Bandwidth: at 8 bpw the card can deliver 9.4e11 weights/s; one m16n8k32 IMMA consumes 512 weights per warp, so the
tensor cores need only ~1.8e9 IMMA/s (a few percent of capacity). Decode is purely bandwidth-bound if the weights
need no per-weight ALU. So: fewer bytes = faster, and spare tensor-core and ALU capacity can buy quality.

- **Storage is the IMMA A-fragment.** Rotated (same sign + Hadamard as AI+) int8 weights, stored in fragment byte
  order per 16 x 32 block (512 bytes; lane l owns bytes 16l..16l+15). The decode kernel does LDG.128 -> mma, no
  unpack, no shared-memory staging.
- **Integer sub-scale per (row, 32 columns)**, 6-bit index, d = 32 + i (32..95). One IMMA covers exactly one
  32-column block and its four int32 results are per row, so the sub-scale is applied as 4 IMADs per IMMA, in
  integers. No int -> float conversion per 32 columns (the stock Q8_0 path pays one per accumulator per IMMA for
  its per-32 fp16 scale). Sums stay in int32 across an activation-scale block (worst case 9.8e8).
  This recovers what Q8_0 / Q6_K get from per-32 / per-16 block scales (clip range follows the block maximum).
- **Mid-rise levels** (value = step * (2q + 1)); the constant is folded with a per-(token, 32 columns) activation
  sum that the activation-prep kernel writes next to the int8 activations.
- **Row scale** fp16 per row per scale block (chunk rule above).
- `AMPF8` (8-bit): 2048 + 48 bytes per 16 x 128 chunk + row scales = 8.21-8.22 bpw (Q8_0: 8.5, -3.3%).
- `AMPF6` (6.5 tier): **D4\* coset code**. 6-bit magnitude per weight plus one shared half-step bit per 4 weights:
  u = 2m + c. The union of the integer grid and the half-shifted grid is the D4* lattice: +1.5 dB from the doubled
  point density and +0.37 dB from the lattice cell, for 0.25 bpw, where plain base-76 packing gives +1.5 dB for the
  same bits. Decode per IMMA is about 18 integer ops for 16 weights (three AND for three words, 8 ops for the
  fourth word that lives in the spare top-2-bit lanes, 2 ops to spread the coset nibble, 4 LEA), about 1.1 ops per
  weight against 3.7 for the trellis kernels, so it stays bandwidth-bound. 1600 + 48 bytes per chunk + row scales
  = 6.46-6.47 bpw (Q6_K: 6.5625, -1.4%). The four weights of a coset group are the same byte lane of the four
  fragment words (2 rows x 2 columns), so one spread word serves all four registers.
- **16-bit activations at N <= 8** (one lever, separate turn): split x into hi*16 + lo and issue two IMMAs. Decode
  has the tensor-core headroom; it removes the int8 activation noise (about 44 dB) that otherwise caps an 8-bit
  format's measured KLD, and E21 runs at ub 5 so it is the path the panel scores. Prefill keeps one IMMA.
- Prefill: weights are already int8 tiles; the GEMM stages 512-byte blocks with cp.async and applies the sub-scale
  with 4 IMADs per IMMA. Fewer non-tensor ops per IMMA than the stock Q8_0 prompt path. (Design estimate; kernel
  not written yet.)

## Process

Writer/harness split: I write code and the lab; a separate harness agent runs queue jobs and returns numbers. One
lever per kernel turn, ptxas -v register/stack audit for each kernel, tensor cores first (both tiers put the dot
product, and in tier 3 everything except the sub-scale, on IMMA).
Quality: per-tensor reconstruction error in one harness that links the shipped encoders (lab reproduces the shipped
AIF175_U2 writer to 4 decimals), 16 real tensor cuts (8 Inkling 2 Mini, 8 Qwen3.8 27B, 64 rows each).
