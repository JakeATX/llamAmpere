# Preset checks before release

Current owner order (2026-11-17T04:48Z): 8dense is headless-only, with 204800 configured context and the mtp-dm.gguf drafter overlay (0.7.1 option B, owner 2026-11-19; REL071 RTX 3070 peak 7,607 MiB) and 500 MiB free. `8dense headed` notes this and uses the same defaults. Headed 10dense uses 180224 context; headed 12dense uses 196608 (CUDA graphs back on since a1c38b690, preset 2026-11-21.1, with `GGML_CUDA_GRAPH_MAX_ROWS=16`). Headless 10/12 retain 212992/262144; 12dense headless full-context fit is unverified. Explicit CLI flags and shell environment retain precedence. Sources: common/preset.cpp and the SMALLUB real-card results in V07/PRESETS/SOL_HANDOFF.md; owner COORD-bc. Re-check / update every preset against final 0.7 measurements before ship.

Owner ruling 2026-11-17T05:24Z cancels the small-card RM24H change and its smoke test. All small presets retain auto:65536, explicit q8_0 draft K/V and their existing draft windows to preserve memory fit. RM24H needs full-context draft KV, estimated to add at least 150 MiB at 204800, beyond the measured small-card margins. The 24dense profile is unchanged. No speed or final fit claim.

Each preset needs validation on the final combined build with its matching model and sidecar files. Historical results do not validate a new build.

| Preset | Required checks |
| --- | --- |
| 24dense | Load and decode below 23,552 MiB; one to four users, asymmetric context reservations, populated prompt-cache save/restore. With one slot the preset drafts with window 0, gdn-replay off and adaptive depth 3 to 7, so DSJ/RM24H is selected automatically (checked for v0.7.1 on an RTX 3090); with `-np 2` to `4` it keeps window 4096, gdn-replay on and depth 4 to 5. Packed masks remain opt-in. |
| 12dense | Launch, decode and full-context fit below 12,288 MiB on the matching hardware; model, map and index discovery; populated prompt-cache save/restore. |
| 10dense | Launch, decode and full-context fit below 10,240 MiB on the matching hardware; model, map and index discovery; populated prompt-cache save/restore; the diagnostic `LLAMA_SPEC_MB_KL` audit is no longer set by the presets. |
| 8dense | Launch, decode and full-context fit below 8,192 MiB on the matching hardware; model, map and `mtp-dm.gguf` overlay discovery (checked for v0.7.1 on an RTX 3070); populated prompt-cache save/restore. Use the accepted F2 profile with reserve 7 rows, stage strips on, CUDA graphs on with `GGML_CUDA_GRAPH_MAX_ROWS=16` (a1c38b690; earlier checks ran with graphs off), 1% buffer growth and mean chunks on. Remeasure with copy off and check the CPU thread count: earlier measurements used six threads. |
| 16dense | As 12dense at 262144 below 16,384 MiB, with the SJ-KVaRN body on the card (no `LLAMA_LSA_RESIDENT_MIB`, no resident stage; table 2026-11-28.1). |
| 8ink / 10ink / 12ink | Launch, decode and preset-context fit (212992 / 262144 / 262144) below 8,192 / 10,240 / 12,288 MiB; expert-cache auto-size after the fit; drafter off by default (`--card-drafter auto`); 12ink `-b 16384` with `LLAMA_INK_B1=1`; populated prompt-cache save/restore. |
| 24ink / 24ink-mu4 | Launch, decode below 23,552 MiB; the default drafter `Inkling-2-Mini-ATX-Drafter-Q8_0.gguf` found beside the model without `-md` (BUGHUNT f286: a bare launch without `--preset` looks for another name); 24ink-mu4: 4 slots at 425984, separate KV streams, drafter off; populated prompt-cache save/restore. |

All four presets enable `LLAMA_DEEPCTX_LADDER=1`, cleared by ASYMCTX/QC_READY_asymctx_24gb.md under the November 16 23:09 UTC owner order. Checks run at most every 2 seconds of prompt processing and 10 seconds of decode; unchanged sizes keep the existing allocation. The configured ceilings are 2048 for 24dense with one slot (1024 with `-np 2` to `4`, V07/SPEEDREG) and 512/512/512 for 12/10/8dense (8dense 512 since v0.7.2.1, with `GGML_CUDA_LSA_RESIDENT_STAGE=128`). Explicit `-ub` or `LLAMA_ARG_UBATCH` wins, and `LLAMA_DEEPCTX_LADDER=0` keeps static sizing. The HOME smoke does not establish final small-card fit. SMALLPORT owns one rc2 8 GB startup plus short-chat check; SMALLUB owns the separately reopened real-card recheck. No full B8 rerun or extra dynamic-ub fit matrix is required.

Small-card presets support one user. TODO: multi-user for small cards (future).

Explicit flags and shell environment values override profile defaults. Presets do not download models. A launch with explicit sidecar paths does not validate default path discovery. Check natural server and queue exits, actual peak memory, and completed token output.

Copy defaults off. `LLAMA_SPEC_COPY=N` is an explicit opt-in. `GGML_CUDA_DISABLE_GRAPHS` is read by value: unset, empty or `0` keeps graphs on, any other value turns them off; no preset sets it: 8dense and 12dense run with graphs on and `GGML_CUDA_GRAPH_MAX_ROWS=16` (a1c38b690, 2026-11-21).
