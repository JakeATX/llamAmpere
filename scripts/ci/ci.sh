#!/usr/bin/env bash
# llamampere-ci driver (lane CI-DRIVER). One command pins a build of a candidate and submits the test matrix across Taichi
# GPU0/GPU1 (anysubmit.sh picks the card) and the HOME 3090 Ti (HOME cardq submit.sh), then `collect` writes one results table:
# /mnt/data/surge/handoffs/CI-<sha7>.md. Spec: /home/jakek/home-handover/CI_SUITE.md (the llamampere-ci skill).
#
# First use: the v0.9.3 test candidate int/v093-surge (Nano). /mnt/data is below its disk floor, so state, worktree and build
# go under /home/jakek/v093surge. No v0.9.3 notes exist yet, so T0 runs with --launch-partial.
#   export CI_STATE_ROOT=/home/jakek/v093surge/ci CI_WORK_ROOT=/home/jakek/v093surge NEW_VERSION=0.9.3
#   scripts/ci/ci.sh T0 int/v093-surge --launch-partial --dry-run    # print every build step, job script and submit line; change nothing
#   scripts/ci/ci.sh T0 int/v093-surge --launch-partial              # build + pin, CPU units, launch_check, Windows, submit GPU jobs
#   scripts/ci/ci.sh status  int/v093-surge                          # job and row states (read-only)
#   scripts/ci/ci.sh collect int/v093-surge                          # pull HOME results, write the CI-<sha7>.md table
#   scripts/ci/ci.sh T1 int/v093-surge --launch-partial --speed      # merge gate: + Nano 1-4 users 32K/100K, nano_e21 KLD, decode ABBA
# Nano rows (touched when the diff hits nemochonk/SMQA/GDP, or --touch nano; always on T2): identity on Taichi (nano-3.4) and
# HOME (nano-3.6-S4a), multi-user q4mux3 on HOME, decode ABBA at ~96K (Gemini's fresh2 client), nano_e21 KLD vs the native teacher.
# Gemini (agy) cannot build, submit or run git: another agent or COORD runs the live commands; Gemini reads --dry-run and CI-<sha7>.md.
#
# usage: ci.sh <T0|T1|T2|T2-point> <commit> [options]       plan, build, submit (idempotent: done/queued rows are skipped)
#        ci.sh collect <commit>                              pull results, write /mnt/data/surge/handoffs/CI-<sha7>.md
#        ci.sh status  <commit>                              row/job states only (read-only)
# options:
#   --dry-run            print every job JSON, job script and command; submit, build, push and write nothing
#   --save FILE          append the printed plan to FILE
#   --base <tag|sha>     previous release (default: newest release tag by creation date)
#   --preflight-only     Linux, fenced CPU checks and offline launch check only. No Windows or GPU work.
#   --launch-partial     T0/T1 only: launch_check is reported but does not gate GPU rows (notes / Windows still pending)
#   --audits-passed SHA  attest both independent release audits passed on this exact full SHA
#   --touch m1,m2        models the change touches (24dense 24ink qwen4 gemma4 nano); default: guessed from the diff
#   --prio N             queue prio (lower runs first; default 50). < 25 only for jobs <= 600 s, or T2 with --release-gate
#   --release-gate       T2 on the final release commit: may use prio 1 (SKILL 0.5)
#   --speed              T1: add the HOME single-user ABBA speed rows (T2 always has them)
#   --no-windows         skip the ci/rc-* push + Windows dispatch (it is routine; use only when it already ran)
#   --allow-rent         T2 small-card real-card rows may create Vast boxes (only via vrent) ...
#   --offer 8=ID,10=ID,12=ID   ... with offer ids COORD picked (never chosen by this tool). Without both: no Vast rows.
#   --skip-build         require existing builds. Never retries a recorded failed build.
# env: CI_STATE_ROOT (default /mnt/data/surge/ci), CI_WORK_ROOT (default /mnt/data/surge), CI_RB2_HOST=taichi|bb3,
#      CI_CAND_RB2_KEY (COORD shared build key), NEW_VERSION=x.y.z[.w], NOTES=/path/to/release-notes.
# The gaming PC is retired (Jake 12-21): no rows go there. After collect, repeat the tier to start deferred small-card rows.
# Hard rules built in: Windows pushes only refs/heads/ci/rc-*, never main/tags, never --force; no secrets on rentals (bins,
# harness and relay-pulled models only); honest min_ram/timeout per job; queue prio rule above; every GPU row runs the previous
# release and the candidate in ONE job (same card).
set -eu
case "${1-}" in parse|supervise) echo 'internal job operation' >&2; exit 2;; esac
here=$(readlink -f -- "${BASH_SOURCE[0]}")
exec /usr/bin/python3 -IB "${here%/*}/ci_driver.py" "$@"
