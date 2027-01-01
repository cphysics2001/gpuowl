# PRPLL candidatepool2 hybrid radix 7

This experimental build identifies itself as `ntt-7ee576c-wavefront-candidatepool2-hybrid7`.
It extends the existing candidatepool2 release at
`PRPLL-wavefront-candidatepool2-20261109/PRPLL-NTT_Linux_CUDA_13.2.1/source.tar.gz`.
The input source archive SHA-256 is
`8d641f4a12c6e606425776580d483f2e8ee09671ab2d7f320f082bd76b966249`.
The source is distributed under the accompanying LICENSE.

## Scope

The extra search runs once during per-entry execution tuning on NVIDIA CUDA
with assembly enabled, for the exact geometry `4:512:7:512` (FP32, GF31,
GF61). For variant 202 the existing maximum exponent is 183419296. The
kernel sources, exponent limits, type 1 search, OpenCL path and other
geometries retain their original algorithms. Each selected profile is
stored against the exact FFT entry. Global tuning of a representative shape
keeps its existing candidates.

| Group | Candidates |
| --- | --- |
| Radix 7 | Compare GF61 dot products off and on, including a joint trial with fold mode 1. |
| Middle transform | Compare direct, reduced and full coefficient tables. Each scaled field uses a full table on input and output. Include one deferred GF61 schedule. |
| In-place transpose | Compare mode 2 with GF61 tiles 8 and 16 when in-place transforms are active. |
| GF61 tail | Compare vector exchange 14 with padding 3, 16-byte shuffles and zero hack disabled. Require a double-wide single kernel, unit LDS multiplier, LDS padding and no alternate tail search. |

The existing comparison accepts a group winner at a time reduction greater
than 0.3%. The final choice must also pass the existing fresh A/B/B/A
comparison. The original timed execution path checks the PRP calculation.
No GPU timing or correctness claims are implied by the host tests.

## Linux CUDA

Build from the extracted source directory with a CUDA development toolkit.
The Makefile also accepts NVRTC_ROOT and PTXC_ROOT for separate compiler
archives.

```sh
make -j4 CUDA=1 STATIC_RUNTIME=1 STATIC_CUDA=1
prpll="$PWD/build-cuda/prpll"
scratch=$(mktemp -d ./hybrid7-run.XXXXXXXX)
(cd "$scratch" && "$prpll" -fft 4:512:7:512 -tune execution,quick=7,warmup=0,tk=0)
```

A regular `-tune` also runs the extension when this geometry reaches
per-entry execution tuning. The focused command creates a private working
directory and starts with the default variant 202. The execution pass times
the prime immediately below the FFT capacity. For production comparisons,
use the same exponent, working settings, iteration count and clocks on both
builds, and compare the output residue.

## Host regression tests

From the source directory, run the following with a C++20 compiler. The
test links the real tune file parser, settings merge and FFT geometry code.
GPU discovery and proof functions abort if called. The test simulates
candidate selection and never measures GPU performance.

```sh
tmp=$(mktemp -d ./hybrid7-host.XXXXXXXX)
c++ -std=c++20 -O1 -Isrc test/test_hybrid7.cpp test/hybrid7_host.cpp \
  src/Args.cpp src/FFTConfig.cpp src/TuneEntry.cpp src/CycleFile.cpp \
  src/File.cpp src/log.cpp src/common.cpp src/timeutil.cpp src/fs.cpp \
  -pthread -o "$tmp/check"
(cd "$tmp" && ./check)
```

The deterministic starting profile exercises four groups, twelve distinct
alternatives and four skipped duplicates. The test checks 72 combinations
of tail and LDS guards, command-line precedence, and exact per-entry
serialization and reload. Different starting profiles can change the counts.
