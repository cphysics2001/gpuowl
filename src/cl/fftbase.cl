#ifndef WIDE_SHUFFLE
#define WIDE_SHUFFLE 0
#endif
// Copyright (C) Mihai Preda

#include "fft4.cl"
#include "fft8.cl"

// NOTE:  tailSquare, with its ability to optionally define tailSquareZero, does not allow us to know numWG at #include time.
// Thus, we must define macros that take numWG as in input argument.  This could be rectified by making tailSquareZero obey the TAIL_KERNELS setting.

// BCAST_SLOT: variant 2 broadcasts the f > 1 twiddles through a private slot of 2*WG doubles placed after the shufl data of each
// workgroup's LDS region, rather than through the start of the shufl region.  Only for the variant 2 paths with f > 1 partial tabMuls.
#if BCAST_SLOT && VARIANT == 2 && FFT_FP64 && ((WG == 64 && (RADIX == 4 || RADIX == 8)) || (WG == 256 && RADIX == 4) || (WG == 512 && RADIX == 8))
#define LDS_BCAST_BYTES           (2 * WG * 8)
#else
#define LDS_BCAST_BYTES           0
#endif

// This section is not necessary.  On TitanV, CUDA 12.9, I see a 0.5% slowdown when not LDS sharing but compiled with the LDS sharing code.

#if LDSMUL == 1      // Not sharing LDS memory, use simplified code.

#define SHARING_LDS(numWG)        0
#define SBMUL(numWG)              1
#define LDSPAD_COUNT(numWG)       (!LDSPAD ? 0 : RADIX == 4 ? (SHUFL_BYTES == 4 ? WG - 16 : 12) : SHUFL_BYTES >= 16 ? ((WIDE_SHUFFLE & 4) && WG == 64 && RADIX == 8 && DOING_WIDTH ? 35 : 7) : WG == 256 ? (SHUFL_BYTES == 4 ? 252 : 126) : 56)
#define LDS_BCAST_OFFSET(numWG)   ((WG * RADIX + LDSPAD_COUNT(numWG)) * SHUFL_BYTES)
#define LDS_SHUFL_BYTES(numWG)    (LDS_BCAST_OFFSET(numWG) + LDS_BCAST_BYTES)
#define LDS_BYTES(numWG)          (numWG * LDS_SHUFL_BYTES(numWG))

void OVERLOAD LDSinit(void local *lds, const u32 numWG) {
}

local void * OVERLOAD LDSptr(local void *lds, const u32 numWG) {
  return (local char *)lds + ((u32)get_local_id(0) / WG) * LDS_SHUFL_BYTES(numWG);
}

local void * OVERLOAD LDSsharing_ptr(local void *lds, const u32 numWG) {
  return LDSptr(lds, numWG);
}

void OVERLOAD LDSbar(const u32 numWG) {
  bar(numWG, WG);
}

void OVERLOAD LDSbar_with_fence(const u32 numWG) {
  barFence(numWG, WG);
}

void OVERLOAD LDStx_start(local void *lds, const u32 numWG) {
  LDSbar(numWG);
}

void OVERLOAD LDStx_start_with_fence(local void *lds, const u32 numWG) {
  LDSbar_with_fence(numWG);
}

void OVERLOAD LDStx_end(local void *lds, const u32 numWG) {
}


// This section handles both cases of sharing and not sharing LDS memory

#else

// LDS access is shared if the kernel processes multiple independent workgroups, the user settable LDSMUL is more than one, and the GPU allows barriers on a subset of threads
#define SHARING_LDS(numWG)        (numWG > 1 && LDSMUL > 1 && (NVIDIAGPU || WG <= WAVEFRONT))
// If sharing LDS access, LDSMUL sets a limit on how many workgroups share the same LDS memory.  Sharing LDS allow shufl to use a multiple of SHUFL_BYTES.
#define SBMUL(numWG)              (!SHARING_LDS(numWG) ? 1 : numWG >= LDSMUL ? LDSMUL : numWG)
// Calculate the LDS padding used by shufl.  The 4-byte RADIX == 4 cases need WG - 16 ints: 16 after every 64 for f == 16.
#define LDSPAD_COUNT(numWG)       (!LDSPAD ? 0 : RADIX == 4 ? (SBMUL(numWG) * SHUFL_BYTES == 4 ? WG - 16 : 12) : SBMUL(numWG) * SHUFL_BYTES >= 16 ? 7 : WG == 256 ? (SBMUL(numWG) * SHUFL_BYTES == 4 ? 252 : 126) : 56)
// LDS_SHUFL_BYTES is the number of LDS bytes *allocated* for each workgroup (SBMUL > 1 means the workgroup can *access* some multiple of LDS_SHUFL_BYTES)
#define LDS_SHUFL_BYTES(numWG)    ((WG * RADIX + LDSPAD_COUNT(numWG)) * SHUFL_BYTES)
#define LDS_BCAST_OFFSET(numWG)   LDS_SHUFL_BYTES(numWG)     // Unused: variant 2 is not supported when sharing
// The workgroups are partitioned into groups of SBMUL that share one LDS region and one semaphore.
// SBMUL need not divide numWG, so round up: the last group is short but still spans SBMUL regions and
// owns a semaphore of its own.  Allocating only numWG regions, and only ever four semaphores, is not
// enough then -- LDSsharing_ptr hands out a region past the end of the array and LDSinit leaves the
// last semaphore uninitialised.  With SBMUL == 1, which is every configuration that does not opt into
// sharing, all of this is numWG regions and no semaphores, exactly as before.
#define LDS_GROUPS(numWG)         ((numWG + SBMUL(numWG) - 1) / SBMUL(numWG))
#define LDS_REGIONS(numWG)        (LDS_GROUPS(numWG) * SBMUL(numWG))
#define LDS_SEM_OFFSET(numWG)     (LDS_REGIONS(numWG) * LDS_SHUFL_BYTES(numWG))
#define LDS_BYTES(numWG)          (LDS_SEM_OFFSET(numWG) + (SHARING_LDS(numWG) ? LDS_GROUPS(numWG) * 4 : 0))

// Variant 2 keeps its own pointer into the shared region (partitioned_lds) and both reads and writes it
// in partial_tabMul4/8 outside the LDStx lock, with only a bar(WG) that does not cover the other
// workgroups sharing that memory.  That is what the "partitioned_LDS is a nightmare" note was about, so
// refuse the combination rather than corrupt quietly.  This also keeps LDSptr's truncating divide out of
// reach: it is only inexact when sharing rounds LDS_SHUFL_BYTES off a 16-byte boundary, and variant 2 is
// its only caller.
#if VARIANT == 2
#error LDSMUL > 1 is not supported with FFT variant 2 (partial_tabMul touches the shared LDS region outside the lock)
#endif

// shufl dispatches on SBMUL * SHUFL_BYTES with branches for >= 16, == 8 and == 4 and no fallback, so a
// product of 12 would return with the data unexchanged and no diagnostic.  Only SBMUL == 3 can produce
// it.  Rejecting on LDSMUL is slightly stronger than necessary -- a call with numWG < 3 would have come
// out at SBMUL < 3 -- but numWG is a runtime argument, and a build error beats silently wrong results.
#if LDSMUL >= 3 && SHUFL_BYTES == 4
#error LDSMUL >= 3 with SHUFL_BYTES == 4 gives SBMUL * SHUFL_BYTES == 12, which no shufl branch handles
#endif

// Initialize access to LDS memory.  It may be advantageous to have independent workgroups share access to LDS memory via a lock controlling a critical section.
// This may let a kernel use less LDS memory, or have each workgroup use more LDS memory to perform fewer passes of writing and reading LDS memory.
void OVERLOAD LDSinit(void local *lds, const u32 numWG) {
  // Init semaphores to unlocked state
  if (SHARING_LDS(numWG)) {
    if (get_local_id(0) == 0) {
      volatile local int *semaphores = (volatile local int *)(((local char *) lds) + LDS_SEM_OFFSET(numWG));
      // One per sharing group, and every group that exists: the highest index in use is
      // (numWG - 1) / SBMUL, which the old numWG / SBMUL bound missed whenever SBMUL did not divide numWG.
      for (u32 i = 0; i < LDS_GROUPS(numWG); i++) semaphores[i] = 0;
    }
    bar();
  }
}

// Return a pointer to the LDS memory allocated for this workgroup.  If SBMUL is greater than 1, workgroup may use additional memory by sharing
// with other workgroups and using locks to control access.
local void * OVERLOAD LDSptr(local void *lds, const u32 numWG) {
  return (local char *)lds + ((u32)get_local_id(0) / WG) * LDS_SHUFL_BYTES(numWG);
}

// Return a pointer to the LDS memory this workgroup is allowed to access when sharing with other workgroups.
local void * OVERLOAD LDSsharing_ptr(local void *lds, const u32 numWG) {
  if (!SHARING_LDS(numWG)) return LDSptr(lds, numWG);
  return (local char *)lds + ((u32)get_local_id(0) / WG / SBMUL(numWG)) * SBMUL(numWG) * LDS_SHUFL_BYTES(numWG);
}

// Wait for all of a workgroup's threads to arrive.
// NOTE: A "workgroup" is an independent group of threads doing FFT work (see WMUL in carryFused or TAIL_KERNELS=2).
void OVERLOAD LDSbar(const u32 numWG) {

  // No early return for WG <= WAVEFRONT here: bar(WG) and barsync() below both decide that for themselves,
  // by what the hardware guarantees rather than by size alone, and returning early would skip the warp
  // reconvergence and LDS fence they do on hardware that is not in lock-step.

  // If were not using semaphores to share LDS access, perform a standard bar.  The standard bar is free to implement a full bar across
  // all threads if that is more efficient than a bar across a subset of threads.
  if (!SHARING_LDS(numWG)) {
    bar(numWG, WG);
    return;
  }

  // Barrier on a subset of threads.
  barsync(numWG, WG);
}

// Wait for all of a workgroup's threads to arrive.  Skipping a local memory fence is NOT permitted.
// Since optional local memory fence is for Radeon VII class GPUs and those GPUs do not support
// barrier on a subset of threads, simply turn LDSbarFence calls into LDSbar calls.
void OVERLOAD LDSbar_with_fence(const u32 numWG) {
  LDSbar(numWG);
}

// Start a new LDS access transaction.  This is required for sharing LDS memory with other workgroups.
// Historically, each workgroup had its own LDS area, and shufl routines performed a bar(WG) at the start of accessing LDS but not at the end.
// After calling shufl, a bar(WG) was required before next LDS memory usage.  All routines that use LDS memory OBEYED THIS PROTOCOL
// of bar(WG) before LDS use (full bar() if writing outside the workgroup's LDS area) and no bar(WG) after last use (full bar() if reading from
// outside the workgroup's LDS area).  If we're not sharing LDS access among multiple workgroups, maintain this historical implementation.
// If sharing LDS we have NEW REQUIREMENTS.  LDStx_end performs an LDSbar because workgroups write to more than just their own LDS area.  The LDSbar
// ensures the reads have completed before any future writes.  When accessing LDS memory without LDStx calls (see shufl_carries_up in carryFused and
// reverseLines in tailutil) they too must perform a bar() after the last read from LDS.
// NOTE: Pass in the original LDS pointer, not the pointer returned by LDSptr or LDSsharing_ptr.
void OVERLOAD LDStx_start(local void *lds, const u32 numWG) {
  // If each workgroup has its own LDS area, then no locks are needed to access shared memory.  Use the historical model of requiring a barrier before LDS access.
  if (!SHARING_LDS(numWG)) {
    LDSbar(numWG);
    return;
  }
  // Have first thread in a workgroup lock the semaphore controlling access to LDS memory
  if (get_local_id(0) % WG == 0) {
    volatile local int *semaphores = (volatile local int *)(((local char *) lds) + LDS_SEM_OFFSET(numWG));

    // Lock semaphore (set to one) to gain access to critical section
    // Spin until the semaphore was observed unlocked: cmpxchg returns the old value, so anything other
    // than 0 means the lock was not taken.  Testing for 1 alone would let any other value through here
    // without the lock, and LDStx_end would then clear a semaphore this workgroup never owned.
    while (atomic_cmpxchg(&semaphores[get_local_id(0) / WG / SBMUL(numWG)], 0, 1) != 0);
  }
  LDSbar(numWG);
}

// Like LDStx_start but requires a local memory fence.  Like LDSbar_with_fence, never needed in practice.
void OVERLOAD LDStx_start_with_fence(local void *lds, const u32 numWG) {
  LDStx_start(lds, numWG);
}

// End an LDS access transaction
// NOTE: Pass in the original LDS pointer, not the pointer returned by LDSptr or LDSsharing_ptr.
void OVERLOAD LDStx_end(local void *lds, const u32 numWG) {
  // Historically, no trailing LDSbar is required when not sharing LDS memory.
  if (!SHARING_LDS(numWG)) return;

  // Since we are sharing LDS areas among multiple workgroups, we must wait for all of a workgroup's threads to finish their LDS access.
  LDSbar(numWG);
  // Unlock the semaphore
  if (get_local_id(0) % WG == 0) {
    volatile local int *semaphores = (volatile local int *)(((local char *) lds) + LDS_SEM_OFFSET(numWG));
    semaphores[get_local_id(0) / WG / SBMUL(numWG)] = 0;
  }
}

#endif


#define INCLUDE_FILE "shufl.cl"
#include "expand.cl"

#if FFT_FP64

// DD_TRIG=1 (FP64-only FFTs): tabMul multiplies by the exact twiddle hi + lo, with lo, the rounding error of the table value hi, read from
// a second table at 5 * WG * RADIX (see genSmallTrigLoFP64).  The lo products are folded into cmul's FMAs: 4 more FMAs per twiddle.
// This removes the twiddles' representation error from the tabMul steps, for more bits per word where FP64 ALU is not the bottleneck.
#if !defined(DD_TRIG)
#define DD_TRIG 0
#endif
#define DD_TABMUL (DD_TRIG && FFT_TYPE == FFT64 && !(WG == 32 && RADIX == 8))

T2 cmulDD(T2 a, T2 b, T2 lo) { return cfma(a, b, cmul(a, lo)); }
T2 cmulFancyDD(T2 a, T2 b, T2 lo) { return cfma(a, b, cfma(a, lo, a)); }

void OVERLOAD chainMul4(T2 *u, T2 w) {
  u[1] = cmul(u[1], w);

  T2 base = csqTrig(w);
  u[2] = cmul(u[2], base);

  base = ccubeTrig(base, w);
  u[3] = cmul(u[3], base);
}

#if 1
// This version of chainMul8 tries to minimize roundoff error even if more F64 ops are used.
// Trial and error looking at Z values on a WIDTH=512 FFT was used to determine when to switch from fancy to non-fancy powers of w.
void OVERLOAD chainMul8(T2 *u, T2 w) {
  u[1] = cmulFancy(u[1], w);

  T2 w2 = csqTrigFancy(w);
  u[2] = cmulFancy(u[2], w2);

  T2 w3;
  // Rocm optimizer behaves weirdly yet again. Using mul2 instead of 2.0* makes double-wide single-kernel tailSquare slower.
  // Yes, mul2 saves an FP64 op, but the compiler no longer saves the computed powers of w from the first fft_HEIGHT call
  // for use in the second fft_HEIGHT call for a large net increase in FP64 ops.
  if (DOING_WIDTH || VARIANT != 0) {
    w3 = ccubeTrigFancy(w2, w);
  } else {
    double a = 2*w2.y;
    w3 = U2(fma(a, -w.y, w.x), fma(a, w.x, a - w.y));
  }
  u[3] = cmulFancy(u[3], w3);

  w3.x += 1;
  T2 base = cmulFancy(w3, w);
  for (int i = 4; i < 8; ++i) {
    u[i] = cmul(u[i], base);
    base = cmulFancy(base, w);
  }
}

#else
// This version of chainMul8 minimizes F64 ops even if that increases roundoff error.
// This version is faster on a Radeon 7 with worse roundoff.  However, FFT_width is even faster with better roundoff.
// This version is the same speed on a TitanV probably due to its great F64 throughput.
// This version is slower on R7Pro due to a rocm optimizer issue in double-wide single-kernel tailSquare using BCAST.  I could not find a work-around.
// Other GPUs???  This version might be useful.  If we decide to make this available, it will need a new width and height fft spec number.
// Consequently, an increase in the BPW table and increase work for -ztune and -tune.
void OVERLOAD chainMul8(T2 *u, T2 w) {
  u[1] = cmulFancy(u[1], w);

  T2 w2 = csqTrigFancy(w);
  u[2] = cmulFancy(u[2], w2);

  T2 w3 = ccubeTrigDefancy(w2, w);
  u[3] = cmul(u[3], w3);

  T2 w4 = csqTrigDefancy(w2);
  u[4] = cmul(u[4], w4);

  T2 w6 = csqTrig(w3);
  T2 w5, w7; cmul_a_by_fancyb_and_conjfancyb(&w7, &w5, w6, w);
  u[5] = cmul(u[5], w5);
  u[6] = cmul(u[6], w6);
  u[7] = cmul(u[7], w7);
}
#endif

void OVERLOAD chainMul(T2 *u, T2 w) {
  if (HOIST == 2) { OPAQUE_F64(w.x); OPAQUE_F64(w.y); }   // Power chain not computed before the butterflies preceding this call (see HOIST_W/H)
  // Do a length 4 chain mul, w must not be in Fancy format
  if (RADIX == 4) chainMul4(u, w);
  // Do a length 8 chain mul, w must be in Fancy format
  if (RADIX == 8) chainMul8(u, w);
}


#if AMDGPU && VARIANT == 0

int bcast4(int x)  { return __builtin_amdgcn_mov_dpp(x, 0, 0xf, 0xf, false); }
int bcast8(int x)  { return __builtin_amdgcn_ds_swizzle(x, 0x0018); }
int bcast16(int x) { return __builtin_amdgcn_ds_swizzle(x, 0x0010); }
int bcast64(int x) { return __builtin_amdgcn_readfirstlane(x); }

int bcastAux(int x, u32 span) {
  return span == 4 ? bcast4(x) : span == 8 ? bcast8(x) : span == 16 ? bcast16(x) : span == 64 ? bcast64(x) : x;
}

T2 bcast(T2 src, u32 span) {
  int4 s = as_int4(src);
  for (int i = 0; i < 4; ++i) { s[i] = bcastAux(s[i], span); }
  return as_double2(s);
}

// OpenCL has no way to access nVidia's __shfl_sync (a CUDA C++ builtin).  Inline PTX assembly for shfl.sync.idx.b32 is needed.
// base.cl only lets FFT_VARIANT_W/H= 0 reach here once HAS_PTX>=300 (shfl needs sm_30), so no capability check is needed here.

#elif NVIDIAGPU && VARIANT == 0

// CUDA warps are 32 lanes, so shfl.sync.idx (__shfl_sync) directly covers spans 4/8/16/32 -- the same
// per-segment broadcast as AMD's mov_dpp/ds_swizzle -- but there is no single-instruction equivalent of
// AMD's 64-wide readfirstlane (a CUDA warp cannot broadcast past its own 32 lanes).  Only reachable for
// WG > 32; not needed for the WIDTH/SMALL_HEIGHT=512, NW/NH=8 (WG=64, spans 1 and 8 only) config this
// was tested with -- trap loudly instead of silently returning the wrong (unbroadcast) value.
int bcast64(int x) { __asm("trap;" : : ); return x; }

int bcastAux(int x, u32 span) {
  int result;
  if (span == 4)       __asm("shfl.sync.idx.b32 %0, %1, 0, 0x1c1f, 0xffffffff;" : "=r"(result) : "r"(x));  // __shfl_sync(0xffffffffu, x, 0, 4)
  else if (span == 8)  __asm("shfl.sync.idx.b32 %0, %1, 0, 0x181f, 0xffffffff;" : "=r"(result) : "r"(x));  // __shfl_sync(0xffffffffu, x, 0, 8)
  else if (span == 16) __asm("shfl.sync.idx.b32 %0, %1, 0, 0x101f, 0xffffffff;" : "=r"(result) : "r"(x));  // __shfl_sync(0xffffffffu, x, 0, 16)
  else if (span == 32) __asm("shfl.sync.idx.b32 %0, %1, 0, 0x001f, 0xffffffff;" : "=r"(result) : "r"(x));  // __shfl_sync(0xffffffffu, x, 0, 32)
  else result = x;
  return result;
}

T2 bcast(T2 src, u32 span) {
  int4 src_as_int4 = as_int4(src);
  int* s = (int*)&src_as_int4;   // Unlike OpenCL's int4, CUDA's native int4 struct has no operator[]; index through a plain int* instead
  for (int i = 0; i < 4; ++i) { s[i] = bcastAux(s[i], span); }
  return as_double2(src_as_int4);
}

#else

// Variants 1 and 2 never broadcast: fft_common selects chainMul(u, w = bcast(w, s)) with a runtime
// `if (VARIANT == 0)`, so the call has to compile even though it is dead.  Return the input unchanged.
T2 bcast(T2 src, u32 span) { return src; }

#endif

void OVERLOAD fft_RADIX(T2 *u) {
#if RADIX == 4
  fft4(u);
#elif RADIX == 5
  fft5(u);
#elif RADIX == 8
  fft8(u);
#else
#error RADIX
#endif
}

// For FUSE_WEIGHT_BUTTERFLY.  fft_RADIX, but for the very first radix transform of a WIDTH-transform invocation whose caller (carryFused) has
// already performed that transform's first butterfly's adds/subs, fusing a forward weight multiply via FMA (see carryfused.cl).
void OVERLOAD fft_RADIX_skip1(T2 *u) {
#if RADIX == 4
  fft4_skip1(u);
#elif RADIX == 8
  fft8_skip1(u);
#else
#error FUSE_WEIGHT_BUTTERFLY not implemented for this RADIX
#endif
}

void OVERLOAD tabMul(Trig trig, T2 *u, u32 f, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
#if 0
  u32 p = me / f * f;
#else
  u32 p = me & ~(f - 1);
#endif

// Compute trigs from scratch every time.  This can't possibly be a good idea on any GPUs.
#if 0
  T2 w = slowTrig_N(ND / RADIX / WG * p, ND / RADIX);
  T2 base = w;
  for (int i = 1; i < RADIX; ++i) {
    u[i] = cmul(u[i], w);
    w = cmul(w, base);
  }
  return;
#endif

// This code uses chained complex multiplies which could be faster on GPUs with great DP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Apparently, chained Fancy muls at these short n=4 and n=8 lengths are very accurate.

  if (TABMUL_CHAIN) {
    T2 w = TFLOAD(&trig[p]);
    chainMul(u, w);
    return;
  }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.
// Radeon VII loves this case, it is faster than the chainmul case.  nVidia Titan V hates this case.

  if (!TABMUL_CHAIN && DD_TABMUL) {
    Trig lo = trig + 5 * WG * RADIX;
    T2 w = TFLOAD(&trig[p]);

    if (RADIX >= 8) {
      u[1] = cmulFancyDD(u[1], w, TFLOAD(&lo[p]));
    } else {
      u[1] = cmulDD(u[1], w, TFLOAD(&lo[p]));
    }

    for (u32 i = 2; i < RADIX; ++i) {
      u[i] = cmulDD(u[i], TFLOAD(&trig[(i-1)*WG + p]), TFLOAD(&lo[(i-1)*WG + p]));
    }
    return;
  }

  if (!TABMUL_CHAIN) {
    T2 w = TFLOAD(&trig[p]);

    if (RADIX >= 8) {
      u[1] = cmulFancy(u[1], w);
    } else {
      u[1] = cmul(u[1], w);
    }

    for (u32 i = 2; i < RADIX; ++i) {
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*WG + p]));
    }
    return;
  }
}

// Tabmul after doing a radix 16 step when RADIX=8.  See the SIZE=2048 code for example memory and trig layout.
// At present, only the SIZE=2048 uses this routine.  Should we make more use of radix 16 steps, this routine will need to be generalized.
// Twiddles for the middle radix-16 step of SIZE=2K, RADIX=8 (performed as 8 * 16 * 16, see fft_common).  Lane me = h * WG/2 + 8q + k
// holds radix-16 output 2i+h of column q in u[i], which gets multiplied by w256^(q*(2i+h)).  Lanes with h=0 skip the mul by w^0.
// The 15 lines of 16 trig values (line j-1 holds w256^(q*j)) are stored after the standard 7 lines of WG trig values.
void OVERLOAD tabMul16(Trig trig, T2 *u, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
  trig += 7 * WG;
  u32 q = (me % (WG / 2)) / 8;      // The lower half of WG did the low half of a radix-16, the upper half of WG did the upper half.  Groups of 8 threads use the same trig value.
  u32 h = me / (WG / 2);            // h will range from 0 to 1 (is this thread low half or high half)
  for (u32 i = 0; i < 8; ++i) {
    if (i == 0 && h == 0) continue;
    u[i] = cmul(u[i], TFLOAD(&trig[(2 * i + h - 1) * 16 + q]));
  }
}

// Tabmul after doing an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4a(Trig trig, T2 *u, u32 f, u32 me) {

  if (f == 1) {                      // fft8_4 is performed first
    u32 p = me;

// This code uses chained complex multiplies which could be faster on GPUs with great DP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Perform two length=4 chain muls.

    if (TABMUL_CHAIN) {
      T2 w  = TFLOAD(&trig[p]);
      T2 w2 = TFLOAD(&trig[WG + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      T2 base  = csqTrig(w);
      T2 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.
// Radeon VII loves this case, it is faster than the chainmul case.  nVidia Titan V hates this case.

    if (!TABMUL_CHAIN) {
      for (u32 i = 2; i < RADIX; ++i) {
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG + p]));
      }
    }
  }

  else {                      // fft8_4 is performed after an initial fft8

// This code uses chained complex multiplies which could be faster on GPUs with great DP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Perform two length=4 chain muls.

    u32 p = me / 8;                 // Generate index into condensed trig table that does not have duplicated trig values
    trig += 7 * WG;                 // Skip over the trig values used in the first tabmul
    if (TABMUL_CHAIN) {
      T2 w  = TFLOAD(&trig[p]);
      T2 w2 = TFLOAD(&trig[WG/8 + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      T2 base  = csqTrig(w);
      T2 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.
// Radeon VII loves this case, it is faster than the chainmul case.  nVidia Titan V hates this case.

    if (!TABMUL_CHAIN) {
      for (u32 i = 2; i < RADIX; ++i) {
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG/8 + p]));
      }
    }
  }
}

// Later tabmuls after starting with an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4b(Trig trig, T2 *u, u32 f, u32 me) {

// This code uses chained complex multiplies which could be faster on GPUs with great DP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Apparently, chained Fancy muls at n=8 lengths are very accurate.

  if (TABMUL_CHAIN) {
    u32 p = me & ~(f - 1);
    T2 w = TFLOAD(&trig[p]);

//    u[1] = cmulFancy(u[1], w);                                // GW: - this should use Fancy, but tabmul8_4a does not and it could for half of the data
//    T2 w2 = csqTrigFancy(w);
//    u[2] = cmulFancy(u[2], w2);
//    T2 w3 = ccubeTrigFancy(w2, w);
//    u[3] = cmulFancy(u[3], w3);
//    w3.x += 1;
//    T2 base = cmulFancy(w3, w);
//    for (int i = 4; i < 8; ++i) {
//      u[i] = cmul(u[i], base);
//      base = cmulFancy(base, w);
//    }

    u[1] = cmul(u[1], w);                               // GW: - this should use Fancy, but tabmul8_4a does not and it could for half of the data
    T2 w2 = csqTrig(w);
    u[2] = cmul(u[2], w2);
    T2 w3 = ccubeTrig(w2, w);
    u[3] = cmul(u[3], w3);
    T2 base = cmul(w3, w);
    for (int i = 4; i < 8; ++i) {
      u[i] = cmul(u[i], base);
      base = cmul(base, w);
    }
  }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.
// Radeon VII loves this case, it is faster than the chainmul case.  nVidia Titan V hates this case.

  if (!TABMUL_CHAIN) {
    u32 p = (me/4) & ~(f/4 - 1);     // Generate index into condensed trig table that does not have duplicated trig values
    trig += 6 * WG;                  // Skip over the trig values used in tabmul8_4a

//GW:  Can any of these be Fancy? Yes, u[1] and u[2]
    for (u32 i = 1; i < RADIX; ++i) {
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*(WG/4) + p]));
    }
  }
}

//************************************************************************************
// New fft WIDTH and HEIGHT macros to support radix-4 FFTs with more FMA instructions
//************************************************************************************

// Copy of macro from fft4 and fft8 with FMAs added
#define X2_via_FMA(a, c, b) { T2 t = a; a = fma(c, b, t); b = fma(-c, b, t); }

// Preload trig values for the first partial tabMul.  We load the sine/cosine values early so that F64 ops can hide the read latency.
void preload_tabMul4_trig(Trig trig, T *preloads, u32 f, u32 numWG, u32 me) {
  TrigSingle trig1 = (TrigSingle) trig;

  // Read 3 lines of sine/cosine values for the first fft4.  Read two of the lines as a pair as AMD likes T2 global memory reads
  Trig trig2 = (Trig) trig1;
  T2 sine_over_cosines = TFLOAD(&trig2[me]);
  preloads[0] = sine_over_cosines.x;
  preloads[1] = sine_over_cosines.y;
  // Read 3rd line
  preloads[2] = TFLOAD(&trig1[2*WG + me]);

  // BCAST_SLOT: load the values broadcast for the f > 1 tabMuls now; partial_tabMul4 writes them to the slot before the first shufl
  if (LDS_BCAST_BYTES) {
    preloads[4] = TFLOAD(&trig1[3*WG + me]);
    if (HOIST < 3) preloads[5] = TFLOAD(&trig1[4*WG + 4*WG + me]);
  }
}

// Do a partial tabMul.  Save the mul-by-cosine for later FMA instructions.
void partial_tabMul4(local T2 *lds, Trig trig, T *preloads, T2 *u, u32 f, u32 numWG, u32 me) {
  local T *lds1 = (local T *) lds;
  TrigSingle trig1 = (TrigSingle) trig;
  trig1 += 4*WG;                // Skip past sine_over_cosine values

  // Use LDS memory to distribute preloaded trig values.  With BCAST_SLOT they are written once, at f == 1, to a slot the shufls
  // do not touch; the shufl that follows orders the writes before the f > 1 reads, so no barriers are needed for them.
  if (LDS_BCAST_BYTES) lds1 = (local T *) ((local char *) lds + LDS_BCAST_OFFSET(numWG));
  if (LDS_BCAST_BYTES ? f == 1 : f > 1) {
    if (!LDS_BCAST_BYTES) bar(WG);
    lds1[me] = preloads[4];     // Preloaded sine/cosine values
    // Cosine j is stored at WG + (j ^ ((j / (WG/4)) & 3)).  Without the XOR, the f == 4 reads below hit 4 addresses WG/4 apart
    // (the same LDS bank) in every group of 16 lanes, a 4-way bank conflict.
    if (HOIST < 3) lds1[WG + (me ^ ((me / (WG/4)) & 3))] = preloads[5];  // Preloaded cosine values
  }

  // Apply sine/cosines
  if (!LDS_BCAST_BYTES || f == 1) bar(WG);
  for (u32 i = 1; i < 4; ++i) {
    T sine_over_cosine;
    if (f == 1) sine_over_cosine = preloads[i-1];
    else sine_over_cosine = lds1[i*(WG/4) + (me/f)*(f/4)];
    u[i] = partial_cmul(u[i], sine_over_cosine);
  }

  // Preload cosines for finishing first tabMul (done after using up preloaded sine/cosine values).  Hopefully, shufl will hide the latency.
  if (HOIST >= 2) OPAQUE(me);       // The next stage's preloads are not issued before this point (see HOIST_W/H)
  if (HOIST == 3) {
    // The cosines are loaded after the shufl, in finish_tabMul4_fft4
  }
  else if (f == 1) {
    // Read pairs of lines to make AMD happy with T2 global memory loads
    for (u32 i = 0; i < 4; i += 2) {
      Trig trig2 = (Trig) (trig1 + i*WG);
      T2 cosines = TFLOAD(&trig2[me]);
      preloads[i] = cosines.x;
      preloads[i+1] = cosines.y;
    }
  }
  else {
    // Load cosine1, cosine2, cosine3/cosine1.  Cosine k's index is cb + k * (WG/16), a constant apart, so the reads can be paired.
    u32 cb = WG + ((me/f) & 3) * WG/4 + (((me/(4*f)) * (f/4)) ^ ((me/f) & 3));
    if (f < WG/4) preloads[0] = lds1[cb];
    preloads[2] = lds1[cb + 2 * (WG/16)];
    preloads[3] = lds1[cb + 3 * (WG/16)];
    preloads[1] = lds1[cb + 1 * (WG/16)];
  }
}

// Finish off a partial tabMul while doing next fft4 making more use of FMA.
void finish_tabMul4_fft4(Trig trig, T *preloads, T2 *u, u32 f, u32 numWG, u32 me, u32 save_one_more_mul) {
  TrigSingle trig1 = (TrigSingle) trig;

  // HOIST == 3: load the cosines here, after the shufl, rather than keeping them live across it.  For f > 1 these are the values
  // partial_tabMul4 would have read from LDS: cosine j is trig1[8*WG + j].
  if (HOIST == 3) {
    if (f == 1) {
      for (u32 i = 0; i < 4; i += 2) {
        Trig trig2 = (Trig) (trig1 + 4*WG + i*WG);
        T2 cosines = TFLOAD(&trig2[me]);
        preloads[i] = cosines.x;
        preloads[i+1] = cosines.y;
      }
    } else {
      for (u32 k = 0; k < 4; ++k) {
        if (k == 0 && f >= WG/4) continue;
        preloads[k] = TFLOAD(&trig1[8*WG + ((me/f) & 3) * (WG/4) + ((k * WG + me) / (4*f)) * (f/4)]);
      }
    }
  }

  //
  // Mimic a traditional fft4 but use FMA instructions to apply the cosine multiplies.
  //

  // Apply cosine0 to u[0]
  if (f < WG/4) u[0] = u[0] * preloads[0];

  // Apply cosine2, cosine3/cosine1 to u[2] and u[3] using FMA
  X2_via_FMA(u[0], preloads[2], u[2]);
  X2_via_FMA(u[1], preloads[3], u[3]);  u[3] = mul_t4(u[3]);

  // Preload one line of sine/cosines and one line of cosines for later tabMuls.  We'll later broadcast these values as needed using LDS.
  if (HOIST >= 2) OPAQUE(me);       // The next stage's preloads are not issued before this point (see HOIST_W/H)
  if (f == 1 && !LDS_BCAST_BYTES) {
    preloads[4] = TFLOAD(&trig1[3*WG + me]);             // Sine/cosines for later tabMuls
    if (HOIST < 3) preloads[5] = TFLOAD(&trig1[4*WG + 4*WG + me]);      // Cosines for later tabMuls
  }

  // Do the last level of fft4 applying cosine1
  X2_via_FMA(u[0], preloads[1], u[1]);
  X2_via_FMA(u[2], preloads[1], u[3]);

  // revbin [0, 2, 1, 3] undo
  SWAP(u[1], u[2]);
}

//************************************************************************************
// New fft WIDTH and HEIGHT macros to support radix-8 FFTs with more FMA instructions
//************************************************************************************

// Preload trig values for the first partial tabMul.  We load the sine/cosine values early so that F64 ops can hide the read latency.
void preload_tabMul8_trig(Trig trig, T *preloads, u32 f, u32 numWG, u32 me) {
  TrigSingle trig1 = (TrigSingle) trig;

  // Read 7 lines of sine/cosine values for the first fft8.  Read six of the lines as pairs as AMD likes T2 global memory reads
  for (u32 i = 1; i < 7; i += 2) {
    Trig trig2 = (Trig) (trig1 + (i-1)*WG);
    T2 sine_over_cosines = TFLOAD(&trig2[me]);
    preloads[i-1] = sine_over_cosines.x;
    preloads[i] = sine_over_cosines.y;
  }
  // Read 7th line
  preloads[6] = TFLOAD(&trig1[6*WG + me]);

  // BCAST_SLOT: load the values broadcast for the f > 1 tabMuls now; partial_tabMul8 writes them to the slot before the first shufl
  if (LDS_BCAST_BYTES) {
    preloads[8] = TFLOAD(&trig1[7*WG + me]);
    if (HOIST < 3) preloads[9] = TFLOAD(&trig1[8*WG + 8*WG + me]);
  }
}

// Do a partial tabMul.  Save the mul-by-cosine for later FMA instructions.
void partial_tabMul8(local T2 *lds, Trig trig, T *preloads, T2 *u, u32 f, u32 numWG, u32 me) {
  local T *lds1 = (local T *) lds;
  TrigSingle trig1 = (TrigSingle) trig;
  trig1 += 8*WG;                // Skip past sine_over_cosine values

  // Use LDS memory to distribute preloaded trig values.  With BCAST_SLOT they are written once, at f == 1, to a slot the shufls
  // do not touch; the shufl that follows orders the writes before the f > 1 reads, so no barriers are needed for them.
  if (LDS_BCAST_BYTES) lds1 = (local T *) ((local char *) lds + LDS_BCAST_OFFSET(numWG));
  if (LDS_BCAST_BYTES ? f == 1 : f > 1) {
    if (!LDS_BCAST_BYTES) bar(WG);
    lds1[me] = preloads[8];     // Preloaded sine/cosine values
    if (HOIST < 3) lds1[WG+me] = preloads[9];  // Preloaded cosine values
  }

  // Apply sine/cosines
  if (!LDS_BCAST_BYTES || f == 1) bar(WG);
  for (u32 i = 1; i < 8; ++i) {
    T sine_over_cosine;
    if (f == 1) sine_over_cosine = preloads[i-1];
    else sine_over_cosine = lds1[i*(WG/8) + (me/f)*(f/8)];
    u[i] = partial_cmul(u[i], sine_over_cosine);
  }

  // Preload cosines for finishing first tabMul (done after using up preloaded sine/cosine values).  Hopefully, shufl will hide the latency.
  if (HOIST >= 2) OPAQUE(me);       // The next stage's preloads are not issued before this point (see HOIST_W/H)
  if (HOIST == 3) {
    // The cosines are loaded after the shufl, in finish_tabMul8_fft8
  }
  else if (f == 1) {
    // Read pairs of lines to make AMD happy with T2 global memory loads
    for (u32 i = 0; i < 8; i += 2) {
      Trig trig2 = (Trig) (trig1 + i*WG);
      T2 cosines = TFLOAD(&trig2[me]);
      preloads[i] = cosines.x;
      preloads[i+1] = cosines.y;
    }
  }
  else if (f == WG/4) {
    // SIZE=2K's last step (see finish_tabMul8_fft8_4).  Cosine k is in line (pre-shufl u index) ((k * WG + me) / f) & 7 and column
    // (k / 2) * (WG/32): the odd k are 4 lines after the even k's.  (When WG is a multiple of 8*f, as below, the line is (me/f) & 7 for every k.)
    // Cosines 0 and 1 are 1.
    u32 line = (me/f) & 7;
    u32 lineOdd = line + 4;
    preloads[4] = lds1[WG + line    * WG/8 + 2 * (WG/32)];
    preloads[5] = lds1[WG + lineOdd * WG/8 + 2 * (WG/32)];
    preloads[6] = lds1[WG + line    * WG/8 + 3 * (WG/32)];
    preloads[7] = lds1[WG + lineOdd * WG/8 + 3 * (WG/32)];
    preloads[2] = lds1[WG + line    * WG/8 + 1 * (WG/32)];
    preloads[3] = lds1[WG + lineOdd * WG/8 + 1 * (WG/32)];
  }
  else {
    // Load cosine4, cosine5/cosine1, cosine6/cosine2, cosine7/cosine3, cosine2, cosine3/cosine1, cosine1
    // Load them in the order they will be used, though it probably won't matter.
    if (f < WG/8) preloads[0] = lds1[WG + ((me/f) & 7) * WG/8 + (0 * WG + me)/(8*f) * f/8];
    preloads[1] = lds1[WG + ((me/f) & 7) * WG/8 + (1 * WG + me)/(8*f) * f/8];
    preloads[4] = lds1[WG + ((me/f) & 7) * WG/8 + (4 * WG + me)/(8*f) * f/8];
    preloads[5] = lds1[WG + ((me/f) & 7) * WG/8 + (5 * WG + me)/(8*f) * f/8];
    preloads[6] = lds1[WG + ((me/f) & 7) * WG/8 + (6 * WG + me)/(8*f) * f/8];
    preloads[7] = lds1[WG + ((me/f) & 7) * WG/8 + (7 * WG + me)/(8*f) * f/8];
    preloads[2] = lds1[WG + ((me/f) & 7) * WG/8 + (2 * WG + me)/(8*f) * f/8];
    preloads[3] = lds1[WG + ((me/f) & 7) * WG/8 + (3 * WG + me)/(8*f) * f/8];
  }
}

// Finish off a partial tabMul while doing next fft8 making more use of FMA.
void finish_tabMul8_fft8(Trig trig, T *preloads, T2 *u, u32 f, u32 numWG, u32 me, u32 save_one_more_mul) {
  TrigSingle trig1 = (TrigSingle) trig;

  // HOIST == 3: load the cosines here, after the shufl, rather than keeping them live across it.  For f > 1 these are the values
  // partial_tabMul8 would have read from LDS: cosine j is trig1[16*WG + j].
  if (HOIST == 3) {
    if (f == 1) {
      for (u32 i = 0; i < 8; i += 2) {
        Trig trig2 = (Trig) (trig1 + 8*WG + i*WG);
        T2 cosines = TFLOAD(&trig2[me]);
        preloads[i] = cosines.x;
        preloads[i+1] = cosines.y;
      }
    } else {
      for (u32 k = 0; k < 8; ++k) {
        if (k == 0 && f >= WG/8) continue;
        preloads[k] = TFLOAD(&trig1[16*WG + ((me/f) & 7) * (WG/8) + ((k * WG + me) / (8*f)) * (f/8)]);
      }
    }
  }

  //
  // Mimic a traditional fft8 but use FMA instructions to apply the cosine multiplies.
  //

  // Apply cosine0 to u[0]
  if (f < WG/8) u[0] = u[0] * preloads[0];

  if (save_one_more_mul) {   // This should always be the best option.  ROCm optimizer is doing something weird in fft_WIDTH case.

    // Apply cosine4, cosine5/cosine1, cosine6/cosine2, cosine7/cosine3 to u[4] through u[7] using FMA
    X2_via_FMA(u[0], preloads[4], u[4]);
    X2_via_FMA(u[1], preloads[5], u[5]);  u[5] = mul_t8_delayed(u[5]);
    X2_via_FMA(u[2], preloads[6], u[6]);  u[6] = mul_t4(u[6]);
    X2_via_FMA(u[3], preloads[7], u[7]);  u[7] = mul_3t8_delayed(u[7]);

    // Preload one line of sine/cosines and one line of cosines for second tabMul.  We'll later broadcast these values as needed using LDS.
    if (HOIST >= 2) OPAQUE(me);       // The next stage's preloads are not issued before this point (see HOIST_W/H)
    if (f == 1 && !LDS_BCAST_BYTES) {
      preloads[8] = TFLOAD(&trig1[7*WG + me]);             // Sine/cosines for second tabMul
      if (HOIST < 3) preloads[9] = TFLOAD(&trig1[8*WG + 8*WG + me]);      // Cosines for second tabMul
    }

    // Do the fft4Core and fft4CoreSpecial applying cosine2, cosine3/cosine1
    X2_via_FMA(u[0], preloads[2], u[2]);
    X2_via_FMA(u[4], preloads[2], u[6]);
    X2_via_FMA(u[1], preloads[3], u[3]);  u[3] = mul_t4(u[3]);
    X2_via_FMA(u[5], preloads[3], u[7]);  u[7] = mul_t4(u[7]);

    // Do last level of fft8 applying cosine1
//TODO: Save this MUL by SQRT(1/2) by pre-computing cosine1*SQRTHALF
    T cosine1_SQRT1_2 = preloads[1] * M_SQRT1_2;
    X2_via_FMA(u[0], preloads[1], u[1]);
    X2_via_FMA(u[2], preloads[1], u[3]);
    X2_via_FMA(u[4], cosine1_SQRT1_2, u[5]);
    X2_via_FMA(u[6], cosine1_SQRT1_2, u[7]);

  } else {

    // Apply cosine to u[1]
    u[1] = u[1] * preloads[1];

    // Apply cosine4, cosine5, cosine6/cosine2, cosine7/cosine3 to u[4] through u[7] using FMA
    X2_via_FMA(u[0], preloads[4], u[4]);
    X2_via_FMA(u[1], preloads[5], u[5]);  u[5] = mul_t8_delayed(u[5]);
    X2_via_FMA(u[2], preloads[6], u[6]);  u[6] = mul_t4(u[6]);
    X2_via_FMA(u[3], preloads[7], u[7]);  u[7] = mul_3t8_delayed(u[7]);

    // Preload one line of sine/cosines and one line of cosines for second tabMul.  We'll later broadcast these values as needed using LDS.
    if (HOIST >= 2) OPAQUE(me);       // The next stage's preloads are not issued before this point (see HOIST_W/H)
    if (f == 1 && !LDS_BCAST_BYTES) {
      preloads[8] = TFLOAD(&trig1[7*WG + me]);             // Sine/cosines for second tabMul
      if (HOIST < 3) preloads[9] = TFLOAD(&trig1[8*WG + 8*WG + me]);      // Cosines for second tabMul
    }

    // Do the fft4Core and fft4CoreSpecial applying cosine2, cosine3
    X2_via_FMA(u[0], preloads[2], u[2]);
    X2_via_FMA(u[4], preloads[2], u[6]);
    X2_via_FMA(u[1], preloads[3], u[3]);  u[3] = mul_t4(u[3]);
    X2_via_FMA(u[5], preloads[3], u[7]);  u[7] = mul_t4(u[7]);

    // Do last level of fft8
    X2(u[0], u[1]);
    X2(u[2], u[3]);
    X2ad(u[4], u[5], M_SQRT1_2);
    X2ad(u[6], u[7], M_SQRT1_2);
  }

  // revbin [0, 4, 2, 6, 1, 5, 3, 7] undo
  SWAP(u[1], u[4]);
  SWAP(u[3], u[6]);
}


// Finish off a partial tabMul while doing two fft4s (u[0,2,4,6] and u[1,3,5,7], as fft8_4 does) making use of FMA.  Used for SIZE=2K's last step,
// where f == WG / 4.  There each thread's cosine k (post-shufl order) is in table column (k / 2) * (WG/32), and the odd k are in the line 4 after
// the even k's (see partial_tabMul8).  So cosine0 = cosine1 = 1, and the table holds raw cosines in columns 1 and 2 * (WG/32) and cosine6/cosine2
// (even k) or cosine7/cosine3 (odd k) in column 3 * (WG/32).  Like the second half of an fft8 in finish_tabMul8_fft8, every cosine
// folds into an FMA: the fft4 of u[1,3,5,7] uses cosine5, cosine7/cosine3 and cosine3 the way the fft4 of u[0,2,4,6] uses cosine4, cosine6/cosine2
// and cosine2.
void finish_tabMul8_fft8_4(Trig trig, T *preloads, T2 *u, u32 f, u32 numWG, u32 me) {
  assert(f == WG / 4);
  TrigSingle trig1 = (TrigSingle) trig;

  // HOIST == 3: load the cosines here, after the shufl (see finish_tabMul8_fft8)
  if (HOIST == 3) {
    for (u32 k = 2; k < 8; ++k) {
      preloads[k] = TFLOAD(&trig1[16*WG + (((k * WG + me) / f) & 7) * (WG/8) + ((k * WG + me) / (8*f)) * (f/8)]);
    }
  }

  X2_via_FMA(u[0], preloads[4], u[4]);
  X2_via_FMA(u[1], preloads[5], u[5]);
  X2_via_FMA(u[2], preloads[6], u[6]);  u[6] = mul_t4(u[6]);
  X2_via_FMA(u[3], preloads[7], u[7]);  u[7] = mul_t4(u[7]);

  X2_via_FMA(u[0], preloads[2], u[2]);
  X2_via_FMA(u[4], preloads[2], u[6]);
  X2_via_FMA(u[1], preloads[3], u[3]);
  X2_via_FMA(u[5], preloads[3], u[7]);

  // revbin [0, 2, 1, 3] undo in each fft4
  SWAP(u[2], u[4]);
  SWAP(u[3], u[5]);
}

void OVERLOAD fft_common(local T2 *lds, T2 *u, Trig trig, T2 w, u32 numWG, u32 lowMe, int callnum) {

  // This line mimics shufl -- partition lds for variant 2
  local T2* partitioned_lds = LDSptr(lds, numWG);

// Variant 0 uses broadcast instructions.  Only available on AMD and NVIDIA GPUs.

#if VARIANT == 0

#if WG * RADIX > 1024
#error VARIANT == 0 only supported for FFT size <= 1024
#elif NVIDIAGPU && WG * RADIX == 1024 && RADIX == 4
#error VARIANT == 0 not supported for radix-4, FFT size 1024 on nVidia GPUs
#elif !AMDGPU && !NVIDIAGPU
#error VARIANT == 0 only supported by AMD or NVIDIA GPUs
#endif

// There is a slight difference between fft_WIDTH and fft_HEIGHT.  Tail square computes the trig values
// to be broadcast, while fft_WIDTH does not.  Compute the trig values now for fft_WIDTH,
#if DOING_WIDTH
#if RADIX == 8
  w = fancyTrig_N(ND / (WG * RADIX) * lowMe);
#else
  w = slowTrig_N(ND / (WG * RADIX) * lowMe, ND / RADIX);
#endif
#endif

#endif

// Variant 2 uses more FMA instructions than the original FFT code.
// The tabMul after fft8 only does a partial complex multiply, saving a mul-by-cosine for the next fft8 using FMA instructions.
// To maximize FMA opportunities we precompute trig values as cosine and sine/cosine rather than cosine and sine.
// The downside is sine/cosine cannot be computed with chained multiplies.

// Variant 2 code for SIZE=256, RADIX=4
#if WG == 64 && RADIX == 4 && VARIANT == 2

  T preloads[6];              // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*4 + 2*WG*4;      // Skip past old FFT_width trig values.  Also skip past !save_one_more_mul trig values.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This stage's LDS addresses and preloads are not computed before this point (see HOIST_W/H)
  preload_tabMul4_trig(trig, preloads, 1, numWG, me);

  // Do first fft4, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft4_skip1(u); else fft4(u);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 1, numWG, me);
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the first tabMul and perform second fft4.  Do second partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 1, numWG, me, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 4, numWG, me);
  shufl(lds, u, 4, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the second tabMul and perform third fft4.  Do third partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 4, numWG, me, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 16, numWG, me);
  shufl(lds, u, 16, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish third tabMul and perform final fft4.
  finish_tabMul4_fft4(trig, preloads, u, 16, numWG, me, 1);

// Variant 2 code for SIZE=512, RADIX=8
#elif WG == 64 && RADIX == 8 && VARIANT == 2

  T preloads[10];                       // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*8 + SAVE_ONE_MUL*2*WG*8;   // Skip past old FFT_width trig values.  Also skip past !save_one_more_mul trig values.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This stage's LDS addresses and preloads are not computed before this point (see HOIST_W/H)
  preload_tabMul8_trig(trig, preloads, 1, numWG, me);

  // Do first fft8, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  partial_tabMul8(partitioned_lds, trig, preloads, u, 1, numWG, me);
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the first tabMul and perform second fft8.  Do second partial tabMul and shufl.
  finish_tabMul8_fft8(trig, preloads, u, 1, numWG, me, SAVE_ONE_MUL);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig, preloads, u, 8, numWG, me);
  shufl(lds, u, 8, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish second tabMul and perform final fft8.
  finish_tabMul8_fft8(trig, preloads, u, 8, numWG, me, SAVE_ONE_MUL);  // We'd rather set save_one_more_mul to 1

// Variant 2 code for SIZE=1024, RADIX=4
#elif WG == 256 && RADIX == 4 && VARIANT == 2

  T preloads[6];              // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*4 + 2*WG*4;      // Skip past old FFT_width trig values.  Also skip past !save_one_more_mul trig values.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This stage's LDS addresses and preloads are not computed before this point (see HOIST_W/H)
  preload_tabMul4_trig(trig, preloads, 1, numWG, me);

  // Do first fft4, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft4_skip1(u); else fft4(u);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 1, numWG, me);
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the first tabMul and perform second fft4.  Do second partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 1, numWG, me, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 4, numWG, me);
  shufl(lds, u, 4, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the second tabMul and perform third fft4.  Do third partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 4, numWG, me, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 16, numWG, me);
  shufl(lds, u, 16, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the third tabMul and perform fourth fft4.  Do fourth partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 16, numWG, me, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 64, numWG, me);
  shufl(lds, u, 64, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish fourth tabMul and perform final fft4.
  finish_tabMul4_fft4(trig, preloads, u, 64, numWG, me, 1);

// Variant 2 code for SIZE=1024, RADIX=8, threads=128.  Same 8*8*16 structure as the plain version below,
// but the first radix-8 stage (and its tabMul) is done with the FMA-based partial/finish tabMul8 machinery.
// The second radix-8 stage keeps the plain tabMul since shufl_and_fft2 (a combined shuffle + radix-2 fft)
// isn't twiddle-aware -- it works the same regardless of how the preceding tabMul applied its twiddles --
// and the final fft8_16a/fft8_16b already has its own separate FMA-style twiddle handling.
#elif WG == 128 && RADIX == 8 && VARIANT == 2

  T preloads[10];               // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  Trig trig2 = trig + WG*8;     // Skip past old FFT_width trig values to the !save_one_more_mul trig values.  Keep trig unmodified for the second stage's plain tabMul.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This stage's LDS addresses and preloads are not computed before this point (see HOIST_W/H)
  preload_tabMul8_trig(trig2, preloads, 1, numWG, me);

  // Do first fft8, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  partial_tabMul8(partitioned_lds, trig2, preloads, u, 1, numWG, me);
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the first tabMul and perform second fft8.
  finish_tabMul8_fft8(trig2, preloads, u, 1, numWG, me, 0);

  // Second radix-8 stage stays plain -- shufl_and_fft2 doesn't care how the twiddle was applied.
  tabMul(trig, u, 8, me);
  shufl_and_fft2(lds, u, 8, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

// Variant 2 code for SIZE=2K, RADIX=8, threads=256.  Performed as 8 * 8 * 8 * 4 rather than the plain version's 8 * 16 * 16 (below), so
// that every tabMul uses the FMA-based partial/finish tabMul8 machinery, like SIZE=4K.  After the third shufl each thread holds two
// radix-4s (u[0,2,4,6] and u[1,3,5,7], as in fft8_4), see finish_tabMul8_fft8_4.  Fewer FP64 ops than 8 * 16 * 16.
#elif WG == 256 && RADIX == 8 && VARIANT == 2

  T preloads[10];               // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  Trig trig2 = trig + WG*8;     // Skip past old FFT_width trig values to the !save_one_more_mul trig values

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This stage's LDS addresses and preloads are not computed before this point (see HOIST_W/H)
  preload_tabMul8_trig(trig2, preloads, 1, numWG, me);

  // Do first fft8, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  partial_tabMul8(partitioned_lds, trig2, preloads, u, 1, numWG, me);
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the first tabMul and perform second fft8.  Do second partial tabMul and shufl.
  finish_tabMul8_fft8(trig2, preloads, u, 1, numWG, me, 0);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig2, preloads, u, 8, numWG, me);
  shufl(lds, u, 8, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the second tabMul and perform third fft8.  Do third partial tabMul and shufl.
  finish_tabMul8_fft8(trig2, preloads, u, 8, numWG, me, 0);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig2, preloads, u, 64, numWG, me);
  shufl(lds, u, 64, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the third tabMul and perform the final two fft4s.
  finish_tabMul8_fft8_4(trig2, preloads, u, 64, numWG, me);

// Variant 2 code for SIZE=4K, RADIX=8
#elif WG == 512 && RADIX == 8 && VARIANT == 2

  T preloads[10];             // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*8;               // Skip past old FFT_width trig values to the !save_one_more_mul trig values

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This stage's LDS addresses and preloads are not computed before this point (see HOIST_W/H)
  preload_tabMul8_trig(trig, preloads, 1, numWG, me);

  // Do first fft8, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  partial_tabMul8(partitioned_lds, trig, preloads, u, 1, numWG, me);
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the first tabMul and perform second fft8.  Do second partial tabMul and shufl.
  finish_tabMul8_fft8(trig, preloads, u, 1, numWG, me, 0);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig, preloads, u, 8, numWG, me);
  shufl(lds, u, 8, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish the second tabMul and perform third fft8.  Do third partial tabMul and shufl.
  finish_tabMul8_fft8(trig, preloads, u, 8, numWG, me, 0);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig, preloads, u, 64, numWG, me);
  shufl(lds, u, 64, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);

  // Finish third tabMul and perform final fft8.
  finish_tabMul8_fft8(trig, preloads, u, 64, numWG, me, 0);  // We'd rather set save_one_more_mul to 1


// Custom code for SIZE=256, RADIX=8, threads=32.  Performed as 4 * 8 * 8.  Radix-8 allows fewer
// shufls and tabmuls than radix-4.  Fewer instructions, but more registers.
// Uses only 32 threads which is fine on nVidia, lousy on radeon VII (use WMUL=2, TAIL_KERNELS=2).
//
// Details for memory layout, trig data, and shufls:
// Mem:   0     1...  31
//        32
//        ...
//        196
//        224   ...  255
// Only do a radix-4 fft.  Non-standard TABMUL:    (64 3/4 cmuls in blocks of 1 duplicated trig values)
// trig powers are: 0*0 0*1 .. 0*31
//                  0*32    .. 0*63
//                  1*0 1*1 .. 1*31
//                  1*32    .. 1*63
//                  2*0 2*1 .. 2*31
//                  2*32    .. 2*63
//                  3*0 3*1 .. 3*31
//                  3*32    .. 3*63           total trig data (6*32*16=3KB)
// non-standard shufl out:
//        0  64 .. 192   1... 7...
//        8
//        16
//        ...
//        48
//        56
// standard TABMUL:   (8 7/8 cmuls in blocks of 4 duplicated trig values)
// trig powers are: 0000 0000 .. 0000*7
//                  0000 4444 .. 4444*7
//                  0000 8888 .. 8888*7
//                  0000 12 ...
//                  0000 16 ...
//                  0000 20 ...
//                  0000 24 ...
//                  0000 28 ...           total trig data (7*8*16=896B)
// standard shufl out:
//        0  64 .. 192   8...  56...
//        1
//        2
//        ...
//        6
//        7
//
// FP64 and FP32 could benefit by starting the next fft8 after the radix-4 tabmul (easy FMA opportunities).

// Code for SIZE=256, RADIX=8
#elif WG == 32 && RADIX == 8

#if FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH
#error FUSE_WEIGHT_BUTTERFLY not implemented for SIZE=256, RADIX=8
#endif
#if VARIANT == 0
#error Variant 0 not implemented for SIZE=256, RADIX=8
#endif

  fft8_4(u);
  tabMul8_4a(trig, u, 1, lowMe);
  shufl(lds, u, 1, 4, numWG, lowMe);

  fft8(u);
  tabMul8_4b(trig, u, 4, lowMe);
  shufl(lds, u, 4, numWG, lowMe);

  fft8(u);

// Custom code for SIZE=1024, RADIX=8, threads=128.  Performed as 8 * 8 * 2 * 8.  Radix-8 allows fewer
// shufls and tabmuls than radix-4.  Fewer instructions, but more registers.  If we process 4 (or 8)
// independent width lines then we should be able to avoid the mul by w^0 in the next to last radix-8 step.
//
// Details for memory layout, trig data, and shufls:
// Mem:   0     1 ...  127
//        128
//        256
//        384
//        512
//        640
//        768
//        896   ...  1023
// standard TABMUL:    (128 7/8 cmuls in blocks of 1 duplicated trig values)
// trig powers are: 0 0 0  .. 0*127
//                  0 1 2  .. 1*127
//                  0 2 4  .. 2*127
//                  0 3 6  .. 3*127
//                  0 4 8  .. 4*127
//                  0 5 10 .. 5*127
//                  0 6 12 .. 6*127
//                  0 7 14 .. 7*127           total trig data (7*128*16=14KB)
// standard shufl out:
//        0   128 .. 896   1... 15...
//        16
//        32
//        48
//        64
//        80
//        96
//        112
// standard TABMUL:   (16 7/8 cmuls in blocks of 8 duplicated trig values)
// trig powers are: 00000000 00000000 .. 00000000*15
//                  00000000 11111111 .. 11111111*15
//                  00000000 22222222 .. 22222222*15
//                  00000000 33333333 .. 33333333*15
//                  00000000 44444444 .. 44444444*15
//                  00000000 55555555 .. 55555555*15
//                  00000000 66666666 .. 66666666*15
//                  00000000 77777777 .. 77777777*15           total trig data (7*16*16=1.75KB)
// shufl out with an fft2:
//        0  128 .. 896  16 .. 112...  8...
//        1
//        2
//        3
//        4
//        5
//        6
//        7

// Code for SIZE=1024, RADIX=8
#elif WG == 128 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  if (HOIST >= 1 && VARIANT == 0) { OPAQUE_F64(w.x); OPAQUE_F64(w.y); }   // Nor its twiddle power chain
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  if (VARIANT == 0) chainMul(u, w);
  else tabMul(trig, u, 1, me);
  shufl(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  if (HOIST >= 1 && VARIANT == 0) { OPAQUE_F64(w.x); OPAQUE_F64(w.y); }
  fft8(u);
  if (VARIANT == 0) chainMul(u, w = bcast(w, 8));
  else tabMul(trig, u, 8, me);
  shufl_and_fft2(lds, u, 8, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

// Custom code for SIZE=2048, RADIX=8, threads=128.  Performed as 8 * 16 * 16.
//
// Details for memory layout, trig data, and shufls:
// Mem:   0     1 ...  255
//        256
//        512
//        768
//        1024
//        1280
//        1536
//        1768   ...  2047
// standard TABMUL:    (128 7/8 cmuls in blocks of 1 duplicated trig values)
// trig powers are: 0 0 0  .. 0*255
//                  0 1 2  .. 1*255
//                  0 2 4  .. 2*255
//                  0 3 6  .. 3*255
//                  0 4 8  .. 4*255
//                  0 5 10 .. 5*255
//                  0 6 12 .. 6*255
//                  0 7 14 .. 7*255           total trig data (7*256*16=28KB)
// shufl out with an fft2:
//        0   256 .. 1768   1...   16...
//        32
//        64
//        96
//        128
//        160
//        192
//        224
// tabMul16:   (16 15/16 cmuls in blocks of 8 duplicated trig values)
// trig powers are: 00000000 00000000 .. 00000000*15 88888888*0 88888888 .. 88888888*15
//                  00000000 11111111 .. 11111111*15 99999999*0 99999999 .. 99999999*15
//                  00000000 22222222 .. 22222222*15 AAAAAAAA*0 AAAAAAAA .. AAAAAAAA*15
//                  00000000 33333333 .. 33333333*15 BBBBBBBB*0 BBBBBBBB .. BBBBBBBB*15
//                  00000000 44444444 .. 44444444*15 CCCCCCCC*0 CCCCCCCC .. CCCCCCCC*15
//                  00000000 55555555 .. 55555555*15 DDDDDDDD*0 DDDDDDDD .. DDDDDDDD*15
//                  00000000 66666666 .. 66666666*15 EEEEEEEE*0 EEEEEEEE .. EEEEEEEE*15
//                  00000000 77777777 .. 77777777*15 FFFFFFFF*0 FFFFFFFF .. FFFFFFFF*15    total trig data (15*16*16=3840B)
// shufl out with an fft2:
//        0  256 .. 1768  16...  8...
//        1
//        2
//        3
//        4
//        5
//        6
//        7

// Code for SIZE=2048, RADIX=8
#elif WG == 256 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  tabMul(trig, u, 1, me);
  shufl_and_fft2(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);
  tabMul16(trig, u, me);
  shufl_and_fft2(lds, u, 16, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

#else

  // Old / original version

  // With FUSE_WEIGHT_BUTTERFLY carryFused has already done the first radix step's first butterfly.  Do that step ahead of the loop:
  // in a rolled loop (UNROLL = 0) an "s == 1" test would compile both versions of the radix step into the loop body, plus a branch.
  u32 s0 = 1;
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) {
    u32 me = lowMe;
    if (HOIST >= 1) OPAQUE(me);
    if (HOIST >= 1 && VARIANT == 0) { OPAQUE_F64(w.x); OPAQUE_F64(w.y); }
    fft_RADIX_skip1(u);
    if (VARIANT == 0) chainMul(u, w = bcast(w, 1));
    else tabMul(trig, u, 1, me);
    shufl(lds, u, 1, numWG, me);
    s0 = RADIX;
  }

  // UNROLL (UNROLL_W / UNROLL_H) = 1 always unrolls this loop completely, 0 never unrolls it.  The pragmas work for both
  // OpenCL and NVRTC.  (Without them the compiler decides; ROCm kept this loop rolled even with UNROLL = 1.)
#if UNROLL
  #pragma unroll
#else
  #pragma unroll 1
#endif
  for (u32 s = s0; s < WG; s *= RADIX) {
    u32 me = lowMe;
    if (HOIST >= 1) OPAQUE(me);     // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
    if (HOIST >= 1 && VARIANT == 0) { OPAQUE_F64(w.x); OPAQUE_F64(w.y); }   // Nor its twiddle power chain
    fft_RADIX(u);
    if (VARIANT == 0) chainMul(u, w = bcast(w, s));
    else tabMul(trig, u, s, me);
    shufl(lds, u, s, numWG, me);
  }
  fft_RADIX(u);

#endif
}

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

void OVERLOAD fft_RADIX(F2 *u) {
#if RADIX == 4
  fft4(u);
#elif RADIX == 8
  fft8(u);
#else
#error RADIX
#endif
}

// For FUSE_WEIGHT_BUTTERFLY, see the FP64 version above
void OVERLOAD fft_RADIX_skip1(F2 *u) {
#if RADIX == 4
  fft4_skip1(u);
#elif RADIX == 8
  fft8_skip1(u);
#else
#error FUSE_WEIGHT_BUTTERFLY not implemented for this RADIX
#endif
}

void OVERLOAD chainMul4(F2 *u, F2 w) {
  u[1] = cmul(u[1], w);

  F2 base = csqTrig(w);
  u[2] = cmul(u[2], base);

  base = ccubeTrig(base, w);
  u[3] = cmul(u[3], base);
}

void OVERLOAD chainMul8(F2 *u, F2 w) {
  u[1] = cmulFancy(u[1], w);
                                                  //GWBUG - see FP64 version for many possible optimizations
  F2 w2 = csqTrigFancy(w);
  u[2] = cmulFancy(u[2], w2);

  F2 w3 = ccubeTrigFancy(w2, w);
  u[3] = cmulFancy(u[3], w3);

  w3.x += 1;
  F2 base = cmulFancy(w3, w);
  for (int i = 4; i < 8; ++i) {
    u[i] = cmul(u[i], base);
    base = cmulFancy(base, w);
  }
}

void OVERLOAD chainMul(F2 *u, F2 w) {
  // Do a length 4 chain mul
  if (RADIX == 4) chainMul4(u, w);
  // Do a length 8 chain mul
  if (RADIX == 8) chainMul8(u, w);
}

void OVERLOAD tabMul(TrigFP32 trig, F2 *u, u32 f, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
#if CUDA_BACKEND && HAS_PTX>=1200 && __CUDACC_VER_MAJOR__>=13 && WG==64 && RADIX==8 && !TABMUL_CHAIN32 && TFLOAD_TYPE==5 && WIDTH==512 && SMALL_HEIGHT==512 && NW==8 && NH==8 && (FFT_TYPE==2 || FFT_TYPE==4) && (MIDDLE==6 || MIDDLE==7 || MIDDLE==9) && VEC_TRIG32>=1 && VEC_TRIG32<=3 && ((DOING_WIDTH && (VEC_TRIG32&1)) || (DOING_HEIGHT && (VEC_TRIG32&2)))
  // The first stage has 64 distinct columns. Load powers (1,2), (3),
  // (4,5,6,7). The second stage uses 8 columns, each shared by eight
  // consecutive threads. Its second 32-byte slot has one unused pair.
  if (f==1) {
    F2 w1,w2,w3,w4,w5,w6,w7;
    __asm("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" :
      "=f"(w1.x),"=f"(w1.y),"=f"(w2.x),"=f"(w2.y) : "l"(trig+1088 + 2*me));
    u[1]=cmulFancy(u[1],w1);
    u[2]=cmul(u[2],w2);
    w3=TFLOAD(&trig[1216+me]);
    u[3]=cmul(u[3],w3);
    __asm("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" :
      "=f"(w4.x),"=f"(w4.y),"=f"(w5.x),"=f"(w5.y),"=f"(w6.x),"=f"(w6.y),"=f"(w7.x),"=f"(w7.y) : "l"(trig+1280 + 4*me));
    u[4]=cmul(u[4],w4);
    u[5]=cmul(u[5],w5);
    u[6]=cmul(u[6],w6);
    u[7]=cmul(u[7],w7);
    return;
  }
  if (f==8) {
    F2 w1,w2,w3,w4,w5,w6,w7;
    __asm("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" :
      "=f"(w1.x),"=f"(w1.y),"=f"(w2.x),"=f"(w2.y),"=f"(w3.x),"=f"(w3.y),"=f"(w4.x),"=f"(w4.y) : "l"(trig+448 + 4*(me / 8)));
    u[1]=cmulFancy(u[1],w1);
    u[2]=cmul(u[2],w2);
    u[3]=cmul(u[3],w3);
    u[4]=cmul(u[4],w4);
    __asm("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,_,_}, [%6];" :
      "=f"(w5.x),"=f"(w5.y),"=f"(w6.x),"=f"(w6.y),"=f"(w7.x),"=f"(w7.y) : "l"(trig+480 + 4*(me / 8)));
    u[5]=cmul(u[5],w5);
    u[6]=cmul(u[6],w6);
    u[7]=cmul(u[7],w7);
    return;
  }
#endif
  u32 p = me & ~(f - 1);

// This code uses chained complex multiplies which could be faster on GPUs with great mul throughput or poor memory bandwidth or caching.

  if (TABMUL_CHAIN32) {
    chainMul(u, TFLOAD(&trig[p]));
    return;
  }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

  if (!TABMUL_CHAIN32) {
    if (RADIX >= 8) {
      u[1] = cmulFancy(u[1], TFLOAD(&trig[p]));
    } else {
      u[1] = cmul(u[1], TFLOAD(&trig[p]));
    }
    for (u32 i = 2; i < RADIX; ++i) {
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*WG + p]));
    }
    return;
  }
}

// Twiddles for the middle radix-16 step of SIZE=2K, RADIX=8 (performed as 8 * 16 * 16, see fft_common).  Lane me = h * WG/2 + 8q + k
// holds radix-16 output 2i+h of column q in u[i], which gets multiplied by w256^(q*(2i+h)).  Lanes with h=0 skip the mul by w^0.
// The 15 lines of 16 trig values (line j-1 holds w256^(q*j)) are stored after the standard 7 lines of WG trig values.
void OVERLOAD tabMul16(TrigFP32 trig, F2 *u, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
  trig += 7 * WG;
  u32 q = (me % (WG / 2)) / 8;
  u32 h = me / (WG / 2);
  for (u32 i = 0; i < 8; ++i) {
    if (i == 0 && h == 0) continue;
    u[i] = cmul(u[i], TFLOAD(&trig[(2 * i + h - 1) * 16 + q]));
  }
}

// Tabmul after doing an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4a(TrigFP32 trig, F2 *u, u32 f, u32 me) {

  if (f == 1) {                      // fft8_4 is performed first
    u32 p = me;

// This code uses chained complex multiplies which could be faster on GPUs with great SP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Perform two length=4 chain muls.

    if (TABMUL_CHAIN32) {
      F2 w  = TFLOAD(&trig[p]);
      F2 w2 = TFLOAD(&trig[WG + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      F2 base  = csqTrig(w);
      F2 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

    if (!TABMUL_CHAIN32) {
      for (u32 i = 2; i < RADIX; ++i) {
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG + p]));
      }
    }
  }

  else {                      // fft8_4 is performed after an initial fft8

// This code uses chained complex multiplies which could be faster on GPUs with great SP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Perform two length=4 chain muls.

    u32 p = me / 8;                 // Generate index into condensed trig table that does not have duplicated trig values
    trig += 7 * WG;                 // Skip over the trig values used in the first tabmul
    if (TABMUL_CHAIN32) {
      F2 w  = TFLOAD(&trig[p]);
      F2 w2 = TFLOAD(&trig[WG/8 + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      F2 base  = csqTrig(w);
      F2 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

    if (!TABMUL_CHAIN32) {
      for (u32 i = 2; i < RADIX; ++i) {
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG/8 + p]));
      }
    }
  }
}

// Later tabmuls after starting with an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4b(TrigFP32 trig, F2 *u, u32 f, u32 me) {

// This code uses chained complex multiplies which could be faster on GPUs with great SP throughput or poor memory bandwidth or caching.
// This ought to be the least accurate version of Tabmul.  In practice, this is just as accurate as reading precomputed values from memory.
// Apparently, chained Fancy muls at n=8 lengths are very accurate.

  if (TABMUL_CHAIN32) {
    u32 p = me & ~(f - 1);
    F2 w = TFLOAD(&trig[p]);

//    u[1] = cmulFancy(u[1], w);                                // GW: - this should use Fancy, but tabmul8_4a does not and it could for half of the data
//    T2 w2 = csqTrigFancy(w);
//    u[2] = cmulFancy(u[2], w2);
//    T2 w3 = ccubeTrigFancy(w2, w);
//    u[3] = cmulFancy(u[3], w3);
//    w3.x += 1;
//    T2 base = cmulFancy(w3, w);
//    for (int i = 4; i < 8; ++i) {
//      u[i] = cmul(u[i], base);
//      base = cmulFancy(base, w);
//    }

    u[1] = cmul(u[1], w);                               // GW: - this should use Fancy, but tabmul8_4a does not and it could for half of the data
    F2 w2 = csqTrig(w);
    u[2] = cmul(u[2], w2);
    F2 w3 = ccubeTrig(w2, w);
    u[3] = cmul(u[3], w3);
    F2 base = cmul(w3, w);
    for (int i = 4; i < 8; ++i) {
      u[i] = cmul(u[i], base);
      base = cmul(base, w);
    }
  }

// Theoretically, maximum accuracy.  Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

  if (!TABMUL_CHAIN32) {
    u32 p = (me/4) & ~(f/4 - 1);     // Generate index into condensed trig table that does not have duplicated trig values
    trig += 6 * WG;                  // Skip over the trig values used in tabmul8_4a

//GW:  Can any of these be Fancy? Yes, u[1] and u[2]
    for (u32 i = 1; i < RADIX; ++i) {
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*(WG/4) + p]));
    }
  }
}

//************************************************************************************
// New fft WIDTH and HEIGHT macros to support radix-4 FFTs with more FMA instructions
//************************************************************************************

// Some OpenCL compilers are having trouble with fma on floats.  Specifically, line "X2_via_FMA(u[3], preloads[7], u[7]);  u[7] = mul_3t8_delayed(u[7]);".
// Since we're not enabling FP32 variant 2 by default, don't include these "more FMA" routines.

#if ENABLE_FP32_VARIANT_2

// Copy of macro from fft4 and fft8 with FMAs added
#define X2_via_FMA(a, c, b) { F2 t = a; a = fma(c, b, t); b = fma(-c, b, t); }

// Preload trig values for the first partial tabMul.  We load the sine/cosine values early so that F64 ops can hide the read latency.
void preload_tabMul4_trig(TrigFP32 trig, F *preloads, u32 f, u32 numWG, u32 me) {
  TrigSingleFP32 trig1 = (TrigSingleFP32) trig;

  // Read 3 lines of sine/cosine values for the first fft4.  Read two of the lines as a pair as AMD likes T2 global memory reads
  TrigFP32 trig2 = (TrigFP32) trig1;
  F2 sine_over_cosines = TFLOAD(&trig2[me]);
  preloads[0] = sine_over_cosines.x;
  preloads[1] = sine_over_cosines.y;
  // Read 3rd line
  preloads[2] = TFLOAD(&trig1[2*WG + me]);
}

// Do a partial tabMul.  Save the mul-by-cosine for later FMA instructions.
void partial_tabMul4(local F2 *lds, TrigFP32 trig, F *preloads, F2 *u, u32 f, u32 numWG, u32 me) {
  local F *lds1 = (local F *) lds;
  TrigSingleFP32 trig1 = (TrigSingleFP32) trig;
  trig1 += 4*WG;                // Skip past sine_over_cosine values

  // Use LDS memory to distribute preloaded trig values.
  if (f > 1) {
    bar(WG);
    lds1[me] = preloads[4];     // Preloaded sine/cosine values
    lds1[WG+me] = preloads[5];  // Preloaded cosine values
  }

  // Apply sine/cosines
  bar(WG);
  for (u32 i = 1; i < 4; ++i) {
    F sine_over_cosine;
    if (f == 1) sine_over_cosine = preloads[i-1];
    else sine_over_cosine = lds1[i*(WG/4) + (me/f)*(f/4)];
    u[i] = partial_cmul(u[i], sine_over_cosine);
  }

  // Preload cosines for finishing first tabMul (done after using up preloaded sine/cosine values).  Hopefully, shufl will hide the latency.
  if (f == 1) {
    // Read pairs of lines to make AMD happy with T2 global memory loads
    for (u32 i = 0; i < 4; i += 2) {
      TrigFP32 trig2 = (TrigFP32) (trig1 + i*WG);
      F2 cosines = TFLOAD(&trig2[me]);
      preloads[i] = cosines.x;
      preloads[i+1] = cosines.y;
    }
  }
  else {
    // Load cosine1, cosine2, cosine3/cosine1
    if (f < WG/4) preloads[0] = lds1[WG + ((me/f) & 3) * WG/4 + (0 * WG + me)/(4*f) * f/4];
    preloads[2] = lds1[WG + ((me/f) & 3) * WG/4 + (2 * WG + me)/(4*f) * f/4];
    preloads[3] = lds1[WG + ((me/f) & 3) * WG/4 + (3 * WG + me)/(4*f) * f/4];
    preloads[1] = lds1[WG + ((me/f) & 3) * WG/4 + (1 * WG + me)/(4*f) * f/4];
  }
}

// Finish off a partial tabMul while doing next fft4 making more use of FMA.
void finish_tabMul4_fft4(TrigFP32 trig, F *preloads, F2 *u, u32 f, u32 numWG, u32 me, u32 save_one_more_mul) {
  TrigSingleFP32 trig1 = (TrigSingleFP32) trig;

  //
  // Mimic a traditional fft4 but use FMA instructions to apply the cosine multiplies.
  //

  // Apply cosine0 to u[0]
  if (f < WG/4) u[0] = u[0] * preloads[0];

  // Apply cosine2, cosine3/cosine1 to u[2] and u[3] using FMA
  X2_via_FMA(u[0], preloads[2], u[2]);
  X2_via_FMA(u[1], preloads[3], u[3]);  u[3] = mul_t4(u[3]);

  // Preload one line of sine/cosines and one line of cosines for later tabMuls.  We'll later broadcast these values as needed using LDS.
  if (f == 1) {
    preloads[4] = TFLOAD(&trig1[3*WG + me]);             // Sine/cosines for later tabMuls
    preloads[5] = TFLOAD(&trig1[4*WG + 4*WG + me]);      // Cosines for later tabMuls
  }

  // Do the last level of fft4 applying cosine1
  X2_via_FMA(u[0], preloads[1], u[1]);
  X2_via_FMA(u[2], preloads[1], u[3]);

  // revbin [0, 2, 1, 3] undo
  SWAP(u[1], u[2]);
}

//************************************************************************************
// New fft WIDTH and HEIGHT macros to support radix-8 FFTs with more FMA instructions
//************************************************************************************

// Preload trig values for the first partial tabMul.  We load the sine/cosine values early so that F64 ops can hide the read latency.
void preload_tabMul8_trig(TrigFP32 trig, F *preloads, u32 f, u32 numWG, u32 me) {
  TrigSingleFP32 trig1 = (TrigSingleFP32) trig;

  // Read 7 lines of sine/cosine values for the first fft8.  Read six of the lines as pairs as AMD likes T2 global memory reads
  for (u32 i = 1; i < 7; i += 2) {
    TrigFP32 trig2 = (TrigFP32) (trig1 + (i-1)*WG);
    F2 sine_over_cosines = TFLOAD(&trig2[me]);
    preloads[i-1] = sine_over_cosines.x;
    preloads[i] = sine_over_cosines.y;
  }
  // Read 7th line
  preloads[6] = TFLOAD(&trig1[6*WG + me]);
}

// Do a partial tabMul.  Save the mul-by-cosine for later FMA instructions.
void partial_tabMul8(local F2 *lds, TrigFP32 trig, F *preloads, F2 *u, u32 f, u32 numWG, u32 me) {
  local F *lds1 = (local F *) lds;
  TrigSingleFP32 trig1 = (TrigSingleFP32) trig;
  trig1 += 8*WG;                // Skip past sine_over_cosine values

  // Use LDS memory to distribute preloaded trig values.
  if (f > 1) {
    bar(WG);
    lds1[me] = preloads[8];     // Preloaded sine/cosine values
    lds1[WG+me] = preloads[9];  // Preloaded cosine values
  }

  // Apply sine/cosines
  bar(WG);
  for (u32 i = 1; i < 8; ++i) {
    F sine_over_cosine;
    if (f == 1) sine_over_cosine = preloads[i-1];
    else sine_over_cosine = lds1[i*(WG/8) + (me/f)*(f/8)];
    u[i] = partial_cmul(u[i], sine_over_cosine);
  }

  // Preload cosines for finishing first tabMul (done after using up preloaded sine/cosine values).  Hopefully, shufl will hide the latency.
  if (f == 1) {
    // Read pairs of lines to make AMD happy with T2 global memory loads
    for (u32 i = 0; i < 8; i += 2) {
      TrigFP32 trig2 = (TrigFP32) (trig1 + i*WG);
      F2 cosines = TFLOAD(&trig2[me]);
      preloads[i] = cosines.x;
      preloads[i+1] = cosines.y;
    }
  }
  else {
    // Load cosine4, cosine5/cosine1, cosine6/cosine2, cosine7/cosine3, cosine2, cosine3/cosine1, cosine1
    // Load them in the order they will be used, though it probably won't matter.
    if (f < WG/8) preloads[0] = lds1[WG + ((me/f) & 7) * WG/8 + (0 * WG + me)/(8*f) * f/8];
    preloads[1] = lds1[WG + ((me/f) & 7) * WG/8 + (1 * WG + me)/(8*f) * f/8];
    preloads[4] = lds1[WG + ((me/f) & 7) * WG/8 + (4 * WG + me)/(8*f) * f/8];
    preloads[5] = lds1[WG + ((me/f) & 7) * WG/8 + (5 * WG + me)/(8*f) * f/8];
    preloads[6] = lds1[WG + ((me/f) & 7) * WG/8 + (6 * WG + me)/(8*f) * f/8];
    preloads[7] = lds1[WG + ((me/f) & 7) * WG/8 + (7 * WG + me)/(8*f) * f/8];
    preloads[2] = lds1[WG + ((me/f) & 7) * WG/8 + (2 * WG + me)/(8*f) * f/8];
    preloads[3] = lds1[WG + ((me/f) & 7) * WG/8 + (3 * WG + me)/(8*f) * f/8];
  }
}

// Finish off a partial tabMul while doing next fft8 making more use of FMA.
void finish_tabMul8_fft8(TrigFP32 trig, F *preloads, F2 *u, u32 f, u32 numWG, u32 me, u32 save_one_more_mul) {
  TrigSingleFP32 trig1 = (TrigSingleFP32) trig;

  //
  // Mimic a traditional fft8 but use FMA instructions to apply the cosine multiplies.
  //

  // Apply cosine0 to u[0]
  if (f < WG/8) u[0] = u[0] * preloads[0];

  if (save_one_more_mul) {   // This should always be the best option.  ROCm optimizer is doing something weird in fft_WIDTH case.

    // Apply cosine4, cosine5/cosine1, cosine6/cosine2, cosine7/cosine3 to u[4] through u[7] using FMA
    X2_via_FMA(u[0], preloads[4], u[4]);
    X2_via_FMA(u[1], preloads[5], u[5]);  u[5] = mul_t8_delayed(u[5]);
    X2_via_FMA(u[2], preloads[6], u[6]);  u[6] = mul_t4(u[6]);
    X2_via_FMA(u[3], preloads[7], u[7]);  u[7] = mul_3t8_delayed(u[7]);

    // Preload one line of sine/cosines and one line of cosines for second tabMul.  We'll later broadcast these values as needed using LDS.
    if (f == 1) {
      preloads[8] = TFLOAD(&trig1[7*WG + me]);             // Sine/cosines for second tabMul
      preloads[9] = TFLOAD(&trig1[8*WG + 8*WG + me]);      // Cosines for second tabMul
    }

    // Do the fft4Core and fft4CoreSpecial applying cosine2, cosine3/cosine1
    X2_via_FMA(u[0], preloads[2], u[2]);
    X2_via_FMA(u[4], preloads[2], u[6]);
    X2_via_FMA(u[1], preloads[3], u[3]);  u[3] = mul_t4(u[3]);
    X2_via_FMA(u[5], preloads[3], u[7]);  u[7] = mul_t4(u[7]);

    // Do last level of fft8 applying cosine1
//TODO: Save this MUL by SQRT(1/2) by pre-computing cosine1*SQRTHALF
    F cosine1_SQRT1_2 = preloads[1] * (float) M_SQRT1_2;
    X2_via_FMA(u[0], preloads[1], u[1]);
    X2_via_FMA(u[2], preloads[1], u[3]);
    X2_via_FMA(u[4], cosine1_SQRT1_2, u[5]);
    X2_via_FMA(u[6], cosine1_SQRT1_2, u[7]);

  } else {

    // Apply cosine to u[1]
    u[1] = u[1] * preloads[1];

    // Apply cosine4, cosine5, cosine6/cosine2, cosine7/cosine3 to u[4] through u[7] using FMA
    X2_via_FMA(u[0], preloads[4], u[4]);
    X2_via_FMA(u[1], preloads[5], u[5]);  u[5] = mul_t8_delayed(u[5]);
    X2_via_FMA(u[2], preloads[6], u[6]);  u[6] = mul_t4(u[6]);
    X2_via_FMA(u[3], preloads[7], u[7]);  u[7] = mul_3t8_delayed(u[7]);

    // Preload one line of sine/cosines and one line of cosines for second tabMul.  We'll later broadcast these values as needed using LDS.
    if (f == 1) {
      preloads[8] = TFLOAD(&trig1[7*WG + me]);             // Sine/cosines for second tabMul
      preloads[9] = TFLOAD(&trig1[8*WG + 8*WG + me]);      // Cosines for second tabMul
    }

    // Do the fft4Core and fft4CoreSpecial applying cosine2, cosine3
    X2_via_FMA(u[0], preloads[2], u[2]);
    X2_via_FMA(u[4], preloads[2], u[6]);
    X2_via_FMA(u[1], preloads[3], u[3]);  u[3] = mul_t4(u[3]);
    X2_via_FMA(u[5], preloads[3], u[7]);  u[7] = mul_t4(u[7]);

    // Do last level of fft8
    X2(u[0], u[1]);
    X2(u[2], u[3]);
    X2ad(u[4], u[5], M_SQRT1_2);
    X2ad(u[6], u[7], M_SQRT1_2);
  }

  // revbin [0, 4, 2, 6, 1, 5, 3, 7] undo
  SWAP(u[1], u[4]);
  SWAP(u[3], u[6]);
}

#endif

// Variant 2 code uses more FMA instructions than the original fft version.
// The tabMul after fft8 only does a partial complex multiply, saving a mul-by-cosine for the next fft8 using FMA instructions.
// To maximize FMA opportunities we precompute trig values as cosine and sine/cosine rather than cosine and sine.
// The downside is sine/cosine cannot be computed with chained multiplies.

void OVERLOAD fft_common(local F2 *lds, F2 *u, TrigFP32 trig, u32 numWG, u32 lowMe, int callnum) {

  // This line mimics shufl -- partition lds
  local F2* partitioned_lds = LDSptr(lds, numWG);

// Variant 2 code for SIZE=256, RADIX=4
#if ENABLE_FP32_VARIANT_2 && WG == 64 && RADIX == 4 && VARIANT == 2

  F preloads[6];              // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*4 + 2*WG*4;      // Skip past old FFT_width trig values.  Also skip past !save_one_more_mul trig values.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  preload_tabMul4_trig(trig, preloads, 1, numWG, lowMe);

  // Do first fft4, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft4_skip1(u); else fft4(u);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 1, numWG, lowMe);
  shufl(lds, u, 1, numWG, lowMe);

  // Finish the first tabMul and perform second fft4.  Do second partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 1, numWG, lowMe, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 4, numWG, lowMe);
  shufl(lds, u, 4, numWG, lowMe);

  // Finish the second tabMul and perform third fft4.  Do third partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 4, numWG, lowMe, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 16, numWG, lowMe);
  shufl(lds, u, 16, numWG, lowMe);

  // Finish third tabMul and perform final fft4.
  finish_tabMul4_fft4(trig, preloads, u, 16, numWG, lowMe, 1);

// Variant 2 code for SIZE=512, RADIX=8
#elif ENABLE_FP32_VARIANT_2 && WG == 64 && RADIX == 8 && VARIANT == 2

  F preloads[10];                        // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*8 + SAVE_ONE_MUL*2*WG*8;    // Skip past old FFT_width trig values.  Also skip past !save_one_more_mul trig values.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  preload_tabMul8_trig(trig, preloads, 1, numWG, lowMe);

  // Do first fft8, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  partial_tabMul8(partitioned_lds, trig, preloads, u, 1, numWG, lowMe);
  shufl(lds, u, 1, numWG, lowMe);

  // Finish the first tabMul and perform second fft8.  Do second partial tabMul and shufl.
  finish_tabMul8_fft8(trig, preloads, u, 1, numWG, lowMe, SAVE_ONE_MUL);
  partial_tabMul8(partitioned_lds, trig, preloads, u, 8, numWG, lowMe);
  shufl(lds, u, 8, numWG, lowMe);

  // Finish second tabMul and perform final fft8.
  finish_tabMul8_fft8(trig, preloads, u, 8, numWG, lowMe, SAVE_ONE_MUL);

// Variant 2 code for SIZE=1024, RADIX=4
#elif ENABLE_FP32_VARIANT_2 && WG == 256 && RADIX == 4 && VARIANT == 2

  F preloads[6];              // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*4 + 2*WG*4;      // Skip past old FFT_width trig values.  Also skip past !save_one_more_mul trig values.

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  preload_tabMul4_trig(trig, preloads, 1, numWG, lowMe);

  // Do first fft4, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft4_skip1(u); else fft4(u);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 1, numWG, lowMe);
  shufl(lds, u, 1, numWG, lowMe);

  // Finish the first tabMul and perform second fft4.  Do second partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 1, numWG, lowMe, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 4, numWG, lowMe);
  shufl(lds, u, 4, numWG, lowMe);

  // Finish the second tabMul and perform third fft4.  Do third partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 4, numWG, lowMe, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 16, numWG, lowMe);
  shufl(lds, u, 16, numWG, lowMe);

  // Finish the third tabMul and perform fourth fft4.  Do fourth partial tabMul and shufl.
  finish_tabMul4_fft4(trig, preloads, u, 16, numWG, lowMe, 1);
  partial_tabMul4(partitioned_lds, trig, preloads, u, 64, numWG, lowMe);
  shufl(lds, u, 64, numWG, lowMe);

  // Finish fourth tabMul and perform final fft4.
  finish_tabMul4_fft4(trig, preloads, u, 64, numWG, lowMe, 1);

// Variant 2 code for SIZE=4K, RADIX=8
#elif ENABLE_FP32_VARIANT_2 && WG == 512 && RADIX == 8 && VARIANT == 2

  F preloads[10];             // Place to store preloaded trig values.  We want F64 ops to hide load latencies without creating register pressure.
  trig += WG*8;               // Skip past old FFT_width trig values to the !save_one_more_mul trig values

  // Preload trig values to hide global memory latencies.  As the preloads are used, the next set of trig values are preloaded.
  preload_tabMul8_trig(trig, preloads, 1, numWG, lowMe);

  // Do first fft8, partial tabMul, and shufl.
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  partial_tabMul8(partitioned_lds, trig, preloads, u, 1, numWG, lowMe);
  shufl(lds, u, 1, numWG, lowMe);

  // Finish the first tabMul and perform second fft8.  Do second partial tabMul and shufl.
  finish_tabMul8_fft8(trig, preloads, u, 1, numWG, lowMe, 0);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig, preloads, u, 8, numWG, lowMe);
  shufl(lds, u, 8, numWG, lowMe);

  // Finish the second tabMul and perform third fft8.  Do third partial tabMul and shufl.
  finish_tabMul8_fft8(trig, preloads, u, 8, numWG, lowMe, 0);  // We'd rather set save_one_more_mul to 1
  partial_tabMul8(partitioned_lds, trig, preloads, u, 64, numWG, lowMe);
  shufl(lds, u, 64, numWG, lowMe);

  // Finish third tabMul and perform final fft8.
  finish_tabMul8_fft8(trig, preloads, u, 64, numWG, lowMe, 0);  // We'd rather set save_one_more_mul to 1

// Code for SIZE=256, RADIX=8
#elif WG == 32 && RADIX == 8

#if FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH
#error FUSE_WEIGHT_BUTTERFLY not implemented for SIZE=256, RADIX=8
#endif
  fft8_4(u);
  tabMul8_4a(trig, u, 1, lowMe);
  shufl(lds, u, 1, 4, numWG, lowMe);

  fft8(u);
  tabMul8_4b(trig, u, 4, lowMe);
  shufl(lds, u, 4, numWG, lowMe);

  fft8(u);

// Code for SIZE=1024, RADIX=8
#elif WG == 128 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  tabMul(trig, u, 1, me);
  shufl(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  fft8(u);
  tabMul(trig, u, 8, me);
  shufl_and_fft2(lds, u, 8, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

// Code for SIZE=2048, RADIX=8, threads=256.  Performed as 8 * 16 * 16 using the same pieces as SIZE=1024 (see above), which
// needs only two shufls.  The first radix-16 step's radix-2 is done in the first shufl_and_fft2, the second's in the second.
#elif WG == 256 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) fft8_skip1(u); else fft8(u);
  tabMul(trig, u, 1, me);
  shufl_and_fft2(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);
  tabMul16(trig, u, me);
  shufl_and_fft2(lds, u, 16, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

#else

  // Old / original version

  // With FUSE_WEIGHT_BUTTERFLY carryFused has already done the first radix step's first butterfly.  Do that step ahead of the loop:
  // in a rolled loop (UNROLL = 0) an "s == 1" test would compile both versions of the radix step into the loop body, plus a branch.
  u32 s0 = 1;
  if (FUSE_WEIGHT_BUTTERFLY && DOING_WIDTH && callnum == 2) {
    u32 me = lowMe;
    if (HOIST >= 1) OPAQUE(me);
    fft_RADIX_skip1(u);
    tabMul(trig, u, 1, me);
    shufl(lds, u, 1, numWG, me);
    s0 = RADIX;
  }

  // UNROLL (UNROLL_W / UNROLL_H) = 1 always unrolls this loop completely, 0 never unrolls it.  The pragmas work for both
  // OpenCL and NVRTC.  (Without them the compiler decides; ROCm kept this loop rolled even with UNROLL = 1.)
#if UNROLL
  #pragma unroll
#else
  #pragma unroll 1
#endif
  for (u32 s = s0; s < WG; s *= RADIX) {
    u32 me = lowMe;
    if (HOIST >= 1) OPAQUE(me);     // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
    fft_RADIX(u);
    tabMul(trig, u, s, me);
    shufl(lds, u, s, numWG, me);
  }
  fft_RADIX(u);

#endif
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if WG == 64 && RADIX == 8 && !TABMUL_CHAIN31 && ((DOING_WIDTH && (TW_RAW31 & 1)) || (DOING_HEIGHT && (TW_RAW31 & 2)))
#define TW_RAW31_ON 1
// For each complex output of a final radix-2 butterfly, a+b-P and
// a-b have signed components in [-P,P]. No reduction is needed yet.
// c,d are doubled balanced twiddle components. The even dot product
// fits int64 because 2P(P-1)<2^63. Therefore its arithmetic high
// limb is in [-P,P], so one correction and a final fold suffice.
u32 rawDot31(i32 a,i32 c,i32 b,i32 d) {
  i64 dot;
#if HAS_PTX && !(TW_RAW31 & 4)
  __asm("{.reg .s64 t; mul.wide.s32 t,%1,%2; mad.wide.s32 %0,%3,%4,t;}"
      : "=l"(dot) : "r"(a), "r"(c), "r"(b), "r"(d));
#else
  dot=(i64)a*c+(i64)b*d;
#endif
  i32 hi=(i32)(dot >> 32);
#if TW_RAW31 & 8
  u32 h=min((u32)hi,(u32)hi+M31);
  u32 sum=h+((u32)dot>>1);
  return min(sum,sum-M31);
#else
  return modM31(modM31(hi)+((u32)dot>>1));
#endif
}
GF31 rawProduct31(GF31 a,GF31 w) {
  const i32 x=(i32)a.x, y=(i32)a.y, c=(i32)w.x, d=(i32)w.y;
  return U2(rawDot31(x,c,y,-d),rawDot31(x,d,y,c));
}
void rawPair31(GF31 *pa, GF31 *pb) {
  GF31 u=*pa,v=*pb;
  *pa=U2(u.x+v.x-M31,u.y+v.y-M31);
  *pb=U2(u.x-v.x,u.y-v.y);
}
void raw8Step31(GF31 *u,TrigGF31 trig,u32 step,u32 me) {
  X2(u[0], u[4]); X2_mul_t8(u[1],u[5]); X2_mul_t4(u[2],u[6]); X2_mul_3t8(u[3],u[7]);
  X2(u[0],u[2]); X2_mul_t4(u[1],u[3]);
  X2(u[4],u[6]); X2_mul_t4(u[5],u[7]);
  GF31 z=u[0]; u[0]=add(u[0],u[1]); u[1]=U2(z.x-u[1].x,z.y-u[1].y);
  rawPair31(u+2,u+3);rawPair31(u+4,u+5);rawPair31(u+6,u+7);
  SWAP(u[1],u[4]);SWAP(u[3],u[6]);
  if(HOIST==2) OPAQUE(me);
  const u32 p=me&~(step-1);
  const u32 off=(DOING_WIDTH?SCALE31_WOFFSET:SCALE31_HOFFSET)+1024;
  #pragma unroll
  for(u32 i=1;i<8;i++) u[i]=rawProduct31(u[i],TFLOAD(&trig[off+(i-1)*WG+p]));
}
#endif
void OVERLOAD fft_RADIX(GF31 *u) {
#if RADIX == 4
  fft4(u);
#elif RADIX == 8
  fft8(u);
#else
#error RADIX
#endif
}

void OVERLOAD chainMul4(GF31 *u, GF31 w) {
  u[1] = cmul(u[1], w);

  GF31 base = csqTrig(w);
  u[2] = cmul(u[2], base);

  base = ccubeTrig(base, w);
  u[3] = cmul(u[3], base);
}

// The powers of w: w^2, w^4, w^6 squared, w^3 cubed, and w^5, w^7 as the pair w^6 * w, w^6 / w (as in the FP64 version)
void OVERLOAD chainMul8(GF31 *u, GF31 w) {
  GF31 w2 = csqTrig(w), w3 = ccubeTrig(w2, w), w4 = csqTrig(w2), w6 = csqTrig(w3), w5, w7;
  cmul_a_by_b_and_conjb(&w7, &w5, w6, w);
  u[1] = cmul(u[1], w);
  u[2] = cmul(u[2], w2);
  u[3] = cmul(u[3], w3);
  u[4] = cmul(u[4], w4);
  u[5] = cmul(u[5], w5);
  u[6] = cmul(u[6], w6);
  u[7] = cmul(u[7], w7);
}

void OVERLOAD chainMul(GF31 *u, GF31 w) {
  // Do a length 4 chain mul
  if (RADIX == 4) chainMul4(u, w);
  // Do a length 8 chain mul
  if (RADIX == 8) chainMul8(u, w);
}

void OVERLOAD tabMul(TrigGF31 trig, GF31 *u, u32 f, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
  u32 p = me & ~(f - 1);

// This code uses chained complex multiplies which could be faster on GPUs with great mul throughput or poor memory bandwidth or caching.

  if (TABMUL_CHAIN31) {
    chainMul(u, TFLOAD(&trig[p]));
    return;
  }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

  if (!TABMUL_CHAIN31) {
#if TABMUL_UNROLL31
    #pragma unroll
#endif
    for (u32 i = 1; i < RADIX; ++i) {
#if SCALE31_SMALL && WG == 64 && RADIX == 8
      if((DOING_WIDTH && (SCALE31_SMALL&1)) || (DOING_HEIGHT && (SCALE31_SMALL&2))) {
        u32 off=DOING_WIDTH?SCALE31_WOFFSET:SCALE31_HOFFSET;
#if (DOING_WIDTH && (GF31_CENTER&1)) || (DOING_HEIGHT && (GF31_CENTER&2))
        u[i]=center31Cmul(u[i],TFLOAD(&trig[off+512+(i-1)*WG+p]));
#else
        u[i]=scale31Cmul(u[i],TFLOAD(&trig[off+(i-1)*WG+p]));
#endif
      } else
#endif
#if AMDGPU
      // The second half of the table holds the twiddles times 2 (genSmallTrigGF31), see cmulScaled
      u[i] = cmulScaled(u[i], TFLOAD(&trig[WG*RADIX + (i-1)*WG + p]));
#else
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*WG + p]));
#endif
    }
    return;
  }
}

// Twiddles for the middle radix-16 step of SIZE=2K, RADIX=8 (performed as 8 * 16 * 16, see fft_common).  Lane me = h * WG/2 + 8q + k
// holds radix-16 output 2i+h of column q in u[i], which gets multiplied by w256^(q*(2i+h)).  Lanes with h=0 skip the mul by w^0.
// The 15 lines of 16 trig values (line j-1 holds w256^(q*j)) are stored after the standard 7 lines of WG trig values.
void OVERLOAD tabMul16(TrigGF31 trig, GF31 *u, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
  trig += 7 * WG;
  u32 q = (me % (WG / 2)) / 8;
  u32 h = me / (WG / 2);
  for (u32 i = 0; i < 8; ++i) {
    if (i == 0 && h == 0) continue;
#if AMDGPU
    u[i] = cmulScaled(u[i], TFLOAD(&trig[WG*RADIX + (2 * i + h - 1) * 16 + q]));
#else
    u[i] = cmul(u[i], TFLOAD(&trig[(2 * i + h - 1) * 16 + q]));
#endif
  }
}

// Tabmul after doing an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4a(TrigGF31 trig, GF31 *u, u32 f, u32 me) {

  if (f == 1) {                      // fft8_4 is performed first
    u32 p = me;

// This code uses chained complex multiplies which could be faster on GPUs with great throughput or poor memory bandwidth or caching.
// Perform two length=4 chain muls.

    if (TABMUL_CHAIN31) {
      GF31 w  = TFLOAD(&trig[p]);
      GF31 w2 = TFLOAD(&trig[WG + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      GF31 base  = csqTrig(w);
      GF31 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

    if (!TABMUL_CHAIN31) {
      for (u32 i = 2; i < RADIX; ++i) {
#if AMDGPU
        u[i] = cmulScaled(u[i], TFLOAD(&trig[WG*RADIX + (i-2)*WG + p]));
#else
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG + p]));
#endif
      }
    }
  }

  else {                      // fft8_4 is performed after an initial fft8

// This code uses chained complex multiplies which could be faster on GPUs with great throughput or poor memory bandwidth or caching.
// Perform two length=4 chain muls.

    u32 p = me / 8;                 // Generate index into condensed trig table that does not have duplicated trig values
    trig += 7 * WG;                 // Skip over the trig values used in the first tabmul
    if (TABMUL_CHAIN31) {
      GF31 w  = TFLOAD(&trig[p]);
      GF31 w2 = TFLOAD(&trig[WG/8 + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      GF31 base  = csqTrig(w);
      GF31 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

    if (!TABMUL_CHAIN31) {
      for (u32 i = 2; i < RADIX; ++i) {
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG/8 + p]));
      }
    }
  }
}

// Later tabmuls after starting with an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4b(TrigGF31 trig, GF31 *u, u32 f, u32 me) {

// This code uses chained complex multiplies which could be faster on GPUs with great throughput or poor memory bandwidth or caching.

  if (TABMUL_CHAIN31) {
    u32 p = me & ~(f - 1);
    GF31 w = TFLOAD(&trig[p]);

    u[1] = cmul(u[1], w);
    GF31 w2 = csqTrig(w);
    u[2] = cmul(u[2], w2);
    GF31 w3 = ccubeTrig(w2, w);
    u[3] = cmul(u[3], w3);
    GF31 base = cmul(w3, w);
    for (int i = 4; i < 8; ++i) {
      u[i] = cmul(u[i], base);
      base = cmul(base, w);
    }
  }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

  if (!TABMUL_CHAIN31) {
    u32 p = (me/4) & ~(f/4 - 1);     // Generate index into condensed trig table that does not have duplicated trig values
    trig += 6 * WG;                  // Skip over the trig values used in tabmul8_4a

#if TABMUL_UNROLL31
    #pragma unroll
#endif
    for (u32 i = 1; i < RADIX; ++i) {
#if AMDGPU
      u[i] = cmulScaled(u[i], TFLOAD(&trig[WG*RADIX + (i-1)*(WG/4) + p]));
#else
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*(WG/4) + p]));
#endif
    }
  }
}


#if CUDA_BACKEND && HAS_PTX>=1200 && WG==64 && RADIX==8 && ((DOING_WIDTH && (EVEN31&1)) || (DOING_HEIGHT && (EVEN31&2)))
#define EVEN31_ON 1
// Work in {0,2,...,2P}, P=2^31-1.  Each word represents half
// its integer value modulo P. A native carry is worth 2 mod 2P.
// No odd 0xffffffff endpoint can arise, so a single repair suffices.
u32 e31A(u32 a,u32 b) {
  u32 c;
  __asm("{.reg .u32 t; add.cc.u32 t,%1,%2; addc.u32 t,t,0; addc.u32 %0,t,0;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
u32 e31S(u32 a,u32 b) {
  u32 c;
  // (-1)+1=0. Splitting the constants this way makes ptxas
  // combine both subtractions of the same borrow in one IADD3.X.
  __asm("{.reg .u32 t; sub.cc.u32 t,%1,%2; subc.u32 t,t,4294967295; subc.u32 %0,t,1;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
void e31B(GF31 *a,GF31 *b) {
  const GF31 x=*a,y=*b;
  *a=U2(e31A(x.x,y.x),e31A(x.y,y.y));
  *b=U2(e31S(x.x,y.x),e31S(x.y,y.y));
}
void e31T(GF31 *a,GF31 *b) {
  const GF31 x=*a,y=*b;
  *a=U2(e31A(x.x,y.x),e31A(x.y,y.y));
  *b=U2(e31S(y.y,x.y),e31S(x.x,y.x));
}
u32 e31R(u32 x) {
#if EVEN31&4
  u32 t;
  __asm("shf.r.clamp.b32 %0,%1,%2,16;":"=r"(t):"r"(x),"r"(x>>1));
  return t&0xfffffffeu;
#else
  return (x<<15)|((x>>16)&0xfffeu);
#endif
}
void e31O(GF31 *a,GF31 *b,int third) {
  const GF31 x=*a,y=*b;
  *a=U2(e31A(x.x,y.x),e31A(x.y,y.y));
  const u32 r=third?e31S(y.x,x.x):e31S(x.x,y.x);
  const u32 i=third?e31S(y.y,x.y):e31S(x.y,y.y);
  const u32 s=e31R(e31A(r,i)),d=e31R(third?e31S(i,r):e31S(r,i));
  *b=third?U2(s,d):U2(d,s);
}
void e31F(GF31 *u) {
  e31B(u,u+4);e31O(u+1,u+5,0);e31T(u+2,u+6);e31O(u+3,u+7,1);
  e31B(u,u+2);e31T(u+1,u+3);
  e31B(u+4,u+6);e31T(u+5,u+7);
  e31B(u,u+1);e31B(u+2,u+3);
  e31B(u+4,u+5);e31B(u+6,u+7);
  SWAP(u[1],u[4]);SWAP(u[3],u[6]);
}
// The odd inputs r and i lie in [-P,P]. The constants c and d are
// congruent to the twiddle, with equal parity and |c|+|d| <= P.
// Therefore the product plus P*2^31 is even, within [P,2^63).
u32 e31D(i32 r,i32 c,i32 i,i32 d) {
  u64 v;
  const u64 bias=(u64)M31<<31;
#if EVEN31&8
  v=(u64)((i64)r*c+(i64)i*d+(i64)bias);
#else
  __asm("{.reg .s64 t; mad.wide.s32 t,%1,%2,%5; mad.wide.s32 %0,%3,%4,t;}"
        :"=l"(v):"r"(r),"r"(c),"r"(i),"r"(d),"l"(bias));
#endif
  return e31A(lo32(v),hi32(v)<<1);
}
GF31 e31M(GF31 z,GF31 w) {
  const i32 x=(i32)(z.x-M31),y=(i32)(z.y-M31),c=(i32)w.x,d=(i32)w.y;
#if EVEN31&16
  return U2(e31D(x,c,-y,d),e31D(x,d,y,c));
#else
  return U2(e31D(x,c,y,-d),e31D(x,d,y,c));
#endif
}
void e31Step(GF31 *u,TrigGF31 trig,u32 step,u32 me) {
  e31F(u);
  if(HOIST==2) OPAQUE(me);
  const u32 p=me&~(step-1);
  const u32 off=(DOING_WIDTH?SCALE31_WOFFSET:SCALE31_HOFFSET)+1536;
#pragma unroll
  for(u32 i=1;i<8;i++) u[i]=e31M(u[i],TFLOAD(&trig[off+(i-1)*WG+p]));
}
#endif

#if QR25
template<int Q> DUAL_FN void qfft8(int2 *u,GF31 *coef,int stage,bool post) {
  qeight<Q>(u);
  // A reduction of the DC output is needed at the second stage and
  // also at the first stage immediately after squaring the packed pair.
#if QR26
  // For q26 the uncentered k=0 path through two stages may overflow.
  if (stage<64) u[0]=shortq<Q>(u[0]);
#else
  if (stage==8 || (stage==1 && post)) u[0]=shortq<Q>(u[0]);
#endif
  if (stage<64) {
#pragma unroll
    for (int i=1; i<8; ++i) u[i]=mul419<Q>(u[i],qpick<Q>(coef[i-1]));
  }
}

#if Q291 && DOING_HEIGHT && HAS_PTX>=1200 && LDSMUL==1 && SHUFL_BYTES>=8 && WG==64 && RADIX==8
#define USE291 1
DUAL_FN u32 shift291(u32 t) {
  return (Q291&2)? t*9 : (t^((t&1)<<3));
}
DUAL_FN u32 second291(u32 t) {
  return (64*(t&7)) ^ (t&56) ^ shift291(t&7);
}
DUAL_FN void stage291(local GF31* lds,GF31* u,u32 t,bool inv,bool second) {
  local GF31* d=(GF31*)LDSptr(lds,2);
  const u32 a=t&7,b=t>>3;
  if (!second && (!inv || (Q291&8))) bar();
#pragma unroll
  for(u32 i=0;i<8;++i) {
    const u32 p0=64*i+(t^shift291(i));
    const u32 p1=64*a+((8*i+b)^shift291(a));
    const u32 p2=second291(t)^i;
    const u32 p3=64*b+((8*i+a)^shift291(b));
    d[inv?(second?p3:p2):(second?p1:p0)]=u[i];
  }
  bar();
#pragma unroll
  for(u32 i=0;i<8;++i) {
    const u32 p0=64*i+(t^shift291(i));
    const u32 p1=64*a+((8*i+b)^shift291(a));
    const u32 p2=second291(t)^i;
    const u32 p3=64*b+((8*i+a)^shift291(b));
    u[i]=d[inv?(second?p0:p3):(second?p2:p1)];
  }
}
DUAL_FN void exchange291(local GF31* lds,GF31* u,u32 t,bool special,bool post) {
  const u32 group=get_local_id(0)>>6;
  const u32 stride=LDS_SHUFL_BYTES(2)/sizeof(GF31);
  const u32 src=stride*group,peer=stride*(special?group:(group^1));
  const u32 r=0u-t-(special?group:1);
  const u32 p=(Q291&4)?4:0;
  if (Q291&8) bar();
#pragma unroll
  for(u32 i=0;i<4;++i) {
    const u32 m=peer+(second291(r)^p^(((r>>6)-i)&3));
    lds[post?m:src+(second291(t)^p^i)]=u[i+4];
  }
  bar();
#pragma unroll
  for(u32 i=0;i<4;++i) {
    const u32 m=peer+(second291(r)^p^(((r>>6)-i)&3));
    u[i+4]=lds[post?src+(second291(t)^p^i):m];
  }
}
#endif
DUAL_FN void qFFT(local GF31* lds,GF31* u,TrigGF31 tr,u32 n,u32 lane,bool post=false,bool forward379=false) {
#pragma unroll
  for (u32 stage=1;stage<=64;stage*=8) {
    GF31 c[7];
    if(stage<64) {
#if HAS_PTX>=1200 && CACHE378
      const u32 key=lane&~(stage-1);
      const bool paired=(CACHE378 & (stage==1 ? 1:2))!=0;
      const bool again=(post || forward379) && ((CACHE378 & (stage==1 ? 8:16))!=0);
      if(paired) {
        const u32 origin=(again ? 3584:3072)+key*2;
#pragma unroll
        for(int i=0;i<3;++i) {
          const uint4 w=*((const uint4*)(&tr[origin+128*i]));
          c[2*i]=U2(w.x,w.y);
          c[2*i+1]=U2(w.z,w.w);
        }
        c[6]=TFLOAD(&tr[origin+384]);
      }else{
#pragma unroll
        for(int i=0;i<7;++i)c[i]=TFLOAD(&tr[(again ? 2560:0)+i*64+key]);
      }
#else
#pragma unroll
      for(int i=0;i<7;++i)c[i]=TFLOAD(&tr[i*64+(lane&~(stage-1))]);
#endif
    }
    int2 x[8];
#pragma unroll
    for(int i=0;i<8;++i){x[i]=qpick<DQ0>(u[i]);}
    qfft8<DQ0>(x,c,stage,post);
#pragma unroll
    for(int i=0;i<8;++i)u[i]=qpack(x[i]);
#if USE291
    if(stage<64)stage291(lds,u,lane,post,stage==8);
#else
    if(stage<64)shufl(lds,u,stage,n,lane);
#endif
  }
}
#endif
void OVERLOAD fft_common(local GF31 *lds, GF31 *u, TrigGF31 trig, u32 numWG, u32 lowMe) {
#if EVEN31_ON
#pragma unroll
  for (u32 i=0;i<8;i++) u[i]=U2(u[i].x<<1,u[i].y<<1);
#pragma unroll
  for(u32 s=1;s<64;s*=8) {
    u32 me=lowMe;
    if (HOIST>=1) OPAQUE(me);
    e31Step(u,trig,s,me);
    shufl(lds,u,s,numWG,me);
  }
  e31F(u);
#pragma unroll
  for (u32 i=0;i<8;i++) u[i]=U2(u[i].x>>1,u[i].y>>1);
#else

// Code for SIZE=256, RADIX=8
#if WG == 32 && RADIX == 8

  fft8_4(u);
  tabMul8_4a(trig, u, 1, lowMe);
  shufl(lds, u, 1, 4, numWG, lowMe);

  fft8(u);
  tabMul8_4b(trig, u, 4, lowMe);
  shufl(lds, u, 4, numWG, lowMe);

  fft8(u);

// Code for SIZE=1024, RADIX=8
#elif WG == 128 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  fft8(u);
  tabMul(trig, u, 1, me);
  shufl(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  fft8(u);
  tabMul(trig, u, 8, me);
  shufl_and_fft2(lds, u, 8, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

// Code for SIZE=2048, RADIX=8, threads=256.  Performed as 8 * 16 * 16 using the same pieces as SIZE=1024 (see above), which
// needs only two shufls.  The first radix-16 step's radix-2 is done in the first shufl_and_fft2, the second's in the second.
#elif WG == 256 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  fft8(u);
  tabMul(trig, u, 1, me);
  shufl_and_fft2(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);
  tabMul16(trig, u, me);
  shufl_and_fft2(lds, u, 16, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

#else

  // UNROLL (UNROLL_W / UNROLL_H) = 1 always unrolls this loop completely, 0 never unrolls it.  The pragmas work for both
  // OpenCL and NVRTC.  (Without them the compiler decides; ROCm kept this loop rolled even with UNROLL = 1.)
#if UNROLL
  #pragma unroll
#else
  #pragma unroll 1
#endif
  for (u32 s = 1; s < WG; s *= RADIX) {
    u32 me = lowMe;
    if (HOIST >= 1) OPAQUE(me);     // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
#if TW_RAW31_ON
    raw8Step31(u,trig,s,me);
#else
    fft_RADIX(u);
    tabMul(trig, u, s, me);
#endif
    shufl(lds, u, s, numWG, me);
  }
  fft_RADIX(u);

#endif

#endif
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

void OVERLOAD fft_RADIX(GF61 *u) {
#if RADIX == 4
  fft4(u);
#elif RADIX == 8
  fft8(u);
#else
#error RADIX
#endif
}

// csqTrig and ccubeTrig need w on the unit circle (norm 1), which holds for every twiddle: its order divides 2^61 = M61 + 1
void OVERLOAD chainMul4(GF61 *u, GF61 w) {
  GF61 w2 = csqTrig(w), w3 = ccubeTrig(w2, w);
  u[1] = cmul(u[1], w);
  u[2] = cmul(u[2], w2);
  u[3] = cmul(u[3], w3);
}

// The powers of w: w^2, w^4, w^6 squared, w^3 cubed, and w^5, w^7 as the pair w^6 * w, w^6 / w (as in the FP64 version)
void OVERLOAD chainMul8(GF61 *u, GF61 w) {
  GF61 w2 = csqTrig(w), w3 = ccubeTrig(w2, w), w4 = csqTrig(w2), w6 = csqTrig(w3), w5, w7;
  cmul_a_by_b_and_conjb(&w7, &w5, w6, w);
  u[1] = cmul(u[1], w);
  u[2] = cmul(u[2], w2);
  u[3] = cmul(u[3], w3);
  u[4] = cmul(u[4], w4);
  u[5] = cmul(u[5], w5);
  u[6] = cmul(u[6], w6);
  u[7] = cmul(u[7], w7);
}

void OVERLOAD chainMul(GF61 *u, GF61 w) {
  // Do a length 4 chain mul
  if (RADIX == 4) chainMul4(u, w);
  // Do a length 8 chain mul
  if (RADIX == 8) chainMul8(u, w);
}

// Read only the nonzero, used coefficient from the immutable scale-eight table.
#if SCALE61_BXLOAD < 0 || SCALE61_BXLOAD > 2
#error SCALE61_BXLOAD must be 0 (vector), 1 (scalar), or 2 (packed scalar)
#endif
u64 scale61LoadBx(TrigGF61 trig,u32 index) {
#if AMDGPU
  return ((constant const u64*)trig)[index];
#else
  global const u64* mem=((global const u64*)trig)+index;
#if HAS_PTX
  u64 value;
#if TFLOAD_TYPE == 5
  __asm("ld.global.nc.b64 %0,[%1];" : "=l"(value) : "l"(mem));
#elif TFLOAD_TYPE == 2
  __asm("ld.global.cg.b64 %0,[%1];" : "=l"(value) : "l"(mem));
#elif TFLOAD_TYPE == 3
  __asm("ld.global.cs.b64 %0,[%1];" : "=l"(value) : "l"(mem));
#elif TFLOAD_TYPE == 4
  __asm("ld.global.lu.b64 %0,[%1];" : "=l"(value) : "l"(mem));
#else
  value=*mem;
#endif
  return value;
#else
  return *mem;
#endif
#endif
}

// cmulScaled by the scaled table parts (genSmallTrigGF61) on AMD.  Not in fft_WIDTH at WIDTH >= 2048:  there carryFused loses occupancy and
// timed slower on an RX 7900 XTX
#define TABMUL_SCALED61 ((AMDGPU && !(DOING_WIDTH && WIDTH >= 2048)) || \
  (HAS_PTX && WG == 64 && RADIX == 8 && ((DOING_WIDTH && (GF61_TW4 & 1)) || (DOING_HEIGHT && (GF61_TW4 & 2)))))


#if WG == 64 && RADIX == 8 && !TABMUL_CHAIN61 && CUDA_BACKEND && HAS_PTX >= 1200 && VECTORPAD61 < 2 && \
    ((DOING_WIDTH && (RADIX8_FOLD61 & 1) && (SCALE61_SMALL & 1)) || \
     (DOING_HEIGHT && (RADIX8_FOLD61 & 2) && (SCALE61_SMALL & 2)))
#define USE_RADIX8_FOLD61 1

// P = 2^61 - 1. With a.x,a.y in [0,P+7] and canonical twiddle coefficients
// b,k, each product divided by eight is < 3P^2. Indeed, for a root of norm
// one, b and k = +/-imag - b (mod P) cannot both exceed P-65536. Otherwise
// (P-b)^2 + (2P-b-k)^2 would lie strictly between 1 and P, yet equal 1 mod P.
// The inputs b,k below are already scaled by eight. Return values below 4P.
GF61 weakTwiddle61(GF61 a, u64 b, GF61 k) {
  const u128 q = scale61Mul(a.x + a.y, b);
  return U2(scale61Fold(scale61Mad(a.y, k.y, q)), scale61Fold(scale61Mad(a.x, k.x, q)));
}

// Rotate a signed difference in (-4P,4P) by 30 bits modulo P.
// The result lies between -2^32 and P+2^32. The one-plane CUDA grid
// supplies a uniform 1 so the shift can issue on the multiply pipe.
u64 rotateDiff61(u64 z, u32 one) {
  u64 low;
  __asm("mad.wide.u32 %0,%1,%2,0;" : "=l"(low) : "r"(lo32(z) & 0x7fffffffu), "r"(one << 30));
  return low + (u64)((i64)z >> 31);
}
GF61 oddTwiddle61(GF61 z, u32 one) {
  const u64 x = rotateDiff61(z.x, one), y = rotateDiff61(z.y, one);
  return U2(y - x, (u64)0 - x - y);
}


#if (PACK322 & 131072) && PAIR429 && DOING_HEIGHT && !(STRIPE290 & 1) && (PACK322 & 112) == 16
#define BIASED_PAIR61 1
// P = 2^61-1. Put x = 8 + fold(z+nP-8) in [8,P+15]. The top
// k = (a>>61)+8 subtracts the same multiples of 2^61 as a>>61
// in a 64-bit word, and also adds the desired offset to the low limb.
u64 biasReal61(u64 a) {
  uint2 r = as_uint2(a);
  __asm("{.reg .u32 k; shr.b32 k,%1,29; add.u32 k,k,8;"
        "add.cc.u32 %0,%0,k; madc.lo.u32 %1,k,3758096384,%1;}" : "+r"(r.x),"+r"(r.y));
  return as_ulong(r);
}
// Move shared offsets before the last butterflies. The even outputs
// before padding lie in [-2P-14,4P+28]. Odd outputs 4,5 lie in
// [-2P-e,4P+e], outputs 6,7 in [-3P-e,3P+e] with e=2^35.
// Hence 3P,3P,4P leave room for the real offset on every branch.
GF61 padPair61(GF61 z,u32 m,bool pre) {
  return U2(z.x+(u64)m*M61-(pre?8:0),z.y+(u64)m*M61);
}
GF61 endPair61(GF61 z,bool pre) {
  if (!pre) return modM61(z);
  return U2(biasReal61(z.x),modM61(z.y));
}
#endif
#if (DOING_WIDTH && (FOLD657&1)) || (DOING_HEIGHT && (FOLD657&2))
#define SD657 1
// |difference| < 4P. The signed top three bits can be added
// as a wide signed product with 1. Range [-4,P+3] is enough
// because the next two add/sub stages are biased or signed.
u64 fold657(u64 x){
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const int t=(int)hi32(x)>>29;
  u64 y;
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(y) : "r"(t),"r"(one),"l"(x&M61));
  return y;
}
GF61 folds657(GF61 x){return U2(fold657(x.x),fold657(x.y));}
#endif
void fft8Fold61(GF61 *u,bool prePair=false) {
  X2q(&u[0], &u[4]);
  X2q(&u[1], &u[5]);
  X2q_mul_t4(&u[2], &u[6]);
  X2q_mul_t4(&u[3], &u[7]);

  // Each sum is below 8P. Fold it once, after the first butterfly.
  for (u32 j = 0; j < 4; ++j) u[j] = modM61(u[j]);
#if BIASED_PAIR61
  u[0]=padPair61(u[0],3,prePair);
  X2q(&u[0], &u[2]);
  X2q_mul_t4(&u[1], &u[3]);
  X2q(&u[0], &u[1]);
  X2q(&u[2], &u[3]);
  for(int i=0;i<4;++i)u[i]=endPair61(u[i],prePair);
#else
  X2q(&u[0], &u[2]);
  X2q_mul_t4(&u[1], &u[3]);
  X2q(&u[0], &u[1]);
  u[0] = modM61(u[0]);
  u[1] = modM61q(u[1], 3);
  X2q_modM61q(&u[2], &u[3], 3);

#endif
  // Differences fit a signed word. Fold two and combine the rotations
  // with the other two. Recenter only the imaginary part of the odd sum.
#if SD657 && !(FOLD657&8)
  u[4]=folds657(u[4]);
  u[6]=folds657(u[6]);
#else
  u[4] = modM61q(u[4], 4);
  u[6] = modM61q(u[6], 4);
#endif
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;" : "=r"(one));
  u[5] = oddTwiddle61(u[5], one);
  u[7] = oddTwiddle61(u[7], one);
#if BIASED_PAIR61
  X2q(&u[4], &u[6]);
  X2q_mul_t4(&u[5], &u[7]);
  u[6]=padPair61(u[6],4,prePair);
  X2q(&u[6],&u[7]);
  u[5].y += 2*M61;
  u[4]=padPair61(u[4],3,prePair);
  X2q(&u[4],&u[5]);
  for(int i=4;i<8;++i)u[i]=endPair61(u[i],prePair);
#else
  X2q(&u[4], &u[6]);
  X2q_mul_t4(&u[5], &u[7]);
  u[5].y += 2*M61;
  X2q(&u[4], &u[5]);
  u[4] = modM61q(u[4], 3);
  u[5] = modM61q(u[5], 3);
  X2q_modM61q(&u[6], &u[7], 4);
#endif
  SWAP(u[1], u[4]);
  SWAP(u[3], u[6]);
}
#endif
#if FINAL790 && (DOING_WIDTH || DOING_HEIGHT) && !USE_RADIX8_FOLD61
#error Paired six-row normalization needs matching radix-8 boundaries
#endif
#if MIDOUT_FOLD61 && DOING_WIDTH && !USE_RADIX8_FOLD61
#error MIDOUT_FOLD61 requires a compatible GF61 width butterfly
#endif

#if USE_RADIX8_FOLD61 && (ALT674 || (DOING_WIDTH && WIDTH621 && (COMPACT389&8)) || (DOING_WIDTH && (DOT367&1)) || (DOING_HEIGHT && (DOT367&2)))
#if !ALT674 || (DOING_HEIGHT && (DOT367&2))
#define BOTH367 1
#endif
u64 mad367(int a,int b,u64 c) {
#if DOT367&16
  return (u64)((i64)a*b)+c;
#else
  u64 r;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(r):"r"(a),"r"(b),"l"(c));
  return r;
#endif
}
GF61 dp367(int a,int h, u64 b, GF61 q) {
  const int s2=(int)lo32(b), t=(int)hi32(b);
#if DOT367&4
  const u64 d=mad367(a,s2>>1,mad367(h,t,q.x));
  const u64 c=mad367(a,t,mad367(h,s2,q.y));
#else
  const u64 d=mad367(h,t,mad367(a,s2>>1,q.x));
  const u64 c=mad367(h,s2,mad367(a,t,q.y));
#endif
  return U2(d,c);
}

// Compute in Z/(2^64) until the butterfly. Let the term before the
// two mad.wide instructions be P+D. The cross term C has |C|<3P.
// Its 2^30 multiple reduces to 2*hi_s32(C) + 2^30*lo_u32(C) mod P.
// For both coordinates of the two roots stored 32 columns apart,
// |D1 +/- D2| < 2P-2^35. Thus the butterfly sums are in [0,8P)
// and the differences are in (-4P,4P), as required by fft8Fold61.
u64 end367(GF61 z,u32 one) {
#if DOT367&32
  return z.x+2*(u64)((i64)z.y>>32)+((u64)lo32(z.y)<<30);
#else
  u64 v;
#if DOT367&8
  __asm("mad.wide.u32 %0,%1,%2,%3;" : "=l"(v) : "r"(lo32(z.y)),"r"(one<<30),"l"(z.x));
  return mad367(hi32(z.y),one+one,v);
#else
  const u64 p=mad367(hi32(z.y),one+one,z.x);
  __asm("mad.wide.u32 %0,%1,%2,%3;" : "=l"(v) : "r"(lo32(z.y)),"r"(one<<30),"l"(p));
  return v;
#endif
#endif
}
GF61 cm367(GF61 x,u64 c, GF61 k) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const int a=lo32(x.x)&0x7fffffff, h=x.x>>31, b=lo32(x.y)&0x7fffffff, j=x.y>>31;
  const GF61 m=dp367(a-b,h-j,c,U2(M61,(u64)0));
  return U2(end367(dp367(a,h,k.x,m),one),end367(dp367(b,j,k.y,m),one));
}
#if DOING_HEIGHT && (PACK322&512) || (DOING_WIDTH && (RAW408&1))
#define ACTIVE401 1
#endif
#if ACTIVE401 || (DOING_WIDTH && WIDTH621)
// In the split x=lo+2^31*hi we use 2^31*z in place of z. This
// permits signed, unnormalized outputs. Extract lo from bits 30..60,
// and hi from bits 0..29 plus the signed quotient by 2^61.
// -4 <= hi <= 2^30+2. Pair bounds allow 2^35 for corrections.
GF61 cm401(GF61 x,u64 c,GF61 k) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const int a=(x.x>>30)&0x7fffffff,b=(x.y>>30)&0x7fffffff;
  const int h=(int)(lo32(x.x)&0x3fffffffu)+((int)hi32(x.x)>>29);
  const int j=(int)(lo32(x.y)&0x3fffffffu)+((int)hi32(x.y)>>29);
  const GF61 m=dp367(a-b,h-j,c,U2(M61,(u64)0));
  return U2(end367(dp367(a,h,k.x,m),one),end367(dp367(b,j,k.y,m),one));
}

#if T411 || (WIDTH621&32)
// The two wide coefficient loads contain (2s0,t0), (2s1,t1),
// (2u,v), (s0,s1), the same limbs as in dp367.
GF61 extra411(int a,int h,u64 b,int s,GF61 q) {
  const int s2=(int)lo32(b), t=(int)hi32(b);
#if DOT367&4
  const u64 d=mad367(a,s,mad367(h,t,q.x));
  const u64 c=mad367(a,t,mad367(h,s2,q.y));
#else
  const u64 d=mad367(h,t,mad367(a,s,q.x));
  const u64 c=mad367(h,s2,mad367(a,t,q.y));
#endif
  return U2(d,c);
}
GF61 cm411(GF61 x,GF61 k,GF61 b) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const int a=(x.x>>30)&0x7fffffff,c=(x.y>>30)&0x7fffffff;
  const int h=(int)(lo32(x.x)&0x3fffffffu)+((int)hi32(x.x)>>29);
  const int j=(int)(lo32(x.y)&0x3fffffffu)+((int)hi32(x.y)>>29);
  const GF61 m=dp367(a-c,h-j,b.x,U2(M61,(u64)0));
  return U2(end367(extra411(a,h,k.x,(int)lo32(b.y),m),one),
            end367(extra411(c,j,k.y,(int)hi32(b.y),m),one));
}
#endif
#endif
#endif

// Outside the compact path only the last width radix can leave its
// outputs signed. Match the fast paired carry's precision and task gates.
#if R9_CARRY && USE_RADIX8_FOLD61 && DOING_WIDTH && !MUL3 && !LL && CARRY_PHASE9 && \
    CARRY_FAST2 && FFT_TYPE==FFT3261 && (EXP/(NWORDS/100))>(MAXBPW-110) && \
    !SIGNED443 && (EXP/NWORDS==33 || EXP/NWORDS==34)
#define R9_SIGNED 1
#endif
#if ACTIVE401 || R9_SIGNED || (DOING_WIDTH && WIDTH621)
void fft8Raw401(GF61 *u,bool last=false) {
  X2q(&u[0], &u[4]);
  X2q(&u[1], &u[5]);
  X2q_mul_t4(&u[2], &u[6]);
  X2q_mul_t4(&u[3], &u[7]);
  for (u32 j=0; j<4; ++j)u[j]=modM61(u[j]);
  X2q(&u[0], &u[2]);
  X2q_mul_t4(&u[1], &u[3]);
  X2q(&u[0], &u[1]);
  X2q(&u[2], &u[3]);
#if SIGNED443 || R9_SIGNED || (WIDTH621&1) || CARRY646
  // The DC sum lies in [0,4P+28]. All signed final components
  // are bounded in magnitude by 3P+2^36 < 2^63.
  if(last)u[0]=u[0]-U2(2*M61,2*M61);
  else
#endif
  u[0]=modM61(u[0]);
#if SD657 && !(FOLD657&4)
  u[4]=folds657(u[4]);
  u[6]=folds657(u[6]);
#else
  u[4]=modM61q(u[4],4);
  u[6]=modM61q(u[6],4);
#endif
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  u[5]=oddTwiddle61(u[5],one);
  u[7]=oddTwiddle61(u[7],one);
  X2q(&u[4], &u[6]);
  X2q_mul_t4(&u[5], &u[7]);
  // Each of the even branches is between -P-7 and P+14.
  // Odd rotations are in [-2P-2^34,2P+2^34] after recentering.
  // All seven non-DC values then fit signed 64-bit components.
  u[4]=u[4]-U2(M61,M61);
  u[5].y+=2*M61;
  X2q(&u[4], &u[5]);
  X2q(&u[6], &u[7]);
  SWAP(u[1],u[4]);
  SWAP(u[3],u[6]);
}
#endif
#ifndef RELOAD_MASK61
#define RELOAD_MASK61 0
#endif
void tabMulStage61(TrigGF61 trig, GF61 *u, u32 f, u32 me, bool returning) {
#if ACTIVE401
  const GF61 z=u[0];
  u[0]=z+z;
#endif
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
  u32 p = me & ~(f - 1);
#if TRIG663 && DOING_HEIGHT && PFA==9 && PACK322==17 && HAS_PTX>=1200
  u32 p664=p;
  if((TRIG663&128) && returning && (TRIG663&(f==1?1:2))){
#if TRIG663&32
    // A single shared alternate base address for a stage. No
    // per-twiddle index expression or extra grid coordinate needed.
    __asm volatile("" : "+l"(trig));
#else
    OPAQUE(p664);
#endif
  }
#endif


// This code uses chained complex multiplies which could be faster on GPUs with great mul throughput or poor memory bandwidth or caching.

  if (TABMUL_CHAIN61) {
    chainMul(u, TFLOAD(&trig[p]));
    return;
  }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

  if (!TABMUL_CHAIN61) {
    for (u32 i = 1; i < RADIX; ++i) {
#if SCALE61_SMALL && WG == 64 && RADIX == 8
      if ((DOING_WIDTH && (SCALE61_SMALL&1)) || (DOING_HEIGHT && (SCALE61_SMALL&2))) {
        u32 k=(i-1)*WG+p,off=DOING_WIDTH?SCALE61_WOFFSET:SCALE61_HOFFSET;
#if BOTH367
#if ACTIVE401
        const u32 j=k;
#if T411 && ((T411&48) || RELOAD_MASK61)
        // The compact and wide blocks hold identical signed roots.
        // On the return pass use the other copy for the selected rows
        // to avoid keeping their limbs live across the paired square.
        // Bits 0..6 select stride 8, bits 7..13 select stride 1.
        const u32 flip=returning ? (RELOAD_MASK61>>((f==8?0:7)+(i-1)))&1 : 0;
        const u32 compact=((T411&16) && f==1)||((T411&32) && f==8);
        if(compact^flip){
          const GF61 t=TFLOAD(&trig[off+1792+j]);
          u[i]=cm401(u[i],scale61LoadBx(trig+off+2240,j),t);
        }else
#endif
        {
#if T411
#if CUDA_BACKEND && HAS_PTX>=1200 && __CUDACC_VER_MAJOR__>=13 && WG==64 && RADIX==8 && TFLOAD_TYPE==5 && WIDTH==512 && SMALL_HEIGHT==512 && NW==8 && NH==8 && (FFT_TYPE==2 || FFT_TYPE==4) && (MIDDLE==6 || MIDDLE==7 || MIDDLE==9) && VEC_TRIG61>0 && VEC_TRIG61<=15 && ((DOING_WIDTH && (VEC_TRIG61&3)) || (DOING_HEIGHT && (VEC_TRIG61&12)))
        // Each adjacent pair contains all four 64-bit limbs for cm411.
        // The original offsets are in double and GF61 units respectively.
        constexpr unsigned phases=(VEC_TRIG61>>(DOING_WIDTH?0:2))&3;
        if ((f==1 && (phases&1)) || (f==8 && (phases&2))) {
          GF61 t,b;
          __asm("ld.global.nc.v4.u64 {%0,%1,%2,%3}, [%4];" :
            "=l"(t.x),"=l"(t.y),"=l"(b.x),"=l"(b.y) : "l"(trig+off+2464+2*j));
          u[i]=cm411(u[i],t,b);
        } else
#endif
        {
          const GF61 t=TFLOAD(&trig[off+2464+2*j]),b=TFLOAD(&trig[off+2464+2*j+1]);
          u[i]=cm411(u[i],t,b);
        }
#else
        const GF61 t=TFLOAD(&trig[off+1792+j]);
        u[i]=cm401(u[i],scale61LoadBx(trig+off+2240,j),t);
#endif
        }
#else
        const GF61 t=TFLOAD(&trig[off+1120+k]);
        u[i]=cm367(u[i],scale61LoadBx(trig+off+1568,k),t);
#endif
#else
#if TRIG663 && DOING_HEIGHT && PFA==9 && PACK322==17 && HAS_PTX>=1200
        // With a 1-D grid the index delta is zero. Cause selected
        // inverse-side roots to be loaded after the paired square.
        const bool mark=returning && (TRIG663&(f==1?1:2)) && !((TRIG663&4)&&!(i&1));
        u32 z=0;
#if TRIG663&128
        const u32 other=mark?(i-1)*WG+p664:k;
        GF61 pre=TFLOAD(&trig[off+((TRIG663&8)?k:other)]),b4;
        if(!(TRIG663&16))k=other;
#else
        if(mark) {
#if TRIG663&32
          __asm volatile("mov.u32 %0, %%ctaid.z;":"=r"(z));
#else
          OPAQUE(z);
#endif
        }
        GF61 pre=TFLOAD(&trig[off+k+((TRIG663&8)?0:z)]),b4;
        if(!(TRIG663&16))k+=z;
#endif
#else
        GF61 pre=TFLOAD(&trig[off+k]),b4;
#endif
#if SCALE61_BXLOAD == 1
        b4=U2(scale61LoadBx(trig+off+7*64+k,0),(u64)0);
#elif SCALE61_BXLOAD == 2
        b4=U2(scale61LoadBx(trig+off+2*7*64,k),(u64)0);
#else
        b4=TFLOAD(&trig[off+7*64+k]);
#endif
#if USE_RADIX8_FOLD61
        u[i] = weakTwiddle61(u[i], b4.x, pre);
#else
        u[i]=scale61Cmul(u[i],b4,pre);
#endif
#endif
      } else
#endif
#if TABMUL_SCALED61
      // The table's second and third parts hold each twiddle's scaled Karatsuba terms and scaled b.x (genSmallTrigGF61), see cmulScaled
      u[i] = cmulScaled(u[i], TFLOAD(&trig[2*WG*RADIX + (i-1)*WG + p]), TFLOAD(&trig[WG*RADIX + (i-1)*WG + p]));
#else
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*WG + p]));
#endif
    }
    return;
  }
}
#if DOING_WIDTH && WIDTH621
#if COMPACT389&8
#if !USE_RADIX8_FOLD61 || !BOTH367 || ACTIVE401 || !R9_SIGNED || (WIDTH621&1)
#error Radix-9 width configuration inconsistent
#endif
#elif !USE_RADIX8_FOLD61 || !BOTH367 || ACTIVE401 || !QR25 || QR26 || !PACKED25 || COMPACT388 || MUL3 || LL
#error Unexpected private radix-6 width
#endif
void tab621(TrigGF61 t,GF61 *u,u32 f,u32 me) {
  u[0]=u[0]+u[0];
  const u32 p=me&~(f-1);
#pragma unroll
  for(u32 i=1;i<8;++i) {
    const u32 j=(i-1)*64+p;
    const u32 off=SCALE61_WOFFSET;
#if WIDTH621&32
    const GF61 k=TFLOAD(&t[off+2464+2*j]),b=TFLOAD(&t[off+2464+2*j+1]);
    u[i]=cm411(u[i],k,b);
#else
    const GF61 k=TFLOAD(&t[off+1792+j]);
    u[i]=cm401(u[i],scale61LoadBx(t+off+2240,j),k);
#endif
  }
}
#endif
void OVERLOAD tabMul(TrigGF61 trig, GF61 *u, u32 f, u32 me) {
  tabMulStage61(trig,u,f,me,false);
}

// Twiddles for the middle radix-16 step of SIZE=2K, RADIX=8 (performed as 8 * 16 * 16, see fft_common).  Lane me = h * WG/2 + 8q + k
// holds radix-16 output 2i+h of column q in u[i], which gets multiplied by w256^(q*(2i+h)).  Lanes with h=0 skip the mul by w^0.
// The 15 lines of 16 trig values (line j-1 holds w256^(q*j)) are stored after the standard 7 lines of WG trig values.
void OVERLOAD tabMul16(TrigGF61 trig, GF61 *u, u32 me) {
  if (HOIST == 2) OPAQUE(me);       // Twiddle loads not issued before the butterflies preceding this call (see HOIST_W/H)
  trig += 7 * WG;
  u32 q = (me % (WG / 2)) / 8;
  u32 h = me / (WG / 2);
  for (u32 i = 0; i < 8; ++i) {
    if (i == 0 && h == 0) continue;
#if TABMUL_SCALED61
    u[i] = cmulScaled(u[i], TFLOAD(&trig[2*WG*RADIX + (2 * i + h - 1) * 16 + q]), TFLOAD(&trig[WG*RADIX + (2 * i + h - 1) * 16 + q]));
#else
    u[i] = cmul(u[i], TFLOAD(&trig[(2 * i + h - 1) * 16 + q]));
#endif
  }
}

// Tabmul after doing an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4a(TrigGF61 trig, GF61 *u, u32 f, u32 me) {

  if (f == 1) {                      // fft8_4 is performed first
    u32 p = me;

// This code uses chained complex multiplies which could be faster on GPUs with great throughput or poor memory bandwidth or caching.
// Perform two length=4 chain muls.

    if (TABMUL_CHAIN61) {
      GF61 w  = TFLOAD(&trig[p]);
      GF61 w2 = TFLOAD(&trig[WG + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      GF61 base  = csqTrig(w);
      GF61 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

    if (!TABMUL_CHAIN61) {
      for (u32 i = 2; i < RADIX; ++i) {
#if TABMUL_SCALED61
        u[i] = cmulScaled(u[i], TFLOAD(&trig[2*WG*RADIX + (i-2)*WG + p]), TFLOAD(&trig[WG*RADIX + (i-2)*WG + p]));
#else
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG + p]));
#endif
      }
    }
  }

  else {                      // fft8_4 is performed after an initial fft8

// This code uses chained complex multiplies which could be faster on GPUs with great throughput or poor memory bandwidth or caching.
// Perform two length=4 chain muls.

    u32 p = me / 8;                 // Generate index into condensed trig table that does not have duplicated trig values
    trig += 7 * WG;                 // Skip over the trig values used in the first tabmul
    if (TABMUL_CHAIN61) {
      GF61 w  = TFLOAD(&trig[p]);
      GF61 w2 = TFLOAD(&trig[WG/8 + p]);
      u[2] = cmul(u[2], w);
      u[3] = cmul(u[3], w2);
      GF61 base  = csqTrig(w);
      GF61 base2 = csqTrig(w2);
      u[4] = cmul(u[4], base);
      u[5] = cmul(u[5], base2);
      base  = ccubeTrig(base, w);
      base2 = ccubeTrig(base2, w2);
      u[6] = cmul(u[6], base);
      u[7] = cmul(u[7], base2);
    }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

    if (!TABMUL_CHAIN61) {
      for (u32 i = 2; i < RADIX; ++i) {
        u[i] = cmul(u[i], TFLOAD(&trig[(i-2)*WG/8 + p]));
      }
    }
  }
}

// Later tabmuls after starting with an fft4 when RADIX=8.  See the SIZE=256 code for example memory and trig layout.
void OVERLOAD tabMul8_4b(TrigGF61 trig, GF61 *u, u32 f, u32 me) {

// This code uses chained complex multiplies which could be faster on GPUs with great throughput or poor memory bandwidth or caching.

  if (TABMUL_CHAIN61) {
    u32 p = me & ~(f - 1);
    GF61 w = TFLOAD(&trig[p]);

    u[1] = cmul(u[1], w);
    GF61 w2 = csqTrig(w);
    u[2] = cmul(u[2], w2);
    GF61 w3 = ccubeTrig(w2, w);
    u[3] = cmul(u[3], w3);
    GF61 base = cmul(w3, w);
    for (int i = 4; i < 8; ++i) {
      u[i] = cmul(u[i], base);
      base = cmul(base, w);
    }
  }

// Use memory accesses (probably cached) to reduce complex muls.  Beneficial when memory bandwidth is not the bottleneck.

  if (!TABMUL_CHAIN61) {
    u32 p = (me/4) & ~(f/4 - 1);     // Generate index into condensed trig table that does not have duplicated trig values
    trig += 6 * WG;                  // Skip over the trig values used in tabmul8_4a

    for (u32 i = 1; i < RADIX; ++i) {
#if TABMUL_SCALED61
      u[i] = cmulScaled(u[i], TFLOAD(&trig[2*WG*RADIX + (i-1)*(WG/4) + p]), TFLOAD(&trig[WG*RADIX + (i-1)*(WG/4) + p]));
#else
      u[i] = cmul(u[i], TFLOAD(&trig[(i-1)*(WG/4) + p]));
#endif
    }
  }
}


#if VECTORPAD61 >= 2 && NTT_GF61 && !NTT_GF31 && !FFT_FP32 && !FFT_FP64 && WG == 64 && RADIX == 8 && LDSMUL == 1 && LDSPAD && SHUFL_BYTES == 16 && DOING_HEIGHT
void vectorpad_f1(local GF61* sm,GF61* u,u32 numWG,u32 t) {
 local GF61* lds=LDSptr(sm,numWG);u32 a=t&7,b=t>>3;
 LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)lds[a+8*b+65*i]=u[i];
 LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)u[i]=lds[65*a+b+8*i];
}
void vectorpad_f8(local GF61* sm,GF61* u,u32 numWG,u32 t) {
 local GF61* lds=LDSptr(sm,numWG);u32 a=t&7,b=t>>3;
 if(VECTORPAD61==2)LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)lds[65*a+b+8*i]=u[i];
 LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)u[i]=lds[65*a+8*b+i];
}
void vectorpad_r8(local GF61* sm,GF61* u,u32 numWG,u32 t,bool skipEntry) {
 local GF61* lds=LDSptr(sm,numWG);u32 a=t&7,b=t>>3;
 if(!skipEntry)LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)lds[65*a+8*b+i]=u[i];
 LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)u[i]=lds[65*a+b+8*i];
}
void vectorpad_r1(local GF61* sm,GF61* u,u32 numWG,u32 t) {
 local GF61* lds=LDSptr(sm,numWG);u32 a=t&7,b=t>>3;
 if(VECTORPAD61==2)LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)lds[65*a+b+8*i]=u[i];
 LDSbar(numWG);
 #pragma unroll
 for(u32 i=0;i<8;++i)u[i]=lds[a+8*b+65*i];
}

#ifndef VECTOR_EXCHANGE61
#define VECTOR_EXCHANGE61 0
#endif
// Both ordinary and self-paired upper-half exchanges are involutions.
// The two directions reuse the preceding reader's own locations.
void vectorpad_exchange(local GF61* sm,GF61* u,u32 t,bool special,bool back) {
 u32 group=get_local_id(0)/64,a=t&7,b=t>>3;
 local GF61* own=sm+519*group;
 local GF61* peer=sm+519*(special?group:(group^1));
 u32 d=65*a+8*b,off=special?(group&1):1;
 if(VECTOR_EXCHANGE61==14 || (back && VECTOR_EXCHANGE61==11))bar();
 #pragma unroll
 for(u32 i=0;i<4;++i){
  u32 q=(256-64*i-t-off)&255,p=65*(q&7)+8*((q&63)>>3)+(q>>6)+4;
  if(back)peer[p]=u[i+4];else own[d+i+4]=u[i+4];
 }
 bar();
 #pragma unroll
 for(u32 i=0;i<4;++i){
  u32 q=(256-64*i-t-off)&255,p=65*(q&7)+8*((q&63)>>3)+(q>>6)+4;
  u[i+4]=back?own[d+i+4]:peer[p];
 }
}
void vectorpad_reverse_after_exchange(local GF61* sm,GF61* u,TrigGF61 tw,u32 n,u32 t) {
 fft8(u);vectorpad_r8(sm,u,n,t,VECTOR_EXCHANGE61==13);tabMul(tw,u,8,t);fft8(u);
 vectorpad_r1(sm,u,n,t);tabMul(tw,u,1,t);fft8(u);
}
// F is symmetric. These are the forward factorization and its transpose.
// No phase or coefficient change is introduced, including self-paired rows.
void vectorpad_forward(local GF61* sm,GF61* u,TrigGF61 tw,u32 n,u32 t) {
 fft8(u);tabMul(tw,u,1,t);vectorpad_f1(sm,u,n,t);
 fft8(u);tabMul(tw,u,8,t);vectorpad_f8(sm,u,n,t);fft8(u);
}
void vectorpad_reverse(local GF61* sm,GF61* u,TrigGF61 tw,u32 n,u32 t) {
 fft8(u);vectorpad_r8(sm,u,n,t,false);tabMul(tw,u,8,t);fft8(u);
 vectorpad_r1(sm,u,n,t);tabMul(tw,u,1,t);fft8(u);
}
#endif


#if USE_RADIX8_FOLD61 && DOING_HEIGHT && SHUFL_BYTES == 16 && LDSPAD && LDSMUL == 1 && (STRIPE290&1)
#define HAS_R290 1
#if (STRIPE290 & 16) && PACK322==17 && !ACTIVE401 && PFA==9 && WIDTH==512 && \
    SMALL_HEIGHT==512 && FFT_TYPE==FFT3261 && HAS_PTX>=1200
#define STRIPE_PACK61 1
#endif
// h290. Preserve the order of arithmetic in both transforms. Change the four
// shared-memory permutations so stores use only locations last read by their lane.
void height290(local GF61 *lds,GF61 *u,TrigGF61 tw,u32 n,bool inv) {
  const u32 a=n&7,b=n>>3;
  local GF61 *d=LDSptr(lds,2);
#if STRIPE_PACK61
  // The packed pair may pass a noncanonical residue to the inverse.
  // Fold the sums immediately after the first butterfly, before multiplying.
#if HEIGHT788
  // Both inputs are in [0,4P), so start by folding the pair sums.
  fft8Fold61(u);
#else
  if (inv) fft8Fold61(u); else fft8(u);
#endif
  tabMulStage61(tw,u,1,n,inv);
#else
  fft8(u);
  tabMul(tw,u,1,n);
#endif
#if STRIPE_PACK61 && (TRIG663&64)
  if (inv && (STRIPE290&8)) bar();
#else
  if (!inv || (STRIPE290&8)) bar();
#endif
#pragma unroll
  for(u32 i=0;i<8;++i) d[inv?(65*a+8*b+i):(65*i+n)]=u[i];
  bar();
#pragma unroll
  for(u32 i=0;i<8;++i) u[i]=d[inv?(65*b+8*i+a):(65*a+8*i+b)];
  fft8Fold61(u);
#if STRIPE_PACK61 && (TRIG663&2)
  tabMulStage61(tw,u,8,n,inv);
#else
  tabMul(tw,u,8,n);
#endif
#pragma unroll
  for(u32 i=0;i<8;++i) d[inv?(65*b+8*i+a):(65*a+8*i+b)]=u[i];
  bar();
#pragma unroll
  for(u32 i=0;i<8;++i) u[i]=d[inv?(65*i+n):(65*a+8*b+i)];
  fft8Fold61(u);
}
void exchange290(local GF61 *lds,GF61 *u,u32 t,bool special,bool post){
  const u32 group=get_local_id(0)>>6;
  const u32 stride=LDS_SHUFL_BYTES(2)/sizeof(GF61);
  const u32 src=stride*group + 65*(t&7)+(t&56);
  const u32 peer=stride*(special?group:(group^1));
  const u32 r=t+(special?group:1);
  const u32 dst=peer+65*((0u-r)&7)+((0u-r)&56);
#if STRIPE290 & 2
  const u32 p=4;
#else
  const u32 p=0;
#endif
  if(STRIPE290&4)bar();
#pragma unroll
  for(u32 i=0;i<4;++i) {
    const u32 m=dst+p+(((0u-r-64*i)>>6)&3);
    lds[post?m:src+p+i]=u[i+4];
  }
  bar();
#pragma unroll
  for(u32 i=0;i<4;++i) {
    const u32 m=dst+p+(((0u-r-64*i)>>6)&3);
    u[i+4]=lds[post?src+p+i:m];
  }
}
#endif
void OVERLOAD fft_common(local GF61 *lds, GF61 *u, TrigGF61 trig, u32 numWG, u32 lowMe
#if (CARRY646&3) && DOING_WIDTH
, bool inverse662
#endif
) {

// Code for SIZE=256, RADIX=8
#if USE_RADIX8_FOLD61
  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
#if DOING_WIDTH && (WIDTH621&2)
  fft8Raw401(u);
  tab621(trig,u,1,me);
#else
#if ACTIVE401
  fft8Raw401(u);
#elif FINAL790 && ((DOING_WIDTH && WIDTH621==53) || (DOING_HEIGHT && PACK322==17))
  fft8Fold61(u);
#elif MIDOUT_FOLD61 && DOING_WIDTH
  fft8Fold61(u);
#else
  fft8(u);
#endif
  tabMul(trig, u, 1, me);
#endif
  shufl(lds, u, 1, numWG, me);
  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
#if DOING_WIDTH && (WIDTH621&4)
  fft8Raw401(u);
  tab621(trig,u,8,me);
#else
#if ACTIVE401
  fft8Raw401(u);
#else
  fft8Fold61(u);
#endif
  tabMul(trig, u, 8, me);
#endif
  shufl(lds, u, 8, numWG, me);
#if (CARRY646&3) && DOING_WIDTH
#if !ACTIVE401 || !RAW408 || !COMPACT390 || !H7_CRT || H7_CARRY<2 || MUL3 || LL || (FASTBITS&4)
#error Invalid raw CRT carry
#endif
  // Only the inverse width hands raw representatives to CRT.
  // The forward width feeds a normal public field buffer.
  if(inverse662)fft8Raw401(u,true);
  else fft8Fold61(u);
#elif R9_SIGNED || (DOING_WIDTH && (WIDTH621&1))
  fft8Raw401(u,true);
#elif SIGNED443 && DOING_WIDTH
#if !ACTIVE401 || !RAW408 || !((QR25 && COMPACT388) || COMPACT389)
#error Signed last stage must feed a compact carry directly
#endif
  fft8Raw401(u,true);
#elif BIASED_PAIR61
  fft8Fold61(u,true);
#else
  fft8Fold61(u);
#endif
#elif WG == 32 && RADIX == 8

  fft8_4(u);
  tabMul8_4a(trig, u, 1, lowMe);
  shufl(lds, u, 1, 4, numWG, lowMe);

  fft8(u);
  tabMul8_4b(trig, u, 4, lowMe);
  shufl(lds, u, 4, numWG, lowMe);

  fft8(u);

// Code for SIZE=1024, RADIX=8
#elif WG == 128 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  fft8(u);
  tabMul(trig, u, 1, me);
  shufl(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  fft8(u);
  tabMul(trig, u, 8, me);
  shufl_and_fft2(lds, u, 8, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

// Code for SIZE=2048, RADIX=8, threads=256.  Performed as 8 * 16 * 16 using the same pieces as SIZE=1024 (see above), which
// needs only two shufls.  The first radix-16 step's radix-2 is done in the first shufl_and_fft2, the second's in the second.
#elif WG == 256 && RADIX == 8

  u32 me = lowMe;
  if (HOIST >= 1) OPAQUE(me);       // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
  fft8(u);
  tabMul(trig, u, 1, me);
  shufl_and_fft2(lds, u, 1, numWG, me);

  me = lowMe;
  if (HOIST >= 1) OPAQUE(me);
  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);
  tabMul16(trig, u, me);
  shufl_and_fft2(lds, u, 16, numWG, me);

  if (lowMe < WG / 2) fft8_16a(u); else fft8_16b(u);

#else

  // UNROLL (UNROLL_W / UNROLL_H) = 1 always unrolls this loop completely, 0 never unrolls it.  The pragmas work for both
  // OpenCL and NVRTC.  (Without them the compiler decides; ROCm kept this loop rolled even with UNROLL = 1.)
#if UNROLL
  #pragma unroll
#else
  #pragma unroll 1
#endif
  for (u32 s = 1; s < WG; s *= RADIX) {
    u32 me = lowMe;
    if (HOIST >= 1) OPAQUE(me);     // This step's LDS addresses and twiddle loads are not computed before the step starts (see HOIST_W/H)
    fft_RADIX(u);
    tabMul(trig, u, s, me);
    shufl(lds, u, s, numWG, me);
  }
  fft_RADIX(u);

#endif

}

#endif
