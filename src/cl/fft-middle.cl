// Copyright (C) Mihai Preda

#include "math.cl"
#include "trig.cl"

#if MIDDLE == 3
#include "fft3.cl"
#elif MIDDLE == 4
#include "fft4.cl"
#elif MIDDLE == 5
#include "fft5.cl"
#elif MIDDLE == 6
#include "fft6.cl"
#elif MIDDLE == 7
#include "fft7.cl"
#elif MIDDLE == 8
#include "fft8.cl"
#elif MIDDLE == 9
#include "fft9.cl"
#elif MIDDLE == 10
#include "fft10.cl"
#elif MIDDLE == 11
#include "fft11.cl"
#elif MIDDLE == 12
#include "fft12.cl"
#include "fft4.cl"           // PFA uses the GF fft4 (fft12.cl only includes it for FP64)
#elif MIDDLE == 13
#include "fft13.cl"
#elif MIDDLE == 14
#include "fft14.cl"
#elif MIDDLE == 15
#include "fft15.cl"
#elif MIDDLE == 16
#include "fft16.cl"
#elif MIDDLE == 17
#include "fft17.cl"
#elif MIDDLE == 19
#include "fft19.cl"
#elif MIDDLE == 21
#include "fft21.cl"
#elif MIDDLE == 25
#include "fft25.cl"
#elif MIDDLE == 33
#include "fft33.cl"
#endif

#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && FFT_VARIANT_M == 0
#define MM_CHAIN 0
#define MM2_CHAIN 0
#endif

#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && (FFT_VARIANT_M == 1 || FFT_VARIANT_M == 3)     // 3 is PFA, which uses neither
#define MM_CHAIN 1
#define MM2_CHAIN 2
#endif

// Middle variant 2 reads the FP64 twiddles from tables (no FP32 version: there it is variant 1)
#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && FFT_VARIANT_M == 2
#if FFT_FP64
#define MM_CHAIN 2
#define MM2_CHAIN 3
#else
#define MM_CHAIN 1
#define MM2_CHAIN 2
#endif
#endif

// Apply the twiddles needed after fft_MIDDLE and before fft_HEIGHT in forward FFT.
// Also used after fft_HEIGHT and before fft_MIDDLE in inverse FFT.

#define WADD(i, w) u[i] = cmul(u[i], w)
#define WSUB(i, w) u[i] = cmul_by_conjugate(u[i], w)
#define WADDF(i, w) u[i] = cmulFancy(u[i], w)
#define WSUBF(i, w) u[i] = cmulFancy(u[i], conjugate(w))

// The LDS write (p1idx) and read (p2idx) element indices of this thread for middleShuffle's partial transpose: the plain transpose
// writes at (me % blockSize) * (workgroupSize / blockSize) + me / blockSize, which conflicts badly at the default IN_SIZEX/OUT_SIZEX.
// The "diagonal" address outer*BIG + (inner + k*outer) % BIG, where BIG/ROWS are blockSize and workgroupSize/blockSize in whichever
// order is larger, "outer" is whichever of row/col has the smaller range, and k is 1 (square) or 2 (2:1 ratio), moves the same values
// without bank conflicts, for 4-byte as well as whole 8-byte elements (verified by simulation).  Other ratios fall back to the plain
// transpose.
void middleShuffleIdx(u32 workgroupSize, u32 blockSize, u32 *p1idx, u32 *p2idx) {
  u32 me = get_local_id(0);
  u32 ROWS = workgroupSize / blockSize;
  u32 row = me / blockSize, col = me % blockSize;
  u32 row_w = me % ROWS, col_w = me / ROWS;
  if (blockSize == 2 * ROWS) {
    *p1idx = row * blockSize + (col + 2 * row) % blockSize;
    *p2idx = row_w * blockSize + (col_w + 2 * row_w) % blockSize;
  } else if (ROWS == 2 * blockSize) {
    *p1idx = col * ROWS + (row + 2 * col) % ROWS;
    *p2idx = col_w * ROWS + (row_w + 2 * col_w) % ROWS;
  } else if (blockSize == ROWS) {
    *p1idx = row * blockSize + (col + row) % blockSize;
    *p2idx = row_w * blockSize + (col_w + row_w) % blockSize;
  } else {
    *p1idx = col * ROWS + row;
    *p2idx = me;
  }
}

// The LDS row that middleShuffle writes u[i] to.  PFA fftMiddleOut passes pfaRows: pfaMiddleOut leaves out its rotation of the rows
// by t, and writing u[i] to row pfaInIndex(i, y) puts each value on the line the rotation would have given it (see pfaInIndex).
#define SHUFFLE_ROW(i) (pfaRows ? MIDDLE_IN_INDEX(i, y) : (i))

#if FFT_FP64

void OVERLOAD fft2(T2* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(T2 *u) {
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 3
  fft3(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 5
  fft5(u);
#elif MIDDLE == 6
  fft6(u);
#elif MIDDLE == 7
  fft7(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 9
  fft9(u);
#elif MIDDLE == 10
  fft10(u);
#elif MIDDLE == 11
  fft11(u);
#elif MIDDLE == 12
  fft12(u);
#elif MIDDLE == 13
  fft13(u);
#elif MIDDLE == 14
  fft14(u);
#elif MIDDLE == 15
  fft15(u);
#elif MIDDLE == 16
  fft16(u);
#elif MIDDLE == 17
  fft17(u);
#elif MIDDLE == 19
  fft19(u);
#elif MIDDLE == 21
  fft21(u);
#elif MIDDLE == 25
  fft25(u);
#elif MIDDLE == 33
  fft33(u);
#else
#error UNRECOGNIZED MIDDLE
#endif
}

// Keep in sync with TrigBufCache.cpp, see comment there.
#define SHARP_MIDDLE 5

void OVERLOAD middleMul(T2 *u, u32 s, Trig trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

  if (WIDTH == SMALL_HEIGHT) trig += SMALL_HEIGHT;     // In this case we can share the MiddleMul2 trig table.  Skip over the MiddleMul trig table.
  T2 w = TFLOAD(&trig[s]);           // s / BIG_HEIGHT

#if MM_CHAIN == 2
  // Every twiddle is one correctly rounded table value:  w^k for 1 < k < MIDDLE is at tab[(k - 2) * SMALL_HEIGHT + s], see genMiddleTrigFP64
  Trig tab = trig + (WIDTH == SMALL_HEIGHT ? SMALL_HEIGHT : 2 * SMALL_HEIGHT) + WIDTH;
  if (MIDDLE < SHARP_MIDDLE) { WADD(1, w); } else { WADDF(1, w); }
  for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, TFLOAD(&tab[(k - 2) * SMALL_HEIGHT + s])); }
#else
  if (MIDDLE < SHARP_MIDDLE) {
    WADD(1, w);
#if MM_CHAIN == 0
    T2 base = csqTrig(w);
    for (u32 k = 2; k < MIDDLE; ++k) {
      WADD(k, base);
      base = cmul(base, w);
    }
#elif MM_CHAIN == 1
    for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, slowTrig_N(WIDTH * k * s, WIDTH * k * SMALL_HEIGHT)); }
#else
#error MM_CHAIN must be 0 or 1
#endif

  } else { // MIDDLE >= 5

#if MM_CHAIN == 0
    WADDF(1, w);
    T2 base;
    base = csqTrigFancy(w);
    WADDF(2, base);
    base = ccubeTrigFancy(base, w);
    WADDF(3, base);
    base.x += 1;

    for (u32 k = 4; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif 0 && MM_CHAIN == 1        // This is fewer F64 ops, but may be slower on Radeon 7 -- probably the optimizer being weird.  It also has somewhat worse Z.
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      T2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    T2 w2;
    if ((MIDDLE - 2) % 3 > 0) {
      w2 = csqTrigFancy(w);
      WADDF(2, w2);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      T2 w3 = ccubeTrigFancy(w2, w);
      WADDF(3, w3);
    }

#elif MM_CHAIN == 1
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      T2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    if ((MIDDLE - 2) % 3 > 0) {
      WADDF(2, w);
      WADDF(2, w);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      WADDF(3, w);
      WADDF(3, csqTrigFancy(w));
    }
#else
#error MM_CHAIN must be 0, 1 or 2.
#endif
  }
#endif
}

void OVERLOAD middleMul2(T2 *u, u32 x, u32 y, double factor, Trig trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  if (MIDDLE == 1) {
    WADD(0, slowTrig_N(x * y, ND) * factor);
    return;
  }

  trig += SMALL_HEIGHT;          // Skip over the MiddleMul trig table
  T2 w = TFLOAD(&trig[x]);       // x / (MIDDLE * WIDTH)

#if MM2_CHAIN == 3
  // One slowTrig for x * y / ND, times correctly rounded table values for the x * SMALL_HEIGHT * k / ND part:  w^k for 1 < k < MIDDLE
  // is at tab[(k - 2) * WIDTH + x], see genMiddleTrigFP64
  Trig tab = trig + WIDTH + (MIDDLE - 1) * SMALL_HEIGHT;
  T2 base = slowTrig_N(x * y, ND / MIDDLE) * factor;
  WADD(0, base);
  WADD(1, MIDDLE < SHARP_MIDDLE ? cmul(base, w) : cmulFancy(base, w));
  for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, cmul(base, TFLOAD(&tab[(k - 2) * WIDTH + x]))); }
#else
  if (MIDDLE < SHARP_MIDDLE) {
    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    for (u32 k = 0; k < MIDDLE; ++k) { WADD(k, base); }
    WSUB(0, w);
    if (MIDDLE > 2) { WADD(2, w); }
    if (MIDDLE > 3) { WADD(3, w); WADD(3, w); }

  } else { // MIDDLE >= 5
    // T2 w = slowTrig_N(x * SMALL_HEIGHT, ND / MIDDLE);

#if 0                                   // Slower on Radeon 7, but proves the concept for use in GF61.  Might be worthwhile on poor FP64 GPUs

    Trig trig2 = trig + WIDTH;          // Skip over the first MiddleMul2 trig table
    u32 desired_root = x * y;
    T2 base = cmulFancy(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig[desired_root / SMALL_HEIGHT])) * factor;   //Optimization to do: put multiply by factor in trig2 table

    WADD(0, base);
    for (u32 k = 1; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif AMDGPU && MM2_CHAIN == 0          // Oddly, Radeon 7 is faster with this version that uses more F64 ops

    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    WADD(0, base);
    WADD(1, base);

    for (u32 k = 2; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }
    WSUBF(0, w);

#elif MM2_CHAIN == 0

    u32 mid = MIDDLE / 2;
    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
    WADD(mid, base);

    T2 basehi, baselo;
    cmul_a_by_fancyb_and_conjfancyb(&basehi, &baselo, base, w);
    WADD(mid-1, baselo);
    WADD(mid+1, basehi);

    for (int i = mid-2; i >= 0; --i) {
      baselo = cmulFancy(baselo, conjugate(w));
      WADD(i, baselo);
    }

    for (int i = mid+2; i < MIDDLE; ++i) {
      basehi = cmulFancy(basehi, w);
      WADD(i, basehi);
    }

#elif MM2_CHAIN == 1
    u32 cnt = 1;
    for (u32 start = 0, sz = (MIDDLE - start + cnt - 1) / cnt; cnt > 0; --cnt, start += sz) {
      if (start + sz > MIDDLE) { --sz; }
      u32 n = (sz - 1) / 2;
      u32 mid = start + n;

      T2 base1 = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
      WADD(mid, base1);

      T2 base2 = base1;
      for (u32 i = 1; i <= n; ++i) {
        base1 = cmulFancy(base1, conjugate(w));
        WADD(mid - i, base1);

        base2 = cmulFancy(base2, w);
        WADD(mid + i, base2);
      }
      if (!(sz & 1)) {
        base2 = cmulFancy(base2, w);
        WADD(mid + n + 1, base2);
      }
    }

#elif MM2_CHAIN == 2
    // A loop with a compile-time trip count (not an endless loop left with break): the compiler must unroll it fully to index u[]
    // with constants.  Otherwise u[] goes to local memory -- at MIDDLE=8 that made fftMiddleIn/Out 2.8x slower on a TITAN V.
    T2 base, base_minus1, base_plus1;
    for (u32 i = 1; i <= MIDDLE; i += 3) {
      if (i-1 == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        WADD(i-1, base_minus1);
      } else if (i == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        base = cmulFancy(base_minus1, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
      } else {
        base = slowTrig_N(x * y + x * SMALL_HEIGHT * i, ND / MIDDLE * (i + 1)) * factor;
        cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
        WADD(i+1, base_plus1);
      }
    }
#else
#error MM2_CHAIN must be 0, 1, 2 or 3.
#endif
  }
#endif
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local T *lds, T2 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
  if (MIDDLE <= 8) {
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local T *p1 = lds + p1idx;
    local T *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
  } else {
    // Half the LDS of the MIDDLE <= 8 case: move 4-byte pieces.  middleShuffleIdx's diagonal addressing is conflict-free for both.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local int *p1 = ((local int*) lds) + p1idx;
    local int *p2 = ((local int*) lds) + p2idx;
    int4 *pu = (int4 *)u;

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].y = p2[workgroupSize * i]; }
    bar();

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].z; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].z = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].w; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].w = p2[workgroupSize * i]; }
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global T2 *out, T2 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place 16x16 transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local T2 *lds, T2 *u) {
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE;
  u32 x = me % INPLACE_TILE;

  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE + y ^ x];
  }
}


#if PFA

// The FP side of a PFA middle step (hybrid FFT/NTT types), as pfaMiddleIn / pfaMiddleOut for GF61 below.  The PFA-th root of unity
// w = e^(2*pi*i/PFA) is complex and on the unit circle, so the inverse radix-PFA is the forward one on SWAP_XY'd data, as for the
// binary parts of the transform.
// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN, which all use w = e^(2*pi*i/N)
void OVERLOAD pfaDftR(T2 *a) {
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 25
  fft25(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(T2 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    T2 r[PFA];
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The twiddle w^(x*b) of a row, w a root of order PFA_L, from the PFA middle trig table (see genMiddleTrigFP64 and pfaTwiddle for GF61)
T2 OVERLOAD pfaTwiddle(u32 x, u32 b, Trig trig) {
  return slowTrig_N(x * b * PFA, ND);              // On the fly as in non-PFA middleMul2 (faster than the two table loads):  w has order ND / PFA
}

// The middle step of a row: radix-PFA_M2 and the twiddles w^(WIDTH*y*k), see pfaRowMiddle for GF61
// The row twiddles w^(WIDTH*y*k) for 0 < k < PFA_M2, each made just before its multiply (fewer live values than computing them all
// first).  PFA_M2 > 2 chains them from one load, t, t^2, t^3..., as non-PFA middleMul.
void OVERLOAD pfaRowTwiddles(T2 *u, u32 y, Trig mm) {
#if PFA_M2 > 2
  T2 t = TFLOAD(&mm[y]);
  u[1] = cmul(u[1], t);
  T2 tk = csqTrig(t);
  for (u32 k = 2; k < PFA_M2; ++k) {
    u[k] = cmul(u[k], tk);
    if (k + 1 < PFA_M2) { tk = cmul(tk, t); }
  }
#else
  for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); }
#endif
}

void OVERLOAD pfaRowMiddle(T2 *u, u32 y, Trig trig, bool inverse) {
#if PFA_M2 > 1
  Trig mm = trig + PFA_BH;
  if (inverse) { pfaRowTwiddles(u, y, mm); }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { pfaRowTwiddles(u, y, mm); }
#endif
}

// fftMiddleIn for PFA, see pfaMiddleIn for GF61
void OVERLOAD pfaMiddleIn(T2 *u, u32 x, u32 y, Trig trig) {
#if PFA_M2 > 2                                   // Chained, w0 * s^m2 with s = w^(x * SMALL_HEIGHT):  2 slowTrig_N instead of PFA_M2
  T2 w = pfaTwiddle(x, y, trig);
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  T2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 a[PFA];                                   // readMiddleInLine did the rotation by t (see pfaInIndex)
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}

// fftMiddleOut for PFA on the SWAP_XY'd data of the inverse transform, see pfaMiddleOut for GF61.  factor is the stock
// normalization (NWORDS includes the factor PFA of the radix-PFA).
void OVERLOAD pfaMiddleOut(T2 *u, u32 x, u32 y, T factor, Trig trig, bool rotate) {
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    T2 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaDftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
#if PFA_M2 > 2                                   // Chained, as pfaMiddleIn
  T2 w = pfaTwiddle(x, y, trig) * factor;
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  T2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig) * factor;
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
}

#endif

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

void OVERLOAD fft2(F2* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(F2 *u) {
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 3
  fft3(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 5
  fft5(u);
#elif MIDDLE == 6
  fft6(u);
#elif MIDDLE == 7
  fft7(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 9
  fft9(u);
#elif MIDDLE == 10
  fft10(u);
#elif MIDDLE == 11
  fft11(u);
#elif MIDDLE == 12
  fft12(u);
#elif MIDDLE == 13
  fft13(u);
#elif MIDDLE == 14
  fft14(u);
#elif MIDDLE == 15
  fft15(u);
#elif MIDDLE == 16
  fft16(u);
#elif MIDDLE == 17
  fft17(u);
#elif MIDDLE == 19
  fft19(u);
#elif MIDDLE == 21
  fft21(u);
#elif MIDDLE == 25
  fft25(u);
#elif MIDDLE == 33
  fft33(u);
#else
#error UNRECOGNIZED MIDDLE
#endif
}

// Keep in sync with TrigBufCache.cpp, see comment there.
#define SHARP_MIDDLE 5

void OVERLOAD middleMul(F2 *u, u32 s, TrigFP32 trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

  if (WIDTH == SMALL_HEIGHT) trig += SMALL_HEIGHT;     // In this case we can share the MiddleMul2 trig table.  Skip over the MiddleMul trig table.
  F2 w = TFLOAD(&trig[s]);           // s / BIG_HEIGHT

  if (MIDDLE < SHARP_MIDDLE) {
    WADD(1, w);
#if MM_CHAIN == 0
    F2 base = csqTrig(w);
    for (u32 k = 2; k < MIDDLE; ++k) {
      WADD(k, base);
      base = cmul(base, w);
    }
#elif MM_CHAIN == 1
    for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, slowTrig_N(WIDTH * k * s, WIDTH * k * SMALL_HEIGHT)); }
#else
#error MM_CHAIN must be 0 or 1
#endif

  } else { // MIDDLE >= 5

#if MM_CHAIN == 0
    WADDF(1, w);
    F2 base;
    base = csqTrigFancy(w);
    WADDF(2, base);
    base = ccubeTrigFancy(base, w);
    WADDF(3, base);
    base.x += 1;

    for (u32 k = 4; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif 0 && MM_CHAIN == 1        // This is fewer F64 ops, but may be slower on Radeon 7 -- probably the optimizer being weird.  It also has somewhat worse Z.
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      F2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    F2 w2;
    if ((MIDDLE - 2) % 3 > 0) {
      w2 = csqTrigFancy(w);
      WADDF(2, w2);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      F2 w3 = ccubeTrigFancy(w2, w);
      WADDF(3, w3);
    }

#elif MM_CHAIN == 1
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      F2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    if ((MIDDLE - 2) % 3 > 0) {
      WADDF(2, w);
      WADDF(2, w);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      WADDF(3, w);
      WADDF(3, csqTrigFancy(w));
    }
#else
#error MM_CHAIN must be 0 or 1.
#endif
  }
}

void OVERLOAD middleMul2(F2 *u, u32 x, u32 y, float factor, TrigFP32 trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  if (MIDDLE == 1) {
    WADD(0, slowTrig_N(x * y, ND) * factor);
    return;
  }

  trig += SMALL_HEIGHT;     // Skip over the MiddleMul trig table
  F2 w = TFLOAD(&trig[x]);           // x / (MIDDLE * WIDTH)

  if (MIDDLE < SHARP_MIDDLE) {
    F2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    for (u32 k = 0; k < MIDDLE; ++k) { WADD(k, base); }
    WSUB(0, w);
    if (MIDDLE > 2) { WADD(2, w); }
    if (MIDDLE > 3) { WADD(3, w); WADD(3, w); }

  } else { // MIDDLE >= 5
    // F2 w = slowTrig_N(x * SMALL_HEIGHT, ND / MIDDLE);

#if 0                                   // Slower on Radeon 7, but proves the concept for use in GF61.  Might be worthwhile on poor FP64 GPUs

    TrigFP32 trig2 = trig + WIDTH;          // Skip over the first MiddleMul2 trig table
    u32 desired_root = x * y;
    F2 base = cmulFancy(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig[desired_root / SMALL_HEIGHT])) * factor;   //Optimization to do: put multiply by factor in trig2 table

    WADD(0, base);
    for (u32 k = 1; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif AMDGPU && MM2_CHAIN == 0          // Oddly, Radeon 7 is faster with this version that uses more F64 ops

    F2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    WADD(0, base);
    WADD(1, base);

    for (u32 k = 2; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }
    WSUBF(0, w);

#elif MM2_CHAIN == 0

    u32 mid = MIDDLE / 2;
    F2 base = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
    WADD(mid, base);

    F2 basehi, baselo;
    cmul_a_by_fancyb_and_conjfancyb(&basehi, &baselo, base, w);
    WADD(mid-1, baselo);
    WADD(mid+1, basehi);

    for (int i = mid-2; i >= 0; --i) {
      baselo = cmulFancy(baselo, conjugate(w));
      WADD(i, baselo);
    }

    for (int i = mid+2; i < MIDDLE; ++i) {
      basehi = cmulFancy(basehi, w);
      WADD(i, basehi);
    }

#elif MM2_CHAIN == 1
    u32 cnt = 1;
    for (u32 start = 0, sz = (MIDDLE - start + cnt - 1) / cnt; cnt > 0; --cnt, start += sz) {
      if (start + sz > MIDDLE) { --sz; }
      u32 n = (sz - 1) / 2;
      u32 mid = start + n;

      F2 base1 = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
      WADD(mid, base1);

      F2 base2 = base1;
      for (u32 i = 1; i <= n; ++i) {
        base1 = cmulFancy(base1, conjugate(w));
        WADD(mid - i, base1);

        base2 = cmulFancy(base2, w);
        WADD(mid + i, base2);
      }
      if (!(sz & 1)) {
        base2 = cmulFancy(base2, w);
        WADD(mid + n + 1, base2);
      }
    }

#elif MM2_CHAIN == 2
    // A compile-time trip count so that the loop is fully unrolled and u[] stays in registers, see the FP64 middleMul2
    F2 base, base_minus1, base_plus1;
    for (u32 i = 1; i <= MIDDLE; i += 3) {
      if (i-1 == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        WADD(i-1, base_minus1);
      } else if (i == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        base = cmulFancy(base_minus1, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
      } else {
        base = slowTrig_N(x * y + x * SMALL_HEIGHT * i, ND / MIDDLE * (i + 1)) * factor;
        cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
        WADD(i+1, base_plus1);
      }
    }
#else
#error MM2_CHAIN must be 0, 1 or 2.
#endif
  }
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local F *lds, F2 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
  if (MIDDLE <= 16) {
    // Diagonal addressing, conflict-free at the default IN_SIZEX/OUT_SIZEX (see middleShuffleIdx)
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local F *p1 = lds + p1idx;
    local F *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
#if INPLACE && H7_X32 == 2
    // The second source column equals this thread's first destination.
    // Each thread alone owns all MIDDLE rows there. Swapping p1 and p2
    // transposes in the other direction and saves the middle barrier.
    for (int i = 0; i < MIDDLE; ++i) { p2[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p1[workgroupSize * i]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  } else {
    // Half the LDS of the MIDDLE <= 16 case (as the FP64 version above MIDDLE=8): each component in two passes of half the elements.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local F *p1 = lds + p1idx;
    local F *p2 = lds + p2idx;
    const u32 nh = (MIDDLE + 1) / 2;
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].x; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * (i - nh)]; }
    bar();
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].y = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].y; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * (i - nh)]; }
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global F2 *out, F2 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place 16x16 transpose during fftMiddleIn/Out
#ifndef XBUF32
#define XBUF32 1
#endif
void OVERLOAD middleShuffle(local F2 *lds, F2 *u) {
#if XBUF32 > 1
  // Each chunk reads the inverse permutation of the one it writes.
  // Its reader is the *only* writer of this slot in the next chunk.
  // No read-complete barrier is required, including for a partial tail.
  const u32 n=INPLACE_TILE,area=n*n;
  const u32 x=get_local_id(0)%n,y=get_local_id(0)/n;
  const u32 a=(x*n+y)^x,b=(y*n+x)^y;
#pragma unroll
  for(u32 j=0;j<MIDDLE;j+=XBUF32) {
    const u32 w=((j/XBUF32)&1)?b:a,r=((j/XBUF32)&1)?a:b;
#pragma unroll
    for(u32 k=0;k<XBUF32;++k) if(j+k<MIDDLE)lds[k*area+w]=u[j+k];
    bar();
#pragma unroll
    for(u32 k=0;k<XBUF32;++k) if(j+k<MIDDLE)u[j+k]=lds[k*area+r];
  }
#else
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE;
  u32 x = me % INPLACE_TILE;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE + y ^ x];
  }
#endif
}

#if PFA

// The FP side of a PFA middle step (hybrid FFT/NTT types), as pfaMiddleIn / pfaMiddleOut for GF61 below.  The PFA-th root of unity
// w = e^(2*pi*i/PFA) is complex and on the unit circle, so the inverse radix-PFA is the forward one on SWAP_XY'd data, as for the
// binary parts of the transform.
// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN, which all use w = e^(2*pi*i/N)
void OVERLOAD pfaDftR(F2 *a) {
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 25
  fft25(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(F2 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    F2 r[PFA];
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The twiddle w^(x*b) of a row, w a root of order PFA_L, from the PFA middle trig table (see genMiddleTrigFP32 and pfaTwiddle for GF61)
F2 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigFP32 trig) {
  return slowTrig_N(x * b * PFA, ND);              // On the fly as in non-PFA middleMul2 (faster than the two table loads):  w has order ND / PFA
}

// The middle step of a row: radix-PFA_M2 and the twiddles w^(WIDTH*y*k), see pfaRowMiddle for GF61
// The row twiddles w^(WIDTH*y*k) for 0 < k < PFA_M2, each made just before its multiply (fewer live values than computing them all
// first).  PFA_M2 > 2 chains them from one load, t, t^2, t^3..., as non-PFA middleMul.
void OVERLOAD pfaRowTwiddles(F2 *u, u32 y, TrigFP32 mm) {
#if PFA_M2 > 2
  F2 t = TFLOAD(&mm[y]);
  u[1] = cmul(u[1], t);
  F2 tk = csqTrig(t);
  for (u32 k = 2; k < PFA_M2; ++k) {
    u[k] = cmul(u[k], tk);
    if (k + 1 < PFA_M2) { tk = cmul(tk, t); }
  }
#else
  for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); }
#endif
}

void OVERLOAD pfaRowMiddle(F2 *u, u32 y, TrigFP32 trig, bool inverse) {
#if PFA_M2 > 1
  TrigFP32 mm = trig + PFA_BH;
  if (inverse) { pfaRowTwiddles(u, y, mm); }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { pfaRowTwiddles(u, y, mm); }
#endif
}

// fftMiddleIn for PFA, see pfaMiddleIn for GF61
void OVERLOAD pfaMiddleIn(F2 *u, u32 x, u32 y, TrigFP32 trig) {
#if PFA_M2 > 2                                   // Chained, w0 * s^m2 with s = w^(x * SMALL_HEIGHT):  2 slowTrig_N instead of PFA_M2
  F2 w = pfaTwiddle(x, y, trig);
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  F2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 a[PFA];                                   // readMiddleInLine did the rotation by t (see pfaInIndex)
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}

// fftMiddleOut for PFA on the SWAP_XY'd data of the inverse transform, see pfaMiddleOut for GF61.  factor is the stock
// normalization (NWORDS includes the factor PFA of the radix-PFA).
void OVERLOAD pfaMiddleOut(F2 *u, u32 x, u32 y, F factor, TrigFP32 trig, bool rotate) {
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    F2 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaDftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
#if PFA_M2 > 2                                   // Chained, as pfaMiddleIn
  F2 w = pfaTwiddle(x, y, trig) * factor;
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  F2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig) * factor;
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
}

#endif

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31


#if QR26 && NTT_GF31
#if QR26&8
template<int Q> DUAL_FN int2 qscale(int2 a,int k) {
  return make_int2(red419<Q>((long long)a.x*k),red419<Q>((long long)a.y*k));
}
// Three cyclic correlations for each of the even and odd triples.
// Its four constants are m, m-B, A-m, C-m for m=(A+B+C)/3.
template<int Q> DUAL_FN void qseven(int2 *v,bool inverse) {
  const int2 x=qadd(v[1],v[6]),y=qadd(v[2],v[5]),z=qadd(v[4],v[3]);
  const int2 d=qsub(v[1],v[6]),e=qsub(v[2],v[5]),f=qsub(v[4],v[3]);
  const int2 sum=qadd(qadd(x,y),z);
  const int2 cp=qadd(v[0],qscale<Q>(sum,-23767736));
  const int2 sp=qscale<Q>(qadd(qadd(d,e),f),16112587);
  v[0]=qadd(v[0],sum);
  const int2 c0=qscale<Q>(qsub(x,y),-24574860);
  const int2 s0=qscale<Q>(qsub(d,e),25745901);
  const int2 c1=qscale<Q>(qsub(z,y),8744648);
  const int2 s1=qscale<Q>(qsub(f,e),8808906);
  const int2 c2=qscale<Q>(qsub(x,z),18585003);
  const int2 s2=qscale<Q>(qsub(d,f),16936995);
#if QR26&16
  const int2 p=qadd(cp,sp),n=qsub(cp,sp);
  const int2 u0=qadd(c0,s0),u1=qadd(c1,s1),u2=qadd(c2,s2);
  const int2 w0=qsub(c0,s0),w1=qsub(c1,s1),w2=qsub(c2,s2);
  v[inverse?6:1]=qadd(p,qsub(u0,u2));v[inverse?1:6]=qadd(n,qsub(w0,w2));
  v[inverse?5:2]=qadd(p,qsub(u1,u0));v[inverse?2:5]=qadd(n,qsub(w1,w0));
  v[inverse?3:4]=qadd(p,qsub(u2,u1));v[inverse?4:3]=qadd(n,qsub(w2,w1));
#else
  const int2 r0=qadd(cp,qsub(c0,c2)),r1=qadd(cp,qsub(c1,c0)),r2=qadd(cp,qsub(c2,c1));
  const int2 i0=qadd(sp,qsub(s0,s2)),i1=qadd(sp,qsub(s1,s0)),i2=qadd(sp,qsub(s2,s1));
  v[inverse?6:1]=qadd(r0,i0);v[inverse?1:6]=qsub(r0,i0);
  v[inverse?5:2]=qadd(r1,i1);v[inverse?2:5]=qsub(r1,i1);
  v[inverse?3:4]=qadd(r2,i2);v[inverse?4:3]=qsub(r2,i2);
#endif
}
#else
template<int Q> DUAL_FN int2 qdot3(int2 a,int2 b,int2 c,int k1,int k2,int k3) {
  return make_int2(red419<Q>((long long)a.x*k1+(long long)b.x*k2+(long long)c.x*k3),
                   red419<Q>((long long)a.y*k1+(long long)b.y*k2+(long long)c.y*k3));
}
template<int Q> DUAL_FN void qseven(int2 *v,bool inverse) {
  const int2 z=v[0],a1=qadd(v[1],v[6]),a2=qadd(v[2],v[5]),a3=qadd(v[3],v[4]);
  const int2 b1=qsub(v[1],v[6]),b2=qsub(v[2],v[5]),b3=qsub(v[3],v[4]);
  v[0]=qadd(qadd(z,a1),qadd(a2,a3));
  const int2 p1=qadd(z,qdot3<Q>(a1,a2,a3,-15023088,807124,-5182733));
  const int2 t1=qdot3<Q>(b1,b2,b3,24921493,-9633314,18854929);
  v[inverse?6:1]=qadd(p1,t1);
  v[inverse?1:6]=qsub(p1,t1);
  const int2 p2=qadd(z,qdot3<Q>(a1,a2,a3,807124,-5182733,-15023088));
  const int2 t2=qdot3<Q>(b1,b2,b3,-9633314,-18854929,-24921493);
  v[inverse?5:2]=qadd(p2,t2);
  v[inverse?2:5]=qsub(p2,t2);
  const int2 p3=qadd(z,qdot3<Q>(a1,a2,a3,-5182733,-15023088,807124));
  const int2 t3=qdot3<Q>(b1,b2,b3,18854929,-24921493,-9633314);
  v[inverse?4:3]=qadd(p3,t3);
  v[inverse?3:4]=qsub(p3,t3);
}
#endif
template<int Q> DUAL_FN int2 qroot(u32 x,u32 y,TrigGF31 t,bool inverse) {
#if QR26&4
  const u32 a=inverse?286720+(x&15)*1024+y:270336+y*16+(x&15);
  const u32 b=inverse?335872+(x>>4)*1024+y:303104+y*32+(x>>4);
  return qmul<Q>(qpick<Q>(TFLOAD(&t[a])),qpick<Q>(TFLOAD(&t[b])));
#else
  return qpick<Q>(TFLOAD(&t[262144+(inverse?262144+x*512+y:y*512+x)]));
#endif
}
DUAL_FN void runQMiddle(GF31* u,u32 x,u32 y,TrigGF31 t,bool inverse) {
  const int2 root=qroot<DQ0>(x,y,t,inverse);
  const bool late=inverse || (QR26&2);
  int2 s[7];
#pragma unroll
  for(int i=0;i<7;++i) {
    s[i]=qpick<DQ0>(u[i]);
    if(!late)s[i]=qmul<DQ0>(s[i],root);
  }
  qseven<DQ0>(s,inverse);
#pragma unroll
  for(int i=0;i<7;++i)u[i]=qpack(late?qmul<DQ0>(s[i],root):s[i]);
}
#endif
#if QR25 && !QR26 && NTT_GF31
#ifndef QMID269
#define QMID269 0
#endif
// In middle-out, reverse the two nonconstant ternary rows.  We
// normalize the factor 3 in the inverse DWT instead of this stage.

#if LATE443
#if !QR25 || QR26 || QMID269!=6
#error Delayed twist needs the six-row auxiliary field with factorized roots
#endif
#if LATE443==2
#define prod443 mul419
#else
#define prod443 qmul
#endif
// The two ternary transforms commute with twiddles constant on
// each triple.  For T1=T0*D, form T0*(A+D*B), V*(A-D*B) with
// V=T0*row for middle-in or V=T1 for middle-out. Each tail
// product performs its own Montgomery reduction.
template<int Q> DUAL_FN void half443(int2* u,int2 t,int2 v,int2 d){
  const int2 a=u[0],b=prod443<Q>(u[1],d);
  u[0]=prod443<Q>(qadd(a,b),t);
  u[1]=prod443<Q>(qsub(a,b),v);
}
#endif
template<int Q> DUAL_FN void qthree(int2* u,bool inverse) {
  const int w=-9938402;
  const int2 a=u[0],b=u[2],c=u[4],d=qsub(b,c);
#if ROOT295&2
  const int2 r=make_int2(simple295<1036246,111696414,-9938402>(d.x),simple295<1036246,111696414,-9938402>(d.y));
#else
  const int2 r=make_int2(red419<Q>((long long)d.x*w),red419<Q>((long long)d.y*w));
#endif
  u[0]=qadd(a,qadd(b,c));
  u[inverse?4:2]=qadd(qsub(a,c),r);
  u[inverse?2:4]=qsub(qsub(a,b),r);
}
template<int Q> DUAL_FN void qrow(int2* u,int2 w,bool inverse) {
  const int2 a=u[0],b=inverse?qmul<Q>(u[1],w):u[1];
  u[0]=inverse?qadd(a,b):shortq<Q>(qadd(a,b));
  u[1]=inverse?qsub(a,b):qmul<Q>(qsub(a,b),w);
}
template<int Q> DUAL_FN int2 qroot(u32 x,u32 y,TrigGF31 t,bool inverse) {
  const u32 a=inverse?286720+(x&15)*1024+y:270336+y*16+(x&15);
  const u32 b=inverse?335872+(x>>4)*1024+y:303104+y*32+(x>>4);
  return qmul<Q>(qpick<Q>(TFLOAD(&t[a])),qpick<Q>(TFLOAD(&t[b])));
}
template<int Q> DUAL_FN void qmiddle(int2* u,u32 x,u32 y,TrigGF31 t,bool inverse) {
  const int2 row=qpick<Q>(TFLOAD(&t[512+y]));
  const u32 extra=397312;
  const u32 pos=extra+(inverse ? 262144+x*512+y : y*512+x);
  const bool direct=(QMID269 & (inverse ? 2:1)) != 0;
  const int2 t0=direct && !(QMID269 & 16) ? qpick<Q>(TFLOAD(&t[pos])) : qroot<Q>(x,y,t,inverse);
  const u32 bit=TFLOAD(&t[368640+y]).x;
  const u32 offset=(inverse?370176:369152)+bit*512+x;
#if LATE443==1
  if(!inverse){
    const int2 d=qpick<Q>(TFLOAD(&t[offset]));
    const int2 v=prod443<Q>(t0,row);
    qthree<Q>(u,false);qthree<Q>(u+1,false);
#pragma unroll
    for(int i=0;i<6;i+=2)half443<Q>(u+i,t0,v,d);
    return;
  }
#endif
  int2 t1;
  if (direct && (QMID269&16)) {
    const u32 a=inverse?16384+(x&15)*1024+y:y*16+(x&15);
    const u32 b=inverse?65536+(x>>4)*1024+y:32768+y*32+(x>>4);
    t1=qmul<Q>(qpick<Q>(TFLOAD(&t[extra+a])),qpick<Q>(TFLOAD(&t[extra+b])));
  } else if (direct && !(QMID269&4)) t1=qpick<Q>(TFLOAD(&t[pos+524288]));
  else t1=qmul<Q>(t0,qpick<Q>(TFLOAD(&t[offset])));
#if LATE443==2
  if(inverse){
    qthree<Q>(u,true);qthree<Q>(u+1,true);
#pragma unroll
    for(int i=0;i<6;i+=2)half443<Q>(u+i,t0,t1,row);
    return;
  }
#endif
  if(inverse) {
#pragma unroll
    for(int i=0;i<6;i+=2)qrow<Q>(u+i,row,true);
  } else {
#pragma unroll
    for(int i=0;i<6;i++)u[i]=qmul<Q>(u[i],(i&1)?t1:t0);
  }
  qthree<Q>(u,inverse);qthree<Q>(u+1,inverse);
  if(inverse) {
#pragma unroll
    for(int i=0;i<6;i++)u[i]=qmul<Q>(u[i],(i&1)?t1:t0);
  } else {
#pragma unroll
    for(int i=0;i<6;i+=2)qrow<Q>(u+i,row,false);
  }
}
DUAL_FN void runQMiddle(GF31* u,u32 x,u32 y,TrigGF31 t,bool inverse) {
  int2 s[6];
#pragma unroll
  for(int i=0;i<6;++i){s[i]=qpick<DQ0>(u[i]);}
  qmiddle<DQ0>(s,x,y,t,inverse);
#pragma unroll
  for(int i=0;i<6;++i)u[i]=qpack(s[i]);
}
#endif


void OVERLOAD fft2(GF31* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(GF31 *u) {
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 16
  fft16(u);
#elif PFA
  // Not used: PFA's radix-PFA is done by pfaMiddleIn / pfaMiddleOut
#else
#error UNRECOGNIZED MIDDLE
#endif
}

// Where genMiddleTrigGF31 stores the middleMul and middleMul2 twiddles times 2 (not PFA):  the entry of trig[k] is at trig[MIDDLE_TRIG31_SCALED + k]
#define MIDDLE_TRIG31_SCALED (SMALL_HEIGHT * MIDDLE + WIDTH)

#if SPLIT_MID31
#if !CUDA_BACKEND || HAS_PTX < 1200 || WIDTH!=512 || SMALL_HEIGHT!=512 || MIDDLE!=8 || FFT_TYPE!=FFT3161
#error Unsupported integer FFT for the split table
#endif
#if SPLIT_MID31 & 4
// Work in {0,2,...,2P}, P=2^31-1.  Each word represents half
// its integer value modulo P. A native carry is worth 2 mod 2P.
// No odd 0xffffffff endpoint can arise, so a single repair suffices.
u32 midE31A(u32 a,u32 b) {
  u32 c;
  __asm("{.reg .u32 t; add.cc.u32 t,%1,%2; addc.u32 t,t,0; addc.u32 %0,t,0;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
u32 midE31S(u32 a,u32 b) {
  u32 c;
  // (-1)+1=0. Splitting the constants this way makes ptxas
  // combine both subtractions of the same borrow in one IADD3.X.
  __asm("{.reg .u32 t; sub.cc.u32 t,%1,%2; subc.u32 t,t,4294967295; subc.u32 %0,t,1;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
void midE31B(GF31 *a,GF31 *b) {
  const GF31 x=*a,y=*b;
  *a=U2(midE31A(x.x,y.x),midE31A(x.y,y.y));
  *b=U2(midE31S(x.x,y.x),midE31S(x.y,y.y));
}
void midE31T(GF31 *a,GF31 *b) {
  const GF31 x=*a,y=*b;
  *a=U2(midE31A(x.x,y.x),midE31A(x.y,y.y));
  *b=U2(midE31S(y.y,x.y),midE31S(x.x,y.x));
}
u32 midE31R(u32 x) {
#if EVEN31&4
  u32 t;
  __asm("shf.r.clamp.b32 %0,%1,%2,16;":"=r"(t):"r"(x),"r"(x>>1));
  return t&0xfffffffeu;
#else
  return (x<<15)|((x>>16)&0xfffeu);
#endif
}
void midE31O(GF31 *a,GF31 *b,int third) {
  const GF31 x=*a,y=*b;
  *a=U2(midE31A(x.x,y.x),midE31A(x.y,y.y));
  const u32 r=third?midE31S(y.x,x.x):midE31S(x.x,y.x);
  const u32 i=third?midE31S(y.y,x.y):midE31S(x.y,y.y);
  const u32 s=midE31R(midE31A(r,i)),d=midE31R(third?midE31S(i,r):midE31S(r,i));
  *b=third?U2(s,d):U2(d,s);
}
void midE31F(GF31 *u) {
  midE31B(u,u+4);midE31O(u+1,u+5,0);midE31T(u+2,u+6);midE31O(u+3,u+7,1);
  midE31B(u,u+2);midE31T(u+1,u+3);
  midE31B(u+4,u+6);midE31T(u+5,u+7);
  midE31B(u,u+1);midE31B(u+2,u+3);
  midE31B(u+4,u+5);midE31B(u+6,u+7);
  SWAP(u[1],u[4]);SWAP(u[3],u[6]);
}
// The odd inputs r and i lie in [-P,P]. The constants c and d are
// congruent to the twiddle, with equal parity and |c|+|d| <= P.
// Therefore the product plus P*2^31 is even, within [P,2^63).
u32 midE31D(i32 r,i32 c,i32 i,i32 d) {
  u64 v;
  const u64 bias=(u64)M31<<31;
#if EVEN31&8
  v=(u64)((i64)r*c+(i64)i*d+(i64)bias);
#else
  __asm("{.reg .s64 t; mad.wide.s32 t,%1,%2,%5; mad.wide.s32 %0,%3,%4,t;}"
        :"=l"(v):"r"(r),"r"(c),"r"(i),"r"(d),"l"(bias));
#endif
  return midE31A(lo32(v),hi32(v)<<1);
}
GF31 midE31M(GF31 z,GF31 w) {
  const i32 x=(i32)(z.x-M31),y=(i32)(z.y-M31),c=(i32)w.x,d=(i32)w.y;
#if EVEN31&16
  return U2(midE31D(x,c,-y,d),midE31D(x,d,y,c));
#else
  return U2(midE31D(x,c,y,-d),midE31D(x,d,y,c));
#endif
}
#endif
// Keep even residues between both multiplications and the butterfly.
// At the field boundary output the regular unsigned representation.
void apply502(GF31 *u,u32 x,u32 y,TrigGF31 trig,bool first,bool enter) {
  const u32 start=(4352+12800+((SPLIT_MID31&1)?((SPLIT_MID31&8)?328192:196608):0))*2;
#if SPLIT_MID31 & 8
  const u32 a=(x>>1)*4+(y&30)*512+(y&1)*2+(x&1);
  const u32 b=(y>>5)==11 ? 0 : x;
  ulong2 row;
  if(!first)row=TFLOAD(((const ulong2*)(trig+start+327680))+y);
#else
  const u32 a=x+512*(y&31);
  const u32 b=131072+x*(y>>5);
#endif
#pragma unroll
  for (u32 k=0;k<8;k++) {
#if SPLIT_MID31 & 8
    u32 i=a+k*16384;
    if(!first){
      const u64 halfRow=k<4 ? row.x : row.y;
      const u32 off=(u32)(halfRow>>((k&3)*16))&65535u;
      i=131072+b+4*off;
    }
#else
    const u32 i=first ? a+k*16384 : b+(16*k)*y;
#endif
#if SPLIT_MID31 & 4
    const GF31 a=enter ? U2(u[k].x<<1,u[k].y<<1) : u[k];
    const GF31 b=midE31M(a,TFLOAD(&trig[start+i]));
    u[k]=enter ? b : U2(b.x>>1,b.y>>1);
#else
    u[k]=scale31Cmul(u[k],TFLOAD(&trig[start+i]));
#endif
  }
}
#endif

void OVERLOAD middleMul(GF31 *u, u32 s, TrigGF31 trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

#if !MIDDLE_CHAIN31           // Read all trig values from memory

  for (u32 k = 1; k < MIDDLE; ++k) {
#if AMDGPU
    u[k] = cmulScaled(u[k], TFLOAD(&trig[MIDDLE_TRIG31_SCALED + s]));
#else
    WADD(k, TFLOAD(&trig[s]));
#endif
    s += SMALL_HEIGHT;
  }

#else

  // The powers of w (MIDDLE is 2, 4, 8 or 16): w^2 (and w^4, w^6 for MIDDLE 8) squared, w^3 cubed, w^5, w^7 as the pair w^6 * w, w^6 / w
  GF31 w = TFLOAD(&trig[s]);         // s / BIG_HEIGHT
  WADD(1, w);
  if (MIDDLE == 2) return;
  GF31 w2 = csqTrig(w), w3 = ccubeTrig(w2, w);
  WADD(2, w2);
  WADD(3, w3);
  if (MIDDLE == 4) return;
  if (MIDDLE == 8) {
    GF31 w4 = csqTrig(w2), w6 = csqTrig(w3), w5, w7;
    cmul_a_by_b_and_conjb(&w7, &w5, w6, w);
    WADD(4, w4);
    WADD(5, w5);
    WADD(6, w6);
    WADD(7, w7);
    return;
  }
  // MIDDLE == 16: a serial chain.  With u[16] live, computing the powers by squaring and pairing holds several at once and costs dozens of
  // registers (fftMiddleIn 100 -> 136 on sm_120).
  GF31 base = w3;
  for (u32 k = 4; k < MIDDLE; ++k) {
    base = cmul(base, w);
    WADD(k, base);
  }

#endif

}

#if PFA

// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN (GF31 section), w = the root of pfaRootOfUnity
void OVERLOAD pfaDftR(GF31 *a) {
#if PFA == 3
  fft3(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
}

// The inverse DFT (up to a factor PFA) is the forward one with its outputs 1..PFA-1 reversed
void OVERLOAD pfaIdftR(GF31 *a) {
  pfaDftR(a);
  for (u32 k = 1; k <= (PFA - 1) / 2; ++k) { SWAP(a[k], a[PFA - k]); }
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(GF31 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    GF31 r[PFA];
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The middle trig table for PFA, see genMiddleTrigGF31.  With w a root of order PFA_L (a row) and b < PFA_BH a binary line:
//   at 0:                            trig2[k] = w^k for k < PFA_BH
//   at PFA_BH:                       the middleMul twiddles of a row, w^(WIDTH*y*k) at (k - 1) * SMALL_HEIGHT + y for k < PFA_M2
//   at SMALL_HEIGHT * (2*PFA_M2 - 1): trig2[k] / PFA for k < PFA_BH (GF31, GF61:  fftMiddleOut's normalization, see pfaTwiddleInv)
//   at SMALL_HEIGHT * (MIDDLE - 1):  trig1[k] = w^(PFA_BH*k) for k < WIDTH
// The twiddle w^(x*b) between the width step and the middle step of a row:
#ifndef PFA_TABLE_IN
#define PFA_TABLE_IN 1
#endif
#ifndef PFA_TABLE_OUT
#define PFA_TABLE_OUT 1
#endif
#if PFA_TABLE31 && (WIDTH!=512 || SMALL_HEIGHT!=512 || (MIDDLE!=6 && MIDDLE!=7))
#error Incompatible PFA shape
#endif
GF31 pfaQuarter31(u32 x,u32 b,TrigGF31 trig,u32 inverse){
  u32 k=x*b,quarter=WIDTH*PFA_BH/4;
  GF31 a=TFLOAD(&trig[PFA_PRE31_OFFSET+2*WIDTH*PFA_BH+inverse*quarter+k%quarter]);
  u32 t=k/quarter;
  if(t&1)a=U2(M31-a.y,a.x);
  if(t&2)a=U2(M31-a.x,M31-a.y);
  return a;
}
GF31 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigGF31 trig) {
#if PFA_TABLE31 == 3 && PFA_TABLE_IN
  return pfaQuarter31(x,b,trig,0);
#elif PFA_TABLE31 && PFA_TABLE_IN
  return TFLOAD(&trig[PFA_PRE31_OFFSET+b*WIDTH+x]);
#else
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}
// pfaTwiddle times 1/PFA (fftMiddleOut's normalization) from the copy of trig2 times 1/PFA at SMALL_HEIGHT * (2 * PFA_M2 - 1)
GF31 OVERLOAD pfaTwiddleInv(u32 x, u32 b, TrigGF31 trig) {
#if PFA_TABLE31 == 3 && PFA_TABLE_OUT
  return pfaQuarter31(x,b,trig,1);
#elif PFA_TABLE31 && PFA_TABLE_OUT
  return TFLOAD(&trig[PFA_PRE31_OFFSET+WIDTH*PFA_BH+x*PFA_BH+b]);
#else
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF31 trig2inv = trig + SMALL_HEIGHT * (2 * PFA_M2 - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig2inv[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}

// The middle step of a row: radix-PFA_M2 on u[0..PFA_M2-1], then the twiddles w^(WIDTH*y*k), as fft_MIDDLE + middleMul of a
// stock MIDDLE=PFA_M2 transform.  On SWAP_XY'd data (fftMiddleOut) the same code computes the inverse, in reverse order.

#if SIX31 && CUDA_BACKEND && HAS_PTX>=1200 && PFA==3 && PFA_M2==2 && WIDTH==512 && SMALL_HEIGHT==512 && (PFA_BH%3)==1
#define SIX31_ON 1
u32 row31A(u32 a,u32 b) {
  u32 c;
  __asm("{.reg .u32 t; add.cc.u32 t,%1,%2; addc.u32 t,t,0; addc.u32 %0,t,0;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
u32 row31S(u32 a,u32 b) {
  u32 c;
  // (-1)+1=0. Splitting the constants this way makes ptxas
  // combine both subtractions of the same borrow in one IADD3.X.
  __asm("{.reg .u32 t; sub.cc.u32 t,%1,%2; subc.u32 t,t,4294967295; subc.u32 %0,t,1;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
void row31B(GF31 *a,GF31 *b) {
  const GF31 x=*a,y=*b;
  *a=U2(row31A(x.x,y.x),row31A(x.y,y.y));
  *b=U2(row31S(x.x,y.x),row31S(x.y,y.y));
}
// The odd inputs r and i lie in [-P,P]. The constants c and d are
// congruent to the twiddle, with equal parity and |c|+|d| <= P.
// Therefore the product plus P*2^31 is even, within [P,2^63).
u32 row31D(i32 r,i32 c,i32 i,i32 d) {
  u64 v;
  const u64 bias=(u64)M31<<31;
#if 0
  v=(u64)((i64)r*c+(i64)i*d+(i64)bias);
#else
  __asm("{.reg .s64 t; mad.wide.s32 t,%1,%2,%5; mad.wide.s32 %0,%3,%4,t;}"
        :"=l"(v):"r"(r),"r"(c),"r"(i),"r"(d),"l"(bias));
#endif
  return row31A(lo32(v),hi32(v)<<1);
}
GF31 row31M(GF31 z,GF31 w) {
  const i32 x=(i32)(z.x-M31),y=(i32)(z.y-M31),c=(i32)w.x,d=(i32)w.y;
#if SIX31&32
  return U2(row31D(x,c,-y,d),row31D(x,d,y,c));
#else
  return U2(row31D(x,c,y,-d),row31D(x,d,y,c));
#endif
}

GF31 row31Add(GF31 a,GF31 b) {
  return U2(row31A(a.x,b.x),row31A(a.y,b.y));
}
GF31 row31Sub(GF31 a,GF31 b) {
  return U2(row31S(a.x,b.x),row31S(a.y,b.y));
}
u32 row31TakeW(u32 a) {
#if SIX31 & 16
  const u64 w=1513477735u;
#else
  const u64 w=M31-1513477735u;
#endif
  const u64 z=a*w;
  return row31A(lo32(z),hi32(z)<<1);
}
void row31Tri(GF31 *u) {
  const GF31 a=u[0],b=u[2],c=u[4];
#if SIX31 & 16
  const GF31 d=row31Sub(b,c);
#else
  const GF31 d=row31Sub(c,b);
#endif
  const GF31 r=U2(row31TakeW(d.x),row31TakeW(d.y));
  u[0]=row31Add(a,row31Add(b,c));
  u[2]=row31Add(row31Sub(a,c),r);
  u[4]=row31Sub(row31Sub(a,b),r);
}
GF31 row31Twice(GF31 v) { return U2(v.x<<1,v.y<<1); }
GF31 row31Half(GF31 v) { return U2(v.x>>1,v.y>>1); }
GF31 row31Prepare(GF31 b){
  const bool m=((b.x^b.y)&1)!=0;
  const bool q=b.x+b.y>M31;
  return U2(b.x-((m?b.x>b.y:q)?M31:0u),b.y-((m?b.y>b.x:q)?M31:0u));
}
void row31Row6(GF31 *u,u32 x,u32 y,TrigGF31 trig,bool inverse,bool rotate) {
  const u32 sz=WIDTH*PFA_BH, off=PFA_PRE31_OFFSET+sz*5/2;
  const GF31 w=TFLOAD(&trig[off+sz*2+y]);
  if(!inverse){
#pragma unroll
    for(u32 m=0;m<2;++m) {
      const u32 b=y+SMALL_HEIGHT*m;
#if SIX31 & 4
      const GF31 coeff=TFLOAD(&trig[off+b*WIDTH+x]);
#elif SIX31 & 8
      const GF31 coeff=pfaTwiddle(x,b,trig);
#else
      const GF31 coeff=row31Prepare(pfaTwiddle(x,b,trig));
#endif
#pragma unroll
      for(u32 j=m;j<6;j+=2) {
#if (SIX31 & 8) && !(SIX31 & 4)
        u[j]=row31Twice(cmul(u[j],coeff));
#else
        u[j]=row31M(row31Twice(u[j]),coeff);
#endif
      }
    }
  } else {
#pragma unroll
    for(u32 j=0;j<6;++j)u[j]=row31Twice(u[j]);
#pragma unroll
    for(u32 j=1;j<6;j+=2)u[j]=row31M(u[j],w);
  }
  row31Tri(u); row31Tri(u+1);
#pragma unroll
  for(u32 j=0;j<6;j+=2)row31B(u+j,u+j+1);
  if (!inverse){
#pragma unroll
    for(u32 j=1;j<6;j+=2)u[j]=row31M(u[j],w);
#pragma unroll
    for(u32 j=0;j<6;++j)u[j]=row31Half(u[j]);
  }else{
#pragma unroll
    for(u32 m=0;m<2;++m){
      const u32 b=y+SMALL_HEIGHT*m;
      GF31 a[3]={u[m],u[m+4],u[m+2]};
      if(rotate)pfaRotate(a,b%3,false);
#if SIX31 & 4
      const GF31 coeff=TFLOAD(&trig[off+sz+x*PFA_BH+b]);
#elif SIX31 & 8
      const GF31 coeff=pfaTwiddleInv(x,b,trig);
#else
      const GF31 coeff=row31Prepare(pfaTwiddleInv(x,b,trig));
#endif
#pragma unroll
      for(u32 j=0;j<3;++j){
#if (SIX31 & 8) && !(SIX31 & 4)
        u[m+2*j]=cmul(row31Half(a[j]),coeff);
#else
        u[m+2*j]=row31Half(row31M(a[j],coeff));
#endif
      }
    }
  }
}
#endif
void OVERLOAD pfaRowMiddle(GF31 *u, u32 y, TrigGF31 trig, bool inverse) {
#if PFA_M2 > 1
  TrigGF31 mm = trig + PFA_BH;
  if (inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#endif
}

// fftMiddleIn for PFA: x is the width frequency, y the height position.  u[m] holds line pfaInIndex(m, y)*SMALL_HEIGHT + y
// (binary middle index m % PFA_M2), see pfaInIndex.  On output u[km + PFA_M2*k3] is row frequency k3, middle frequency km.
#if SCALE31_PFA && (PFA_TABLE31 != 1 || !PFA_TABLE_IN || !PFA_TABLE_OUT)
#error Scaled GF31 PFA requires the canonical full forward/inverse tables
#endif
void OVERLOAD pfaMiddleIn(GF31 *u, u32 x, u32 y, TrigGF31 trig) {
#if SIX31_ON && (SIX31 & 1)
  row31Row6(u,x,y,trig,false,false);
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF31 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
#if SCALE31_PFA & 1
    // The full host table is canonical. Double once and reuse for all seven rows.
#if GF31_CENTER & 4
    GF31 w2=centerPrep31(w);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=center31Cmul(u[m2+PFA_M2*j],w2);
#else
    GF31 w2=U2(w.x+w.x,w.y+w.y);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale31Cmul(u[m2+PFA_M2*j],w2);
#endif
#else
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF31 a[PFA];
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
#endif
}

// fftMiddleOut for PFA, the inverse of pfaMiddleIn on the SWAP_XY'd data of the inverse transform.  The binary parts of the
// inverse are forward transforms (conjugating a unit-circle root inverts it), but the root of unity of the radix-PFA is in Z/pZ
// and is its own conjugate, so the inverse radix-PFA is an explicit inverse DFT.  1/PFA is folded into the row twiddle
// (multiplying by an element of Z/pZ commutes with SWAP_XY), which leaves a power-of-two scale for the carry step to shift out.
void OVERLOAD pfaMiddleOut(GF31 *u, u32 x, u32 y, TrigGF31 trig, bool rotate) {
#if SIX31_ON && (SIX31 & 2)
  row31Row6(u,x,y,trig,true,rotate);
#else
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF31 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF31 w = pfaTwiddleInv(x, y + SMALL_HEIGHT * m2, trig);
#if SCALE31_PFA & 2
    // The full host table is canonical. Double once and reuse for all seven rows.
#if GF31_CENTER & 4
    GF31 w2=centerPrep31(w);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=center31Cmul(u[m2+PFA_M2*j],w2);
#else
    GF31 w2=U2(w.x+w.x,w.y+w.y);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale31Cmul(u[m2+PFA_M2*j],w2);
#endif
#else
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
#endif
}

#endif

void OVERLOAD middleMul2(GF31 *u, u32 x, u32 y, TrigGF31 trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  // First trig table comes after the MiddleMul trig table.  Second trig table comes after the first MiddleMul2 trig table.
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF31 trig2 = trig1 + WIDTH;
  // The first trig table can be shared with MiddleMul trig table if WIDTH = HEIGHT.
  if (WIDTH == SMALL_HEIGHT) trig1 = trig;

#if AMDGPU
  // The chain's table twiddles times 2 (see genMiddleTrigGF31 and cmulScaled)
  GF31 w2 = TFLOAD(&trig1[MIDDLE_TRIG31_SCALED + x]);         // x / (MIDDLE * WIDTH)
  u32 desired_root = x * y;
  GF31 base = cmulScaled(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[MIDDLE_TRIG31_SCALED + desired_root / SMALL_HEIGHT]));
#else
  GF31 w = TFLOAD(&trig1[x]);         // x / (MIDDLE * WIDTH)
  u32 desired_root = x * y;
  GF31 base = cmul(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[desired_root / SMALL_HEIGHT]));
#endif

  WADD(0, base);
  for (u32 k = 1; k < MIDDLE; ++k) {
#if AMDGPU
    base = cmulScaled(base, w2);
#else
    base = cmul(base, w);
#endif
    WADD(k, base);
  }
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local Z31 *lds, GF31 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
  if (MIDDLE <= 16) {
    // Diagonal addressing, conflict-free at the default IN_SIZEX/OUT_SIZEX (see middleShuffleIdx)
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local Z31 *p1 = lds + p1idx;
    local Z31 *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
#if INPLACE && H7_X31
    // The second source column equals this thread's first destination.
    // Each thread alone owns all MIDDLE rows there. Swapping p1 and p2
    // transposes in the other direction and saves the middle barrier.
    for (int i = 0; i < MIDDLE; ++i) { p2[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p1[workgroupSize * i]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  } else {
    // Half the LDS of the MIDDLE <= 16 case (as the FP64 version above MIDDLE=8): each component in two passes of half the elements.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local Z31 *p1 = lds + p1idx;
    local Z31 *p2 = lds + p2idx;
    const u32 nh = (MIDDLE + 1) / 2;
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].x; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * (i - nh)]; }
    bar();
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].y = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].y; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * (i - nh)]; }
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global GF31 *out, GF31 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place 16x16 transpose during fftMiddleIn/Out

// All middle rows are written before the barrier, so a row permutation
// can be encoded in LDS addresses instead of a register select network.
void middleShuffleTile31(local GF31 *lds, GF31 *u, bool rotate, u32 heightPos) {
  u32 p1,p2; middleShuffleIdx((INPLACE_TILE31*INPLACE_TILE31),INPLACE_TILE31,&p1,&p2);
#if NTT_PARITY_TILE(NTT_TRANSPOSE31)
  // The read index of phase 0 becomes this lane's write index in phase 1.
  // Other lanes own different columns, so no inter-phase overwrite can
  // race a pending read. Each parity class is closed under pfaInIndex.
  const u32 tileArea = INPLACE_TILE31 * INPLACE_TILE31;
  for (u32 parity = 0; parity < 2; ++parity) {
    const u32 writeIndex = parity ? p2 : p1;
    const u32 readIndex = parity ? p1 : p2;
    for (u32 j = 0; j < MIDDLE / 2; ++j) {
      const u32 i = 2 * j + parity;
      const u32 row = rotate ? MIDDLE_IN_INDEX(i, heightPos) / 2 : j;
      lds[row * tileArea + writeIndex] = u[i];
    }
    bar();
    for (u32 j = 0; j < MIDDLE / 2; ++j) u[2 * j + parity] = lds[j * tileArea + readIndex];
  }
#else
  for (u32 i=0;i<MIDDLE;++i) {
    u32 row=rotate ? MIDDLE_IN_INDEX(i,heightPos) : i;
    lds[row*(INPLACE_TILE31*INPLACE_TILE31)+p1]=u[i];
  }
  bar();
  for (u32 i=0;i<MIDDLE;++i) u[i]=lds[i*(INPLACE_TILE31*INPLACE_TILE31)+p2];
#endif
}

#ifndef XBUF31
#define XBUF31 1
#endif
void OVERLOAD middleShuffle(local GF31 *lds, GF31 *u) {
#if XBUF31 > 1
  // Each chunk reads the inverse permutation of the one it writes.
  // Its reader is the *only* writer of this slot in the next chunk.
  // No read-complete barrier is required, including for a partial tail.
  const u32 n=INPLACE_TILE31,area=n*n;
  const u32 x=get_local_id(0)%n,y=get_local_id(0)/n;
  const u32 a=(x*n+y)^x,b=(y*n+x)^y;
#pragma unroll
  for(u32 j=0;j<MIDDLE;j+=XBUF31) {
    const u32 w=((j/XBUF31)&1)?b:a,r=((j/XBUF31)&1)?a:b;
#pragma unroll
    for(u32 k=0;k<XBUF31;++k) if(j+k<MIDDLE)lds[k*area+w]=u[j+k];
    bar();
#pragma unroll
    for(u32 k=0;k<XBUF31;++k) if(j+k<MIDDLE)u[j+k]=lds[k*area+r];
  }
#else
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE31;
  u32 x = me % INPLACE_TILE31;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE31 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE31 + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE31 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE31 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE31 + y ^ x];
  }
#endif
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

void OVERLOAD fft2(GF61* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(GF61 *u) {
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 16
  fft16(u);
#elif PFA
  // Not used: PFA's radix-PFA is done by pfaMiddleIn / pfaMiddleOut
#else
#error UNRECOGNIZED MIDDLE
#endif
}

// Where genMiddleTrigGF61 stores the scaled Karatsuba terms of the middleMul and middleMul2 twiddles (not PFA):  the entry of trig[k] is at
// trig[MIDDLE_TRIG61_SCALED + k]
#define MIDDLE_TRIG61_SCALED (SMALL_HEIGHT * MIDDLE + WIDTH)
#define MIDDLE_TRIG61_B4 (MIDDLE_TRIG61_SCALED + SMALL_HEIGHT * (MIDDLE - 1) + WIDTH)
// Not at MIDDLE >= 16 with INPLACE=0:  there the larger table costs more than the shorter cmuls save (RX 7900 XTX); in place it pays
#define MIDDLE_SCALED61 (AMDGPU && !(MIDDLE_KERNEL && MIDDLE >= 16 && INPLACE == 0))

#if SPLIT_MID61
#if !CUDA_BACKEND || HAS_PTX < 1200 || WIDTH != 512 || SMALL_HEIGHT != 512 || MIDDLE != 8 || PFA
#error Unsupported split geometry
#endif
// W = 512*512*8. For fixed x,y and a middle DFT from k to l,
// shift the scalar omega^(x*(y-y0)) across that DFT, y0=y mod 32.
// A[k] = omega^(x*(512*k+y0)), B[l] = omega^(32*(x*(y/32)+16*y*l)).
// Tables contain 512*32*8 and W/32 complex constants.
#define SPLIT_OFFSET61 (3*(SMALL_HEIGHT*(MIDDLE-1)+WIDTH)+SMALL_HEIGHT)
u64 mac499(int a,int b,u64 c) {
#if SPLIT_MID61 & 16
  return (u64)((i64)a*b)+c;
#else
  u64 v;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(a),"r"(b),"l"(c));
  return v;
#endif
}
GF61 term499(int a,int h,int s,int t,GF61 z) {
  return U2(mac499(a,s>>1,mac499(h,t,z.x)),mac499(a,t,mac499(h,s,z.y)));
}
u64 red499(GF61 v, u32 one) {
  u64 d=mac499(hi32(v.y),one+one,v.x),r;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(r):"r"(lo32(v.y)),"r"(one<<30),"l"(d));
  return modM61(r);
}
GF61 mul499(GF61 u, GF61 w) {
  // a+2^31 h times s/2 + 2^30 t. Tables store twice the
  // centered low limb. D + 2^30 C is reduced with 2^62 = 2.
  const int a=lo32(u.x)&0x7fffffff, b=lo32(u.y)&0x7fffffff;
  const int h=(int)(u.x>>31), j=(int)(u.y>>31);
  const int s=lo32(w.x), t=hi32(w.x), v=lo32(w.y), w1=hi32(w.y);
  const GF61 bias=U2(3*M61,(u64)0);
  u32 one;__asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
#if SPLIT_MID61 & 2
  const GF61 common=term499(a-b,h-j,v,w1,bias);
  const GF61 re=term499(a,h,s-v,t-w1,common),im=term499(b,j,s+v,t+w1,common);
#elif SPLIT_MID61 & 4
  const GF61 sub=term499(b,j,v,w1,U2(0-3*M61,(u64)0));
  const GF61 re=term499(a,h,s,t,U2(0-sub.x,0-sub.y));
  const GF61 im=term499(b,j,s,t,term499(a,h,v,w1,bias));
#else
  const GF61 re=term499(a,h,s,t,term499(-b,-j,v,w1,bias));
  const GF61 im=term499(b,j,s,t,term499(a,h,v,w1,bias));
#endif
  return U2(red499(re,one),red499(im,one));
}
void apply499(GF61 *u,u32 x,u32 y,TrigGF61 trig,bool first) {
#if SPLIT_MID61 & 8
  const u32 a=(x>>1)*4+(y&30)*512+(y&1)*2+(x&1);
  const u32 b=(y>>5)==11 ? 0 : x;
  ulong2 row;
  if(!first)row=TFLOAD(((const ulong2*)(trig+SPLIT_OFFSET61+327680))+y);
#else
  const u32 a=x+512*(y&31);
  const u32 b=131072+x*(y>>5);
#endif
#pragma unroll
  for (u32 k=0;k<8;k++) {
#if SPLIT_MID61 & 8
    u32 i=a+k*16384;
    if(!first){
      const u64 halfRow=k<4 ? row.x : row.y;
      const u32 off=(u32)(halfRow>>((k&3)*16))&65535u;
      i=131072+b+4*off;
    }
#else
    const u32 i=first ? a+k*16384 : b+(16*k)*y;
#endif
    u[k]=mul499(u[k],TFLOAD(&trig[SPLIT_OFFSET61+i]));
  }
}
#endif

void OVERLOAD middleMul(GF61 *u, u32 s, TrigGF61 trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

#if !MIDDLE_CHAIN61           // Read all trig values from memory

  // Left to itself ROCm keeps this loop and the one in middleMul2 rolled at MIDDLE=16, which puts u[] in scratch
  #pragma unroll
  for (u32 k = 1; k < MIDDLE; ++k) {
#if MIDDLE_SCALED61
    u[k] = cmulScaled(u[k], TFLOAD(&trig[MIDDLE_TRIG61_B4 + s]), TFLOAD(&trig[MIDDLE_TRIG61_SCALED + s]));
#else
    WADD(k, TFLOAD(&trig[s]));
#endif
    s += SMALL_HEIGHT;
  }

#else

  // The powers of w (MIDDLE is 2, 4, 8 or 16): w^2 (and w^4, w^6 for MIDDLE 8) squared, w^3 cubed, w^5, w^7 as the pair w^6 * w, w^6 / w
  GF61 w = TFLOAD(&trig[s]);         // s / BIG_HEIGHT
  WADD(1, w);
  if (MIDDLE == 2) return;
  GF61 w2 = csqTrig(w), w3 = ccubeTrig(w2, w);
  WADD(2, w2);
  WADD(3, w3);
  if (MIDDLE == 4) return;
  if (MIDDLE == 8) {
    GF61 w4 = csqTrig(w2), w6 = csqTrig(w3), w5, w7;
    cmul_a_by_b_and_conjb(&w7, &w5, w6, w);
    WADD(4, w4);
    WADD(5, w5);
    WADD(6, w6);
    WADD(7, w7);
    return;
  }
  // MIDDLE == 16: a serial chain.  With u[16] live, computing the powers by squaring and pairing holds several at once and costs dozens of
  // registers (fftMiddleIn 100 -> 136 on sm_120).
  GF61 base = w3;
  for (u32 k = 4; k < MIDDLE; ++k) {
    base = cmul(base, w);
    WADD(k, base);
  }

#endif

}

#if PFA

// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN (GF61 section), w = the root of pfaRootOfUnity
void OVERLOAD pfaDftR(GF61 *a) {
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 25
  fft25(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
}

// The inverse DFT (up to a factor PFA) is the forward one with its outputs 1..PFA-1 reversed
void OVERLOAD pfaIdftR(GF61 *a) {
  pfaDftR(a);
  for (u32 k = 1; k <= (PFA - 1) / 2; ++k) { SWAP(a[k], a[PFA - k]); }
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(GF61 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    GF61 r[PFA];
#if HAS_ASM && PFA >= 9    // Select values, not addresses: else LLVM loads a[] at a selected index, which keeps a[] in scratch
    for (u32 i = 0; i < PFA; ++i) { OPAQUE(a[i].x); OPAQUE(a[i].y); }
#endif
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The middle trig table for PFA, see genMiddleTrigGF61.  With w a root of order PFA_L (a row) and b < PFA_BH a binary line:
//   at 0:                            trig2[k] = w^k for k < PFA_BH
//   at PFA_BH:                       the middleMul twiddles of a row, w^(WIDTH*y*k) at (k - 1) * SMALL_HEIGHT + y for k < PFA_M2
//   at SMALL_HEIGHT * (2*PFA_M2 - 1): trig2[k] / PFA for k < PFA_BH (GF31, GF61:  fftMiddleOut's normalization, see pfaTwiddleInv)
//   at SMALL_HEIGHT * (MIDDLE - 1):  trig1[k] = w^(PFA_BH*k) for k < WIDTH
// The twiddle w^(x*b) between the width step and the middle step of a row:
#ifndef PFA_TABLE_IN
#define PFA_TABLE_IN 1
#endif
#ifndef PFA_TABLE_OUT
#define PFA_TABLE_OUT 1
#endif
#if (PFA_TABLE61 || PFA_DEFER61 || SCALE61_PFA) && (WIDTH!=512 || SMALL_HEIGHT!=512 || (MIDDLE!=6 && MIDDLE!=7 && MIDDLE!=9))
#error Incompatible PFA shape
#endif

#if WIDE_MID && CUDA_BACKEND && HAS_PTX>=1200 && WIDTH==512 && SMALL_HEIGHT==512 && (MIDDLE==6 || MIDDLE==7 || MIDDLE==9)
#define WIDE_MID_OK 1
// b = s+2^30 t, balanced within +/-2^29 and +/-2^30.
// a = x+2^32 h, so ab=D+2^30 C where
// D=xs+2ht, C=xt+4hs. For the two successive terms the
// diagonal is bounded by 2.5*2^61 and |C| by 3.5*2^61.
u64 wmStep(i32 x,i32 y,u64 z){
  u64 v;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(x),"r"(y),"l"(z));
  return v;
}
GF61 wmProduct(u64 a,u64 b,GF61 z){
  const i32 x=(i32)a,h=(i32)hi32(a+0x80000000ull);
  const i32 s=(i32)b,t=hi32(b);
#if WIDE_MID&4
  const u64 d=wmStep(x,s,wmStep(h,(u32)t*2u,z.x));
  const u64 c=wmStep(h,(u32)s*4u,wmStep(x,t,z.y));
#else
  const u64 d=wmStep(h,(u32)t*2u,wmStep(x,s,z.x));
  const u64 c=wmStep(x,t,wmStep(h,(u32)s*4u,z.y));
#endif
  return U2(d,c);
}
u64 wmFinish(GF61 r,u32 one){
  const u64 v=wmStep(hi32(r.y),one+one,r.x);
  u64 z;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(z):"r"(lo32(r.y)),"r"(one<<30),"l"(v));
  return modM61(z);
}
GF61 wmCmul(GF61 a,u64 b,GF61 pre) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const GF61 z=wmProduct(a.x+a.y,b,U2(3*M61,(u64)0));
  return U2(wmFinish(wmProduct(a.y,pre.y,z),one),wmFinish(wmProduct(a.x,pre.x,z),one));
}
u64 wmPack(u64 b) {
  if(b>=M61)b-=M61;
  const u64 a=b>=((1ull<<60)-(1ull<<29))?b-M61:b;
  const u32 s=(i32)(lo32(a)<<2)>>2;
  return make_u64((u32)((a+(1ull<<29))>>30),s);
}
#endif


#if PACK322
#define OFF363 524288
#else
#define OFF363 0
#endif

#ifndef FOLD421
#define FOLD421 0
#endif
#if FOLD421 || (SHARE767&3072)
// For a middle coefficient (s+2^30*t)+i*(u+2^30*v) the scalar
// products as+ht and bu+kv lie in intervals centered on A*2^60
// and B*2^60 respectively. Bias D by P+(B-A)*2^60 and C by
// -(B-A)*2^30 so D+2^30*C is unchanged mod P. The imaginary
// part has the same C correction and a D correction lower by B*P.
// For the checked roots 0<=D+2*hi_s(C)+lo_u(C)*2^30<4P.
// Consume these representatives directly in the first FFT8 butterfly.
struct Center421 { GF61 z; u64 shift; };
Center421 center421(int sx,int tx,int sy,int ty) {
  const int A=1-int((u32)sx>>31)-int((u32)tx>>31);
  const int B=1-int((u32)sy>>31)-int((u32)ty>>31);
#if RAW_MIDDLE61==2
  // The two edge roots with tx=-2^30 need a quarter-P offset to
  // keep the three products in the next butterfly's input interval.
  // It cancels exactly between D and 2^30*C.
  const int x=2*(B-A)+int(tx==-(1<<30));
  const u64 d=M61+((u64)x<<59), c=0-((u64)x<<29);
#else
  const int x=B-A;
  const u64 d=M61+((u64)x<<60), c=0-((u64)x<<30);
#endif
  const u64 shift=make_u64((u32(-B)<<29)-(B<0),(u32)B);
  return {U2(d,c),shift};
}
u64 lazy421(GF61 z,u32 one){
  u64 p,v;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(p):"r"(hi32(z.y)),"r"(one+one),"l"(z.x));
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(z.y)),"r"(one<<30),"l"(p));
  return v;
}
#endif
#if MID361 && PFA_M2==1 && (PFA==7 || PFA==9) && WIDTH==512 && SMALL_HEIGHT==512 && CUDA_BACKEND && HAS_PTX>=1200
#define ACTIVE361 1
#ifndef MIDOUT_FOLD61
#define MIDOUT_FOLD61 0
#endif
#ifndef SHARE767
#define SHARE767 0
#endif
#define BASE361 (PFA_PRE61_OFFSET+9*131072)
#if SHARE767
#if PFA!=9 || MID361!=1 || !MIDOUT_FOLD61 || RAW_MIDDLE61 || CUBE386 || FOLD421 || PFA_M2_UNROLL
#error Invalid shared radix-9 middle
#endif
// Use the symmetry in W^(x*y). The inverse indexes in the other
// orientation, so both sets of warp reads stay contiguous.
GF61 sharedRoot767(TrigGF61 t,u32 yz){
  const u32 x=yz&511,y=yz>>9;
#if SHARE767&32
  const u32 pred=(x>>3)>=(y>>3);
  const u32 hi=pred?x:y,lo=pred?y:x;
  const u32 z=hi>>3;
  const u32 p=(z*(z+1)/2+(lo>>3))*64+(lo&7)*8+(hi&7);
#elif SHARE767&64
  const u32 k=x*y;
  const u32 p=k&65535;
#else
  const u32 p=yz;
#endif
  const u32 slot=BASE361+524288+p;
#if SHARE767&16
  GF61 v=t[slot];
#elif SHARE767&8
  GF61 v=TSLOAD(&t[slot]);
#else
  GF61 v=TFLOAD(&t[slot]);
#endif
#if SHARE767&64
  // The fixed generator used by genMiddleTrig gives W^65536=i.
  const u64 a=(k&65536)?v.y:v.x,b=(k&65536)?v.x:v.y;
  const u32 negX=((k>>16)^(k>>17))&1u,negY=(k>>17)&1u;
#if (SHARE767&3)==3
  return U2(negX?M61-a:a,negY?M61-b:b);
#else
  const u32 ax=lo32(a)&~1u,ay=lo32(b)&~1u;
  const u32 hx=hi32(a),hy=hi32(b);
  return U2((u64)(negX?0u-ax:ax)|((u64)(negX?0u-hx:hx)<<32),
            (u64)(negY?0u-ay:ay)|((u64)(negY?0u-hy:hy)<<32));
#endif
#else
  return v;
#endif
}
u64 packed767(u64 x){
  const u64 r=x-(((x+(1ull<<29))>>60)?M61:0);
  const u32 a=(u32)((int)(lo32(r)<<2)>>1);
  return (u64)a | ((r+(1ull<<29))>>30<<32);
}
u64 unpack767(u64 x){
  const u64 v=M61+((i64)(int)lo32(x)>>1)+((u64)(int)hi32(x)<<30);
  return min(v,v-M61);
}
#endif
#if CUBE386
#define INV386 524288
#else
#define INV386 262144
#endif
// A=a+2^31*h, T=s+2^30*t, so AT=(a*s+h*t)+2^30*(a*t+2*h*s).
// The root has two signed limbs stored as (2s,t). Take the sum and
// difference of these limbs without normalization, even for PFA-scaled roots.
// Common term = (u-v)*imag. Store D and C as u64 accumulators.
u64 step361(int a,int b,u64 c) {
#if MID361&16
  return (u64)((i64)a*b)+c;
#else
  u64 v;
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(v) : "r"(a),"r"(b),"l"(c));
  return v;
#endif
}
GF61 dp361(int a,int h,int s,int t,GF61 z) {
#if MID361&8
  const u64 d=step361(h,t,step361(a,s>>1,z.x));
  const u64 c=step361(h,s,step361(a,t,z.y));
#else
  const u64 d=step361(a,s>>1,step361(h,t,z.x));
  const u64 c=step361(a,t,step361(h,s,z.y));
#endif
  return U2(d,c);
}
u64 fin361(GF61 z,u32 one){
#if MID361&32
  return modM61(z.x+2*(u64)((i64)z.y>>32)+((u64)lo32(z.y)<<30));
#else
  u64 p=step361(hi32(z.y),one+one,z.x),v;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(z.y)),"r"(one<<30),"l"(p));
  return modM61(v);
#endif
}

// For weak results the final D+bP is in (2^33,3P-2^33). |C| < 3P.
// Split at 31 bits so C*2^30 adds < P apart from the small signed quotient.
u64 end361(GF61 v,u32 one) {
  const int lo=lo32(v.y)&0x7fffffff;
  const u64 high=(u64)((i64)v.y>>31);
#if MID361&32
  return v.x+high+((u64)lo<<30);
#elif MID361&64
  return step361(lo,one<<30,v.x)+high;
#else
  return step361(lo,one<<30,v.x+high);
#endif
}
void vec361(GF61* u,GF61 w,bool inverse) {
  u32 one;__asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const int sx=lo32(w.x)&~1u,tx=hi32(w.x),sy=lo32(w.y)&~1u,ty=hi32(w.y);
  const u64 bx=(1+(lo32(w.x)&1u))*M61,by=(1+(lo32(w.y)&1u))*M61;
  const bool weak=(((MID361&4) || (SHARE767&4)) && inverse && PFA==9 && MIDOUT_FOLD61) ||
                  (!inverse && (SHARE767&512));
#if MID361&128
  const bool center=weak || (MID361&256);
#else
  const bool center=false;
#endif
#pragma unroll
  for(int j=0;j<PFA;++j) {

    // For 0<=z<8P, z*2^(31+q) = a+2^31 h mod P.
    // The final fold and this rotation share the same shifts.
    // The DC phases survive the row permutation since the inverse
    // defers the row offset to the transposed store.
#if RAW_MIDDLE61 || (SHARE767&4096)
    const u64 x=u[j].x,y=u[j].y;
#if SHARE767&4096
#if (SHARE767&3911)!=3329
#error Unlinked raw middle
#endif
    // r = a + 2^31 h = 2^(31+d) x (mod P) even when x
    // includes all three top bits that normally get folded.
#if (SHARE767>>13)>0 && (SHARE767>>13)<=3
#if PACK322
    const int phase454=j%3?0:((SHARE767>>13)==3?11:(SHARE767>>13)==2?12:8);
#else
    const int phase454=j%3?0:8;
#endif
#else
    const int phase454=(SHARE767>>13)&7;
#endif
#elif PFA==9
    const int phase454=j%3?0:(BACK383?8:12);
#elif BACK384
    const int phase454=0;
#else
    const int phase454=j?0:7;
#endif
    const int a=(x>>(30-phase454))&0x7fffffffu,b=(y>>(30-phase454))&0x7fffffffu;
    const int h=((lo32(x)<<phase454)&0x3fffffffu)+(int)(hi32(x)>>(29-phase454));
    const int k=((lo32(y)<<phase454)&0x3fffffffu)+(int)(hi32(y)>>(29-phase454));
#else
    const int a=center ? ((int)(lo32(u[j].x)<<1))>>1 : (int)(lo32(u[j].x)&0x7fffffff);
    const int b=center ? ((int)(lo32(u[j].y)<<1))>>1 : (int)(lo32(u[j].y)&0x7fffffff);
    const int h=(u[j].x+(center?(1ull<<30):0))>>31;
    const int k=(u[j].y+(center?(1ull<<30):0))>>31;

#endif
    const GF61 base=center ? U2(M61+(1ull<<60),(u64)0-(1ull<<30)) :
                    U2(weak?bx:3*M61,(u64)0);
#if FOLD421 || (SHARE767&3072)
    if(((FOLD421 && (inverse || (FOLD421&2)!=0)) ||
        (inverse ? (SHARE767&2048) : (SHARE767&1024))) && !center){
      const Center421 t=center421(sx,tx,sy,ty);
      const GF61 z=dp361(a-b,h-k,sy,ty,t.z);
      const GF61 p=dp361(a,h,sx-sy,tx-ty,z);
      const GF61 q=dp361(b,k,sx+sy,tx+ty,U2(z.x+t.shift,z.y));
      u[j]=U2(lazy421(p,one),lazy421(q,one));
      continue;
    }
#endif
    const GF61 z=dp361(a-b,h-k,sy,ty,base);
    const GF61 p=dp361(a,h,sx-sy,tx-ty,z);
    const GF61 q=dp361(b,k,sx+sy,tx+ty,U2(z.x+(weak&&!center?by-bx:0),z.y));
    if(weak) u[j]=U2(end361(p,one),end361(q,one));
    else if(center) u[j]=U2(modM61(end361(p,one)),modM61(end361(q,one)));
    else u[j]=U2(fin361(p,one),fin361(q,one));
  }
}
#endif

#if MID354 && WIDE_MID_OK && PFA==3 && PFA_M2==2 && WIDTH==512 && SMALL_HEIGHT==512
#define ACTIVE354 1
// A=a+2^31*h, T=s+2^30*t, so AT=(a*s+h*t)+2^30*(a*t+2*h*s).
// The root has two signed limbs stored as (2s,t). Take the sum and
// difference of these limbs without normalization, even for 1/3-scaled roots.
// Common term = (u-v)*imag. Store D and C as u64 accumulators.
u64 step354(int a,int b,u64 c) {
#if MID354&16
  return (u64)((i64)a*b)+c;
#else
  u64 v;
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(v) : "r"(a),"r"(b),"l"(c));
  return v;
#endif
}
GF61 dp354(int a,int h,int s,int t,GF61 z) {
#if MID354&8
  const u64 d=step354(h,t,step354(a,s>>1,z.x));
  const u64 c=step354(h,s,step354(a,t,z.y));
#else
  const u64 d=step354(a,s>>1,step354(h,t,z.x));
  const u64 c=step354(a,t,step354(h,s,z.y));
#endif
  return U2(d,c);
}
u64 fin354(GF61 z,u32 one){
#if MID354&32
  return modM61(z.x+2*(u64)((i64)z.y>>32)+((u64)lo32(z.y)<<30));
#else
  u64 p=step354(hi32(z.y),one+one,z.x),v;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(z.y)),"r"(one<<30),"l"(p));
  return modM61(v);
#endif
}
void vec354(GF61* u,GF61 w,bool weak) {
  u32 one;__asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  int sx=lo32(w.x),tx=hi32(w.x),sy=lo32(w.y),ty=hi32(w.y);
#pragma unroll
  for(int j=0;j<6;j+=2) {

#if RAW_MIDDLE61
    const u64 x=u[j].x,y=u[j].y;
    const int a=weak?((x>>30)&0x7fffffffu):(lo32(x)&0x7fffffffu);
    const int b=weak?((y>>30)&0x7fffffffu):(lo32(y)&0x7fffffffu);
    const int h=weak?((lo32(x)&0x3fffffffu)+(hi32(x)>>29)):x>>31;
    const int k=weak?((lo32(y)&0x3fffffffu)+(hi32(y)>>29)):y>>31;
#else
    const int a=lo32(u[j].x)&0x7fffffff, h=u[j].x>>31;
    const int b=lo32(u[j].y)&0x7fffffff, k=u[j].y>>31;

#endif
#if FOLD421
    if(weak){
      const Center421 t=center421(sx,tx,sy,ty);
      const GF61 z=dp354(a-b,h-k,sy,ty,t.z);
      const GF61 p=dp354(a,h,sx-sy,tx-ty,z);
      const GF61 q=dp354(b,k,sx+sy,tx+ty,U2(z.x+t.shift,z.y));
      u[j]=U2(lazy421(p,one),lazy421(q,one));
      continue;
    }
#endif
    const GF61 z=dp354(a-b,h-k,sy,ty,U2(3*M61,(u64)0));
    const GF61 p=dp354(a,h,sx-sy,tx-ty,z), q=dp354(b,k,sx+sy,tx+ty,z);
    u[j]=U2(fin354(p,one),fin354(q,one));
  }
}
#define BASE354 (PFA_PRE61_OFFSET+11*262144)
#if CUBE385
#if CUBE385 <= 3
#define SPAN385 (512*1024)
#elif CUBE385 == 4
#define SPAN385 (512*512)
#elif CUBE385 == 5
#define SPAN385 (512*256)
#elif CUBE385 == 6
#define SPAN385 (512*1536)
#else
#error CUBE385 out of range
#endif
// Negate the two signed limbs independently. An ordinary 64-bit
// negation would borrow across the limb boundary.
u64 neg385(u64 a) {
  return (0u-lo32(a))|((u64)(0u-hi32(a))<<32);
}
GF61 lookup385(TrigGF61 trig,u32 x,u32 y,u32 m,bool inverse) {
#if CUBE385==4 || CUBE385==5
  const u32 t=x*(y+512*m), q=t>>17;
  GF61 a=TFLOAD(&trig[BASE354+(t&(SPAN385-1))]);
#if CUBE385==5
  if(q&1)a=U2(neg385(a.y),a.x);
#endif
  if(q&2)a=U2(neg385(a.x),neg385(a.y));
  return a;
#else
  // Lower half is exactly symmetric. For the upper half we
  // can use the same entries from opposite directions or add
  // a transposed copy. Tiling keeps the two orientations local.
  u32 j=(inverse&&!m)?x*512+y:y*512+x;
  if(m){
#if CUBE385==2
    j=(y>>3)*4096+(x>>3)*64+(y&7)*8+(x&7);
#elif CUBE385==3
    j=x*512+y;
#elif CUBE385==6
    if(inverse)j=262144+x*512+y;
#endif
    j+=262144;
  }
  return TFLOAD(&trig[BASE354+j]);
#endif
}
#else
#define SPAN385 (2*512*1024)
#endif

#endif
#if SIX61 && (!(SIX61 & 4) || WIDE_MID_OK) && CUDA_BACKEND && HAS_PTX>=1200 && PFA==3 && PFA_M2==2 && WIDTH==512 && SMALL_HEIGHT==512 && (PFA_BH%3)==1
#define SIX61_ON 1
// Bind a 3-point transform to the binary row butterfly before
// reducing. The two dimensions commute once the row twiddle
// is moved to its outside edge. Outputs are unsigned bit patterns
// of possibly negative sums until the last, biased reduction.

#if TRI426 && (!FOLD421 || !ACTIVE354)
#error Signed edge twiddles are required
#endif
#if TRI426
// c=636260618972345636=s+2^29*t and (-c)^3=1 mod P.
// For a=x+2^32*h, ac=(xs+ht)+2^29*(xt+8hs) mod P.
// Here 0<=a<=3P+7. The unsigned partial sums fit in u64.
u64 mul426(u32 a,u32 b,u64 c){
  u64 v;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(a),"r"(b),"l"(c));
  return v;
}
u64 factor426(u64 a,u32 one) {
  const u32 x=lo32(a), h=hi32(a);
  const u32 s=308983076,t=1185127755;
  const u64 d=mul426(x,s,mul426(h,t,0));
  const u64 f=mul426(x,t,mul426(h,8*s,0));
#if PACK322
  return mul426(hi32(f),one,mul426(lo32(f),one<<29,d));
#else
  return mul426(lo32(f),one<<29,mul426(hi32(f),one,d));
#endif
}
#endif
void weakTri61(GF61 *a) {
#if TRI426
  u32 one;__asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const GF61 x=a[0],y=a[2],z=a[4];
  const GF61 d=z+U2(2*M61,2*M61)-y;
  const GF61 r=U2(factor426(d.x,one),factor426(d.y,one));
#else
  const u64 c=(M61-1669582390241348315ull)<<3;
  const GF61 d=a[4]+U2(2*M61,2*M61)-a[2];
  const GF61 r=U2(scale61Fold(mul64(d.x,c)),scale61Fold(mul64(d.y,c)));
  const GF61 x=a[0],y=a[2],z=a[4];
#endif
  a[0]=x+y+z;
  a[2]=x-z+r;
  a[4]=x-y-r;
}
void mergeTri61(GF61 *u,bool back451) {
  weakTri61(u);
  weakTri61(u+1);
#pragma unroll
  for(u32 j=0;j<3;++j){
#if TRI426
    const u64 sb=(j==0?0u:j==1?1u:7u)*M61;
#else
    const u64 sb=(j==0?0u:j==1?2u:6u)*M61;
#endif
    const GF61 a=u[j*2],b=u[j*2+1];

#if RAW_MIDDLE61
#if SIX61 & 16
    const GF61 d=a+U2(4*M61,4*M61);
    u[j*2]  =(d+(b+U2(sb-4*M61,sb-4*M61)));
    u[j*2+1]=(d-b);
#else
    u[j*2]  =(a+b+U2(sb,sb));
    u[j*2+1]=(a-b+U2(4*M61,4*M61));
#endif
    if(!back451)u[j*2]=modM61(u[j*2]);
#else
#if SIX61 & 16
    const GF61 d=a+U2(4*M61,4*M61);
    u[j*2]  =modM61(d+(b+U2(sb-4*M61,sb-4*M61)));
    u[j*2+1]=modM61(d-b);
#else
    u[j*2]  =modM61(a+b+U2(sb,sb));
    u[j*2+1]=modM61(a-b+U2(4*M61,4*M61));
#endif
#endif

  }
}
void edgeTri61(GF61 *u,u32 y,TrigGF61 trig,bool weak) {
#if ACTIVE354 && (MID354&4)
  #if RAW_MIDDLE61
  vec354(u+1,TFLOAD(&trig[BASE354+SPAN385+y+(weak?512:0)]),weak);
#else
  vec354(u+1,TFLOAD(&trig[BASE354+SPAN385+y]),weak);
#endif
  return;
#endif
  const GF61 w=TFLOAD(&trig[PFA_BH+y]);
#if UM61_ON
#pragma unroll
  for(u32 j=1;j<6;j+=2) u[j]=umTwiddle(u[j],w);
#elif SIX61 & 4
  const u64 bx=wmPack(w.x);
  const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
  for(u32 j=1;j<6;j+=2)u[j]=wmCmul(u[j],bx,pre);
#elif SIX61 & 8
  const u64 wp=w.y+M61-w.x, wn=2*M61-w.x-w.y;
  const GF61 b=U2(w.x<<3,(u64)0);
  const GF61 pre=U2(min(wp,wp-M61)<<3,min(wn,wn-M61)<<3);
#pragma unroll
  for(u32 j=1;j<6;j+=2)u[j]=scale61Cmul(u[j],b,pre);
#else
#pragma unroll
  for(u32 j=1;j<6;j+=2)u[j]=cmul(u[j],w);
#endif
}
#endif
GF61 pfaQuarter61(u32 x,u32 b,TrigGF61 trig,u32 inverse) {
  u32 k=x*b,quarter=WIDTH*PFA_BH/4;
  TrigGF61 address=trig+PFA_PRE61_OFFSET+4*WIDTH*PFA_BH+inverse*quarter+k%quarter;
#if PFA_QLOAD == 1
  GF61 a=LOAD(address);
#elif PFA_QLOAD == 2
  GF61 a=L2LOAD(address);
#else
  GF61 a=TFLOAD(address);
#endif
  u32 turn=k/quarter;
  // These roots are in0..M; choosing M forzero is valid for the existing cmul.
  if(turn&1)a=U2(M61-a.y,a.x);
  if(turn&2)a=U2(M61-a.x,M61-a.y);
  return a;
}

#if MIDOUT_FOLD61
#if MIDDLE != 9 || PFA != 9 || PFA_TABLE61 != 1 || !PFA_TABLE_OUT || !CUDA_BACKEND || HAS_PTX < 1200
#error MIDOUT_FOLD61 requires the direct inverse radix-9 table on CUDA SM 12.0
#endif
// For the shared root T=710584027166519170, the norm T*T mod P
// is 1018932772609767100 > 5*65536^2, excluding simultaneous
// near-P coefficients by the same argument as weakTwiddle61.
// Unshared norm = 1/81. The same bound applies after multiplying
// the norm test by 81. The next width butterfly accepts [0,4P) directly.
GF61 weakMiddleOut61(GF61 a, GF61 t) {
  const u64 c = t.y + M61 - t.x, d = 2*M61 - t.y - t.x;
  const u64 k = min(c, c - M61), l = min(d, d - M61);
  const u128 q = scale61Mul(a.x + a.y, t.x << 3);
  return U2(scale61Fold(scale61Mad(a.y, l << 3, q)), scale61Fold(scale61Mad(a.x, k << 3, q)));
}
#endif
GF61 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigGF61 trig) {
#if PACK322 && PFA_TABLE61==1 && PFA_TABLE_IN && MIDDLE==6
  return TFLOAD(&trig[PFA_PRE61_OFFSET+9*WIDTH*PFA_BH/2+b*WIDTH+x]);
#elif PFA_TABLE61 == 3 && PFA_TABLE_IN
  return pfaQuarter61(x,b,trig,0);
#elif PFA_TABLE61 && PFA_TABLE_IN
  // Inverse calls swapx/y; use the symmetric table's transposed coordinate
  // so adjacent physicalx lanes still read adjacent values.
  return TFLOAD(&trig[PFA_PRE61_OFFSET+b*WIDTH+x]);
#else
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}
// pfaTwiddle times 1/PFA (fftMiddleOut's normalization) from the copy of trig2 times 1/PFA at SMALL_HEIGHT * (2 * PFA_M2 - 1)
GF61 OVERLOAD pfaTwiddleInv(u32 x, u32 b, TrigGF61 trig) {
#if PFA_TABLE61 == 3 && PFA_TABLE_OUT
  return pfaQuarter61(x,b,trig,1);
#elif PFA_TABLE61 && PFA_TABLE_OUT
  // Inverse calls swapx/y; use the symmetric table's transposed coordinate
  // so adjacent physicalx lanes still read adjacent values.
  return TFLOAD(&trig[PFA_PRE61_OFFSET+WIDTH*PFA_BH+x*PFA_BH+b]);
#else
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF61 trig2inv = trig + SMALL_HEIGHT * (2 * PFA_M2 - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig2inv[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}

// The middle step of a row: radix-PFA_M2 on u[0..PFA_M2-1], then the twiddles w^(WIDTH*y*k), as fft_MIDDLE + middleMul of a
// stock MIDDLE=PFA_M2 transform.  On SWAP_XY'd data (fftMiddleOut) the same code computes the inverse, in reverse order.
void OVERLOAD pfaRowMiddle(GF61 *u, u32 y, TrigGF61 trig, bool inverse) {
#if PFA_M2 > 1
  TrigGF61 mm = trig + PFA_BH;
  if (inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#endif
}

// MIDDLE 10, 12 and 14 (PFA_M2 > 1) on AMD:  rolled m2 and k3 loops index u[] at run time, which puts it in scratch (176-240 bytes on
// gfx1100 and gfx906), so every loop is unrolled.  Unrolled, fftMiddleOut interleaves the columns and hoists their twiddle loads until it
// needs up to 2.5x the registers (gfx1100 MIDDLE 14: 98 -> 244 VGPRs), and so does fftMiddleIn at MIDDLE 14 on gfx906 (past the 128-VGPR
// cliff).  There each column applies its twiddle in the radix-PFA pass, and PFA_FENCE at the start of each column (and before the rows)
// keeps the columns apart; y passes through it so that the column's twiddle loads stay after it.  Elsewhere the fence costs about 1 %.
#define PFA_M2_UNROLL (HAS_ASM && PFA_M2 > 1 && MIDDLE > 8)
#if PFA_M2_UNROLL
#define PFA_UNROLL _Pragma("unroll")
#define PFA_FENCE(b) do { for (u32 i = 0; i < MIDDLE; ++i) { OPAQUE(u[i].x); OPAQUE(u[i].y); } OPAQUE(b); } while (0)
#else
#define PFA_UNROLL
#endif

// fftMiddleIn for PFA: x is the width frequency, y the height position.  u[m] holds line pfaInIndex(m, y)*SMALL_HEIGHT + y
// (binary middle index m % PFA_M2), see pfaInIndex.  On output u[km + PFA_M2*k3] is row frequency k3, middle frequency km.
#if PACK322 && MIDDLE!=6 && (!ACTIVE361 || !(MID361&1) || PFA_M2_UNROLL)
#error The doubled table and the paired square must be active together
#endif
#if PFA_M2_UNROLL && PFA >= 7
void OVERLOAD pfaMiddleIn(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
  #pragma unroll
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 yf = y;
    PFA_FENCE(yf);
    GF61 w = pfaTwiddle(x, yf + SMALL_HEIGHT * m2, trig);                // The same for all rows
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF61 a[PFA];
    #pragma unroll
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = cmul(u[m2 + PFA_M2 * j], w); }
    pfaDftR(a);
    #pragma unroll
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  u32 yf = y;
  PFA_FENCE(yf);
  #pragma unroll
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}
#else
void OVERLOAD pfaMiddleIn(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
#if SIX790 && PACK322
#if !SIX61_ON || SIX61!=7 || !ACTIVE354 || MID354!=7 || CUBE385<1 || CUBE385>3 || !PACK322
#error Invalid transposed six-row transform
#endif
  // An input parity m contributes to output k with phase
  // x(y+512m)+512ky = 512mx + (x+512k)y.
  // Put the one-dimensional factor first. The remaining pair
  // of products can now hand off weak representatives together.
  edgeTri61(u,x,trig,false);
  mergeTri61(u,true);
#pragma unroll
  for(u32 m=0;m<2;++m) vec354(u+m,lookup385(trig,y,x,m,true),true);
  return;
#else
#if (PFA_DEFER61 || (FOLD421&2) || (SHARE767&256)) && PFA_M2!=1
#error The twiddle cannot cross the binary row transform
#endif
#if !(PFA_DEFER61 || (FOLD421&2) || (SHARE767&256))
  PFA_UNROLL
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
#if ACTIVE361 && (MID361&1)
#if SHARE767
    GF61 w767=sharedRoot767(trig,y*512+x);
#if (SHARE767&3)==3
    w767=U2(packed767(w767.x),packed767(w767.y));
#endif
    vec361(u,w767,false);
#else
    vec361(u,TFLOAD(&trig[BASE361+OFF363+y*512+x]),false);
#endif
    continue;
#endif
#if ACTIVE354 && (MID354&1)
#if CUBE385
    vec354(u+m2,lookup385(trig,x,y,m2,false),false);
#else
    vec354(u+m2,TFLOAD(&trig[BASE354+(y+m2*512)*512+x]),false);
#endif
    continue;
#endif
    GF61 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
#if WIDE_MID_OK && (WIDE_MID & 1)
    const u64 bx=wmPack(w.x);
    const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=wmCmul(u[m2+PFA_M2*j],bx,pre);
#elif (SCALE61_PFA & 1) || (PFA_TABLE61 == 2 && PFA_TABLE_IN)
    GF61 d=TFLOAD(&trig[PFA_PRE61_OFFSET+2*WIDTH*PFA_BH+(y+m2*SMALL_HEIGHT)*WIDTH+x]);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale61Cmul(u[m2+PFA_M2*j],U2(w.x<<3,(u64)0),d);
#else
#if PFA >= 9    // A rolled loop indexes u[] at run time, which puts it in scratch (below 9 the kernels have none either way)
    #pragma unroll
#else
    PFA_UNROLL
#endif
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
#endif
#if SIX61_ON && (SIX61 & 1)
  mergeTri61(u,false);
  edgeTri61(u,y,trig,true);
#else
  PFA_UNROLL
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF61 a[PFA];
    PFA_UNROLL
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    PFA_UNROLL
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  PFA_UNROLL
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
#endif
#if (PFA_DEFER61 || (FOLD421&2) || (SHARE767&256))
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
#if ACTIVE361 && (MID361&1)
#if SHARE767
    // PFA_M2=1: every one of the nine real-linear DFT outputs
    // has the same complex coefficient, so apply it just once per
    // output after the permutation, passing the final fold downstream.
    GF61 w788=sharedRoot767(trig,y*512+x);
#if (SHARE767&3)==3 && (SHARE767&512)
#pragma unroll
    for(int j=0;j<9;++j) u[j]=weakMiddleOut61(u[j],w788);
#else
#if (SHARE767&3)==3
    w788=U2(packed767(w788.x),packed767(w788.y));
#endif
    vec361(u,w788,false);
#endif
#else
    vec361(u,TFLOAD(&trig[BASE361+OFF363+y*512+x]),false);
#endif
    continue;
#endif
    GF61 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
#if WIDE_MID_OK && (WIDE_MID & 1)
    const u64 bx=wmPack(w.x);
    const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=wmCmul(u[m2+PFA_M2*j],bx,pre);
#elif (SCALE61_PFA & 1) || (PFA_TABLE61 == 2 && PFA_TABLE_IN)
    GF61 d=TFLOAD(&trig[PFA_PRE61_OFFSET+2*WIDTH*PFA_BH+(y+m2*SMALL_HEIGHT)*WIDTH+x]);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale61Cmul(u[m2+PFA_M2*j],U2(w.x<<3,(u64)0),d);
#else
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
#endif

#endif // SIX790
}
#endif

// fftMiddleOut for PFA, the inverse of pfaMiddleIn on the SWAP_XY'd data of the inverse transform.  The binary parts of the
// inverse are forward transforms (conjugating a unit-circle root inverts it), but the root of unity of the radix-PFA is in Z/pZ
// and is its own conjugate, so the inverse radix-PFA is an explicit inverse DFT.  1/PFA is folded into the row twiddle
// (multiplying by an element of Z/pZ commutes with SWAP_XY), which leaves a power-of-two scale for the carry step to shift out.
#if PFA_M2_UNROLL
void OVERLOAD pfaMiddleOut(GF61 *u, u32 x, u32 y, TrigGF61 trig, bool rotate) {
  #pragma unroll
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  #pragma unroll
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 yf = y;
    PFA_FENCE(yf);
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF61 a[PFA];
    #pragma unroll
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    GF61 w = pfaTwiddleInv(x, yf + SMALL_HEIGHT * m2, trig);
    #pragma unroll
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(a[j * (PFA_BH % PFA) % PFA], w); }
  }
}
#else
void OVERLOAD pfaMiddleOut(GF61 *u, u32 x, u32 y, TrigGF61 trig, bool rotate) {
#if SIX61_ON && (SIX61 & 2)
  edgeTri61(u,y,trig,false);
  mergeTri61(u,true);
#pragma unroll
  for (u32 m2=0;m2<2;++m2) {
    GF61 a[3]={u[m2],u[4+m2],u[2+m2]};
    if(rotate)pfaRotate(a,(m2*SMALL_HEIGHT+y)%3,false);
#pragma unroll
    for(u32 j=0;j<3;++j)u[m2+2*j]=a[j];
  }
#else
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF61 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
#endif
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
#if SHARE767
    GF61 w767=sharedRoot767(trig,(SHARE767&128)?y*512+x:x*512+y);
#if (SHARE767&3)==1 || (SHARE767&2048)
    vec361(u,w767,true);
#else
#if (SHARE767&3)==2
    w767=U2(unpack767(w767.x),unpack767(w767.y));
#endif
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[j]=weakMiddleOut61(u[j],w767);
#endif
    continue;
#elif ACTIVE361 && (MID361&2)
    vec361(u,TFLOAD(&trig[BASE361+INV386+x*512+y]),true);
    continue;
#endif
#if ACTIVE354 && (MID354&2)
#if CUBE385
    vec354(u+m2,lookup385(trig,x,y,m2,true),true);
#else
    vec354(u+m2,TFLOAD(&trig[BASE354+512*1024+x*1024+y+m2*512]),false);
#endif
    continue;
#endif
    GF61 w = pfaTwiddleInv(x, y + SMALL_HEIGHT * m2, trig);
#if MIDOUT_FOLD61
    #pragma unroll
    for (u32 j=0; j<PFA; ++j) u[m2+PFA_M2*j] = weakMiddleOut61(u[m2+PFA_M2*j], w);
#elif WIDE_MID_OK && (WIDE_MID & 2)
    const u64 bx=wmPack(w.x);
    const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=wmCmul(u[m2+PFA_M2*j],bx,pre);
#elif (SCALE61_PFA & 2) || (PFA_TABLE61 == 2 && PFA_TABLE_OUT)
    GF61 d=TFLOAD(&trig[PFA_PRE61_OFFSET+3*WIDTH*PFA_BH+x*PFA_BH+y+m2*SMALL_HEIGHT]);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale61Cmul(u[m2+PFA_M2*j],U2(w.x<<3,(u64)0),d);
#else
#if PFA >= 9    // A rolled loop indexes u[] at run time, which puts it in scratch (below 9 the kernels have none either way)
    #pragma unroll
#endif
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
}
#endif

#endif

void OVERLOAD middleMul2(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  // First trig table comes after the MiddleMul trig table.  Second trig table comes after the first MiddleMul2 trig table.
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF61 trig2 = trig1 + WIDTH;
  // The first trig table can be shared with MiddleMul trig table if WIDTH = HEIGHT.
  if (WIDTH == SMALL_HEIGHT) trig1 = trig;

  GF61 w = TFLOAD(&trig1[x]);                      // x / (MIDDLE * WIDTH)
  u32 desired_root = x * y;
#if MIDDLE_SCALED61
  // The chain's table twiddles by their scaled Karatsuba terms (see genMiddleTrigGF61 and cmulScaled)
  GF61 wK4 = TFLOAD(&trig1[MIDDLE_TRIG61_SCALED + x]), wB4 = TFLOAD(&trig1[MIDDLE_TRIG61_B4 + x]);
  GF61 base = cmulScaled(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[MIDDLE_TRIG61_B4 + desired_root / SMALL_HEIGHT]),
                         TFLOAD(&trig1[MIDDLE_TRIG61_SCALED + desired_root / SMALL_HEIGHT]));
#else
  GF61 base = cmul(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[desired_root / SMALL_HEIGHT]));
#endif

  WADD(0, base);
  #pragma unroll
  for (u32 k = 1; k < MIDDLE; ++k) {
#if MIDDLE_SCALED61
    base = cmulScaled(base, wB4, wK4);
#else
    base = cmul(base, w);
#endif
    WADD(k, base);
  }
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local Z61 *lds, GF61 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
#if INPLACE && H7_X61 && MIDDLE == 9
  if (true) {
#else
  if (MIDDLE <= 8) {
#endif
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local Z61 *p1 = lds + p1idx;
    local Z61 *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
#if INPLACE && H7_X61
    // The second source column equals this thread's first destination.
    // Each thread alone owns all MIDDLE rows there. Swapping p1 and p2
    // transposes in the other direction and saves the middle barrier.
    for (int i = 0; i < MIDDLE; ++i) { p2[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p1[workgroupSize * i]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  } else {
    // Half the LDS of the MIDDLE <= 8 case: move 4-byte pieces, see middleShuffleIdx.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local int *p1 = ((local int*) lds) + p1idx;
    local int *p2 = ((local int*) lds) + p2idx;
    int4 *pu = (int4 *)u;

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].y = p2[workgroupSize * i]; }
    bar();

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].z; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].z = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].w; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].w = p2[workgroupSize * i]; }
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global GF61 *out, GF61 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place 16x16 transpose during fftMiddleIn/Out

// All middle rows are written before the barrier, so a row permutation
// can be encoded in LDS addresses instead of a register select network.
void middleShuffleTile61(local GF61 *lds, GF61 *u, bool rotate, u32 heightPos) {
  u32 p1,p2; middleShuffleIdx((INPLACE_TILE61*INPLACE_TILE61),INPLACE_TILE61,&p1,&p2);
#if NTT_PARITY_TILE(NTT_TRANSPOSE61)
  // The read index of phase 0 becomes this lane's write index in phase 1.
  // Other lanes own different columns, so no inter-phase overwrite can
  // race a pending read. Each parity class is closed under pfaInIndex.
  const u32 tileArea = INPLACE_TILE61 * INPLACE_TILE61;
  for (u32 parity = 0; parity < 2; ++parity) {
    const u32 writeIndex = parity ? p2 : p1;
    const u32 readIndex = parity ? p1 : p2;
    for (u32 j = 0; j < MIDDLE / 2; ++j) {
      const u32 i = 2 * j + parity;
      const u32 row = rotate ? MIDDLE_IN_INDEX(i, heightPos) / 2 : j;
      lds[row * tileArea + writeIndex] = u[i];
    }
    bar();
    for (u32 j = 0; j < MIDDLE / 2; ++j) u[2 * j + parity] = lds[j * tileArea + readIndex];
  }
#else
  for (u32 i=0;i<MIDDLE;++i) {
    u32 row=rotate ? MIDDLE_IN_INDEX(i,heightPos) : i;
    lds[row*(INPLACE_TILE61*INPLACE_TILE61)+p1]=u[i];
  }
  bar();
  for (u32 i=0;i<MIDDLE;++i) u[i]=lds[i*(INPLACE_TILE61*INPLACE_TILE61)+p2];
#endif
}

#ifndef XBUF61
#define XBUF61 1
#endif
void OVERLOAD middleShuffle(local GF61 *lds, GF61 *u) {
#if XBUF61 > 1
  // Each chunk reads the inverse permutation of the one it writes.
  // Its reader is the *only* writer of this slot in the next chunk.
  // No read-complete barrier is required, including for a partial tail.
  const u32 n=INPLACE_TILE61,area=n*n;
  const u32 x=get_local_id(0)%n,y=get_local_id(0)/n;
  const u32 a=(x*n+y)^x,b=(y*n+x)^y;
#pragma unroll
  for(u32 j=0;j<MIDDLE;j+=XBUF61) {
    const u32 w=((j/XBUF61)&1)?b:a,r=((j/XBUF61)&1)?a:b;
#pragma unroll
    for(u32 k=0;k<XBUF61;++k) if(j+k<MIDDLE)lds[k*area+w]=u[j+k];
    bar();
#pragma unroll
    for(u32 k=0;k<XBUF61;++k) if(j+k<MIDDLE)u[j+k]=lds[k*area+r];
  }
#else
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE61;
  u32 x = me % INPLACE_TILE61;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE61 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE61 + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE61 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE61 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE61 + y ^ x];
  }
#endif
}

#endif


#undef WADD
#undef WADDF
#undef WSUB
#undef WSUBF
