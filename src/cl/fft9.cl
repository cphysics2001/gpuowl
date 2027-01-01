// Copyright (C) Mihai Preda and George Woltman

#include "fft3.cl"

#if FFT_FP64

// 52 FMA + 28 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 9-k, then each output pair j, 9-j is
// (u0 + sum_k cos(j*k*tau/9) sum_k) +- sum_k sin(j*k*tau/9) dif_k, with w = e^(2*pi*i/9).  9 = 3*3 adds structure: rows 1, 2, 4 all hold
// cos(3*tau/9) = -1/2 on sum_3, which base = u0 - sum_3/2 absorbs, and their remaining cosines are a permutation of cos(tau/9),
// cos(2*tau/9), cos(4*tau/9), so base += cos(2*tau/9) * (sum_1 + sum_2 + sum_4) zeroes one more term per row (cos(2*tau/9) is the one
// nearest the middle of the range: the smallest coefficients).  Row 3 is u0 + sum_3 - (sum_1 + sum_2 + sum_4)/2 +- sqrt(3)/2 (dif_1 -
// dif_2 + dif_4).  A double-precision study put this version's round-off 18% below the former Nussbaumer one (12 FMA + 8 MUL + 72 ADD),
// with the sin rows 1, 2, 4 scaled by sin(4*tau/9), the best of the four choices.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms smallest first, sin terms smallest first.

void OVERLOAD fft9(T2 *u) {
  const double COS2 = 0.1736481776669303488517;    // cos(2*tau/9): subtracted from the cos coefficients of rows 1, 2, 4, it zeroes one term per row
  const double C1_C2 = 0.5923962654520476863507;   // cos(tau/9) - cos(2*tau/9)
  const double C4_C2 = -1.1133407984528387329058;  // cos(4*tau/9) - cos(2*tau/9)
  const double SIN3 = 0.8660254037844386467637;    // sin(3*tau/9) = sqrt(3)/2: the scale of row 3, whose sin terms are all +-1
  const double SIN4 = 0.3420201433256687330441;    // sin(4*tau/9): factored out of the sin rows 1, 2, 4, it makes one term per row a plain add
  const double S1_S4 = 1.8793852415718167681082;   // sin(tau/9) / sin(4*tau/9)
  const double S2_S4 = 2.8793852415718167681082;   // sin(2*tau/9) / sin(4*tau/9)
  const double S3_S4 = 2.5320888862379560704048;   // sin(3*tau/9) / sin(4*tau/9)

  X2_mul_t4(u[1], u[8]);
  X2_mul_t4(u[2], u[7]);
  X2_mul_t4(u[3], u[6]);
  X2_mul_t4(u[4], u[5]);

  T2 sum = u[1] + u[2] + u[4];
  T2 t = u[0] + u[3];
  T2 cbase = fmaT2(-0.5, u[3], u[0]);                   // u[0] - u[3]/2: rows 1, 2, 4 all have cos(3*tau/9) = -1/2 on u[3]
  cbase = fmaT2(COS2, sum, cbase);                      // + COS2 * sum: each of rows 1, 2, 4 then has one term fewer
  T2 tmp47a = fmaT2(-0.5, sum, t);			// row 3: u[0] + u[3] - (u[1] + u[2] + u[4]) / 2
  u[0] = t + sum;

  T2 tmp29a = fmaT2(C1_C2, u[1], cbase);
  T2 tmp38a = fmaT2(C1_C2, u[4], cbase);
  T2 tmp56a = fmaT2(C1_C2, u[2], cbase);

  tmp29a = fmaT2(C4_C2, u[4], tmp29a);
  tmp38a = fmaT2(C4_C2, u[2], tmp38a);
  tmp56a = fmaT2(C4_C2, u[1], tmp56a);

  T2 tmp29b = fmaT2(S1_S4, u[8], u[5]);
  T2 tmp38b = fmaT2(S1_S4, -u[5], u[7]);
  T2 tmp56b = fmaT2(S1_S4, -u[7], u[8]);

  tmp29b = fmaT2(S3_S4, u[6], tmp29b);
  tmp38b = fmaT2(S3_S4, -u[6], tmp38b);
  tmp56b = fmaT2(S3_S4, u[6], tmp56b);

  tmp29b = fmaT2(S2_S4, u[7], tmp29b);
  tmp38b = fmaT2(S2_S4, u[8], tmp38b);
  tmp56b = fmaT2(S2_S4, -u[5], tmp56b);

  T2 tmp47b = u[8] - u[7] + u[5];                               // row 3: sin(3*tau/9) * (dif1 - dif2 + dif4)

  fma_addsub(u[1], u[8], SIN4, tmp29a, tmp29b);
  fma_addsub(u[2], u[7], SIN4, tmp38a, tmp38b);
  fma_addsub(u[4], u[5], SIN4, tmp56a, tmp56b);
  fma_addsub(u[3], u[6], SIN3, tmp47a, tmp47b);
}

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// 52 FMA + 28 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 9-k, then each output pair j, 9-j is
// (u0 + sum_k cos(j*k*tau/9) sum_k) +- sum_k sin(j*k*tau/9) dif_k, with w = e^(2*pi*i/9).  9 = 3*3 adds structure: rows 1, 2, 4 all hold
// cos(3*tau/9) = -1/2 on sum_3, which base = u0 - sum_3/2 absorbs, and their remaining cosines are a permutation of cos(tau/9),
// cos(2*tau/9), cos(4*tau/9), so base += cos(2*tau/9) * (sum_1 + sum_2 + sum_4) zeroes one more term per row (cos(2*tau/9) is the one
// nearest the middle of the range: the smallest coefficients).  Row 3 is u0 + sum_3 - (sum_1 + sum_2 + sum_4)/2 +- sqrt(3)/2 (dif_1 -
// dif_2 + dif_4).  A double-precision study put this version's round-off 18% below the former Nussbaumer one (12 FMA + 8 MUL + 72 ADD),
// with the sin rows 1, 2, 4 scaled by sin(4*tau/9), the best of the four choices.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms smallest first, sin terms smallest first.

void OVERLOAD fft9(F2 *u) {
  const float COS2 = 0.1736481776669303488517f;    // cos(2*tau/9): subtracted from the cos coefficients of rows 1, 2, 4, it zeroes one term per row
  const float C1_C2 = 0.5923962654520476863507f;   // cos(tau/9) - cos(2*tau/9)
  const float C4_C2 = -1.1133407984528387329058f;  // cos(4*tau/9) - cos(2*tau/9)
  const float SIN3 = 0.8660254037844386467637f;    // sin(3*tau/9) = sqrt(3)/2: the scale of row 3, whose sin terms are all +-1
  const float SIN4 = 0.3420201433256687330441f;    // sin(4*tau/9): factored out of the sin rows 1, 2, 4, it makes one term per row a plain add
  const float S1_S4 = 1.8793852415718167681082f;   // sin(tau/9) / sin(4*tau/9)
  const float S2_S4 = 2.8793852415718167681082f;   // sin(2*tau/9) / sin(4*tau/9)
  const float S3_S4 = 2.5320888862379560704048f;   // sin(3*tau/9) / sin(4*tau/9)

  X2_mul_t4(u[1], u[8]);
  X2_mul_t4(u[2], u[7]);
  X2_mul_t4(u[3], u[6]);
  X2_mul_t4(u[4], u[5]);

  F2 sum = u[1] + u[2] + u[4];
  F2 t = u[0] + u[3];
  F2 cbase = fmaT2(-0.5f, u[3], u[0]);                   // u[0] - u[3]/2: rows 1, 2, 4 all have cos(3*tau/9) = -1/2 on u[3]
  cbase = fmaT2(COS2, sum, cbase);                      // + COS2 * sum: each of rows 1, 2, 4 then has one term fewer
  F2 tmp47a = fmaT2(-0.5f, sum, t);			// row 3: u[0] + u[3] - (u[1] + u[2] + u[4]) / 2
  u[0] = t + sum;

  F2 tmp29a = fmaT2(C1_C2, u[1], cbase);
  F2 tmp38a = fmaT2(C1_C2, u[4], cbase);
  F2 tmp56a = fmaT2(C1_C2, u[2], cbase);

  tmp29a = fmaT2(C4_C2, u[4], tmp29a);
  tmp38a = fmaT2(C4_C2, u[2], tmp38a);
  tmp56a = fmaT2(C4_C2, u[1], tmp56a);

  F2 tmp29b = fmaT2(S1_S4, u[8], u[5]);
  F2 tmp38b = fmaT2(S1_S4, -u[5], u[7]);
  F2 tmp56b = fmaT2(S1_S4, -u[7], u[8]);

  tmp29b = fmaT2(S3_S4, u[6], tmp29b);
  tmp38b = fmaT2(S3_S4, -u[6], tmp38b);
  tmp56b = fmaT2(S3_S4, u[6], tmp56b);

  tmp29b = fmaT2(S2_S4, u[7], tmp29b);
  tmp38b = fmaT2(S2_S4, u[8], tmp38b);
  tmp56b = fmaT2(S2_S4, -u[5], tmp56b);

  F2 tmp47b = u[8] - u[7] + u[5];                               // row 3: sin(3*tau/9) * (dif1 - dif2 + dif4)

  fma_addsub(u[1], u[8], SIN4, tmp29a, tmp29b);
  fma_addsub(u[2], u[7], SIN4, tmp38a, tmp38b);
  fma_addsub(u[4], u[5], SIN4, tmp56a, tmp56b);
  fma_addsub(u[3], u[6], SIN3, tmp47a, tmp47b);
}

#endif

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if PFA == 9 && PFA_W31 != 309107220u
#error PFA_W31 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-9 DFT, y_j = sum_k u_k w^(jk) with w = 7^((p-1)/9) (pfaRootOfUnity).  Paired as in fft7/fft11 (64-bit dot products reduced
// once), with the structure 9 = 3 * 3 adds as in the FP fft9:  rows 1, 2, 4 share base = u0 + c3 sum3 + c1 (sum1 + sum2 + sum4).
void OVERLOAD fft9(GF31 *u) {
  const Z31 C1 = 586798891u;
  const Z31 C3 = 1073741823u;                          // c3 = -1/2
  const Z31 C2_C1 = 1428287284u;    // c2 - c1
  const Z31 C4_C1 = 1106283337u;    // c4 - c1
  const Z31 S1 = 1869791976u;
  const Z31 S2 = 942092970u;
  const Z31 S3 = 439735912u;
  const Z31 S4 = 1219784641u;

  X2(u[1], u[8]);
  X2(u[2], u[7]);
  X2(u[3], u[6]);
  X2(u[4], u[5]);

  GF31 s124 = add(add(u[1], u[2]), u[4]);
  GF31 t = add(u[0], u[3]);
  GF31q cbase = madq(s124, C1, madq(u[3], C3, u[0]));   // rows 1, 2, 4:  u0 + c3 sum3 + c1 (sum1 + sum2 + sum4)
  u[0] = add(t, s124);

  // One row at a time, each k's cos and sin products together; the outputs are kept until the last row.  No product is folded
  // (negAbove = M31), so there are no M31 - x subtracts:  row 1/8's sines negated (its outputs swapped, free) keeps each row within
  // modM31's limits.  The comments give each row's maximum values; subq needs tmpNNa below about 4*2^61 and tmpNNb <= M31 * 2^32
  // (about 4*2^61), addq needs the sum below 8*2^61.
  GF31q tmp29a = cbase;
  GF31q tmp29b = mulq(u[8], (M31 - S1));
  tmp29a = madq(u[2], C2_C1, tmp29a, M31);
  tmp29b = madq(u[7], (M31 - S2), tmp29b, M31);
  tmp29b = madq(u[6], (M31 - S3), tmp29b, M31);
  tmp29a = madq(u[4], C4_C1, tmp29a, M31);
  tmp29b = madq(u[5], (M31 - S4), tmp29b);
  GF31 y8 = modM31(addq(tmp29a, tmp29b)), y1 = modM31(subq(tmp29a, tmp29b));  // tmp29a < 3.91*2^61, tmp29b < 3.84*2^61  (sines negated)

  GF31q tmp38a = cbase;
  tmp38a = madq(u[1], C2_C1, tmp38a, M31);
  GF31q tmp38b = mulq(u[8], S2);
  tmp38a = madq(u[2], C4_C1, tmp38a, M31);
  tmp38b = madq(u[7], S4, tmp38b, M31);
  tmp38b = madq(u[6], (M31 - S3), tmp38b, M31);
  tmp38b = madq(u[5], (M31 - S1), tmp38b);
  GF31 y2 = modM31(addq(tmp38a, tmp38b)), y7 = modM31(subq(tmp38a, tmp38b));  // tmp38a < 3.91*2^61, tmp38b < 3.86*2^61

  GF31q tmp47a = madq(s124, C3, t);                 // row 3:  u0 + sum3 + c3 (sum1 + sum2 + sum4)
  GF31q tmp47b = mulq(u[8], S3);
  tmp47b = madq(u[7], (M31 - S3), tmp47b, M31);
  tmp47b = madq(u[5], S3, tmp47b);
  GF31 y3 = modM31(addq(tmp47a, tmp47b)), y6 = modM31(subq(tmp47a, tmp47b));  // tmp47a < 1.00*2^61, tmp47b < 2.41*2^61

  GF31q tmp56a = cbase;
  tmp56a = madq(u[1], C4_C1, tmp56a, M31);
  GF31q tmp56b = mulq(u[8], S4, M31);
  tmp56b = madq(u[7], (M31 - S1), tmp56b);
  tmp56b = madq(u[6], S3, tmp56b);
  tmp56a = madq(u[4], C2_C1, tmp56a, M31);
  tmp56b = madq(u[5], (M31 - S2), tmp56b, M31);
  GF31 y4 = modM31(addq(tmp56a, tmp56b)), y5 = modM31(subq(tmp56a, tmp56b));  // tmp56a < 3.91*2^61, tmp56b < 2.93*2^61

  u[1] = y1; u[8] = y8;
  u[2] = y2; u[7] = y7;
  u[3] = y3; u[6] = y6;
  u[4] = y4; u[5] = y5;
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if PFA == 9 && PFA_W61 != 1102844585000305877ull
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-9 DFT, y_j = sum_k u_k w^(jk) with w = 37^((p-1)/9) (pfaRootOfUnity).
#if PFA9_FOLD61
GF61 radix9Scale61(GF61 u,Z61 c) {
  return U2(scale61Reduce(mul64(u.x,c<<3)),scale61Reduce(mul64(u.y,c<<3)));
}
#endif

#if WIN9_61 && PFA==9
// Good-Thomas odd plane. Let R=w^3, H=(1,4,7) in the units mod 9.
// Split H and -H into sum and difference channels. Both associated
// triples c_j = (w^j +/- w^(-j))/2 have sum zero. Thus the three
// nontrivial outputs of each channel are the cyclic differences
// (u-r,v-u,r-v), using only u=-c4(x-y), v=c1(z-y), r=c7(x-z).
// For x in [0,P+7], P=2^61-1, all biased arguments are in [0,7P+21].
// Multiplication by 8c makes the high half equal floor(x*c/2^61),
// with the low half containing the remaining bits shifted by three.
GF61 n9prod(GF61 x,Z61 c) {
  return U2(scale61Fold(mul64(x.x,c<<3)),scale61Fold(mul64(x.y,c<<3)));
}
GF61 n9bias(GF61 x,u32 k) { return U2(x.x+k*M61,x.y+k*M61); }

#if NINE_MAD && CUDA_BACKEND && HAS_PTX>=1200
#define NINE_ACTIVE 1
// Save approximately one third of the folds by choosing half-shifted
// representatives of the two DC terms. Each of the six other channels
// has its own range, determined by the signed low part of the constant.
u64 nnAcc(i32 x,i32 y,u64 z) {
  u64 v;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(x),"r"(y),"l"(z));
  return v;
}
u64 nnScalar(u64 a,u64 c) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const i32 x=(i32)a,h=(i32)hi32(a+0x80000000ull);
  // Two channels can drop below zero with a single P of bias.
  // Both are folded here, so add the second P before that fold.
  const u64 nnBias=(c==1138736969885821965ull || c==1133596891127042581ull)?2*M61:M61;
  const i32 s=(i32)(lo32(c)<<3)>>3,t=(i32)((c+(1ull<<28))>>29);
#if NINE_MAD&2
  const u64 d=nnAcc(x,s,nnAcc(h,t,nnBias)), f=nnAcc(h,(u32)s*8u,nnAcc(x,t,0));
#else
  const u64 d=nnAcc(h,t,nnAcc(x,s,nnBias)), f=nnAcc(x,t,nnAcc(h,(u32)s*8u,0));
#endif
  u64 v;
#if NINE_MAD&4
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(f)),"r"(one<<29),"l"(d));
  return nnAcc(hi32(f),one,v);
#else
  const u64 u=nnAcc(hi32(f),one,d);
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(f)),"r"(one<<29),"l"(u));
  return v;
#endif
}
GF61 nnPair(GF61 x,u64 c){return U2(nnScalar(x.x,c),nnScalar(x.y,c));}
GF61 nnEnd(GF61 x,u32 bias) {
  const u64 z=bias*M61-(1ull<<60);
#if SHARE767&4096
#if PFA!=9 || WIN9_61!=5 || NINE_MAD!=24 || LIFT383
#error Raw radix-nine sums require a linked paired transform
#endif
  return x+U2(z,z);
#else
  return modM61(x+U2(z,z));
#endif
}
#endif

#if NINE_ACTIVE

#if LIFT383
#if PFA!=9 || PFA_M2!=1 || !NINE_ACTIVE || PFA_DEFER61 || (MID361!=1 && MID361!=3 && MID361!=7)
#error Incorrect spectral lift specialization
#endif
// F is the radix-9 DFT.  Divide the six outputs with 3 not dividing k
// by two. Their partner index -k belongs to the same group, so after
// a paired square the inverse sees those six inputs divided by four.
// The inverse multiplies their coefficients by four, and normalizes
// the DC group with a two-bit cyclic left shift at the final fold.
u64 half383(u64 a) {
  return ((a>>1)&M61)+(a>>62)+((a&1)<<60);
}
u64 four383(u64 a) {
  return ((a<<2)&M61)+(a>>59);
}
GF61 last383(GF61 a) {
#if BACK383
  return U2(four383(a.x),four383(a.y));
#else
  return modM61(a);
#endif
}
GF61 first383(GF61 a) {
#if BACK383
  return modM61(a);
#else
  return U2(half383(a.x),half383(a.y));
#endif
}
#if RAW_MIDDLE61

// Write x+2^32 h with x unsigned and h signed, c=s+2^29 t.
// The product is D+2^29 F, D=xs+ht and F=xt+8hs mod 2^61-1.
// Choose the signs of both the argument and c together. This avoids
// correcting the high limb for a sign extension of the low limb.
// All F accumulators fit signed 64 bits (unsigned for base454).

u64 acc454(u32 x,u32 y,u64 z){
  u64 v;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(x),"r"(y),"l"(z));
  return v;
}
u64 word454(u64 a,int s,int t,u64 bias) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const u32 x=lo32(a);
  const int h=hi32(a);
  const u64 d=s<0?nnAcc(h,t,0-acc454(x,-s,0-bias)):
    nnAcc(h,t,acc454(x,s,bias));
  const u64 f=t<0?nnAcc(h,s*8,0-acc454(x,-t,0)):
    nnAcc(h,s*8,acc454(x,t,0));
  return acc454(lo32(f),one<<29,nnAcc(hi32(f),one,d));
}
GF61 pair454(GF61 a,int s,int t,u64 bias) {
  return U2(word454(a.x,s,t,bias),word454(a.y,s,t,bias));
}

u64 base454(u64 a){
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const u32 x=lo32(a), h=hi32(a), s=308983076, t=1185127755;
  const u64 d=acc454(x,s,acc454(h,t,0));
  const u64 f=acc454(h,8*s,acc454(x,t,0));
  return acc454(lo32(f),one<<29,acc454(hi32(f),one,d));
}
GF61 basePair454(GF61 a) { return U2(base454(a.x),base454(a.y)); }

// The three bins divisible by 3 carry 2^12, the other six 2^8.
// Their inverse ratio is 2^(24-16). The division of T by 256 is
// undone in the three output bins at the following multiplication.
void win9_61(GF61 *a) {
  const GF61 xp=a[1]+a[4]+a[7],xm=a[8]+a[5]+a[2];

  const GF61 r=a[0]+a[3]+a[6];
#if BACK383
  const GF61 T=U2((r.x>>8)+((r.x&255)<<53),(r.y>>8)+((r.y&255)<<53));
  const u64 adj=1ull<<60;
#else
  const GF61 T=modM61(r);
  const u64 adj=1ull<<52;
#endif
  const u64 off=4*M61-(1ull<<60);
  const GF61 d=basePair454(xm+U2(4*M61,4*M61)-xp);
  const GF61 t=basePair454(a[6]+U2(2*M61,2*M61)-a[3]);
  const GF61 a0=a[0]-a[6]+t+U2(2*M61+adj,2*M61+adj);
  const GF61 b0=a[0]-a[3]-t+U2(4*M61+adj,4*M61+adj);
#if BACK383
  const GF61 A=modM61(a0),B=modM61(b0);
#else
  const GF61 A=U2(((a0.x<<8)&M61)+(a0.x>>53),((a0.y<<8)&M61)+(a0.y>>53));
  const GF61 B=U2(((b0.x<<8)&M61)+(b0.x>>53),((b0.y<<8)&M61)+(b0.y>>53));
#endif
  a[0]=(T+xp+xm);
  a[3]=(T-xm+d+U2(4*M61,4*M61));
  a[6]=(T-xp-d+U2(6*M61,6*M61));

  const GF61 x=a[1]+a[8],y=a[4]+a[5],z=a[7]+a[2];
  const GF61 f=a[1]-a[8],g=a[4]-a[5],h=a[7]-a[2];
  const GF61 c0=pair454(x-y,103550334,1826221365,0ull);
  const GF61 c1=pair454(z-y,38826938,1228708987,0ull);
  const GF61 c2=pair454(x-z,64723396,597512378,0ull);
  const GF61 s0=pair454(f-g,140659778,1287317935,0ull);
  const GF61 s1=pair454(h-g,95707584,662558752,0ull);
  const GF61 s2=pair454(f-h,44952194,624759183,0ull);
  const GF61 U=A+U2(off,off),V=B+U2(off,off);

  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  a[1]=(U+r0+j0);a[8]=(V+r0-j0);
  a[4]=(U+r1+j1);a[5]=(V+r1-j1);
  a[7]=(U+r2+j2);a[2]=(V+r2-j2);

}
#else
void win9_61(GF61 *a) {
  const Z61 Rneg=636260618972345636ull;
  const GF61 xp=a[1]+a[4]+a[7],xm=a[8]+a[5]+a[2];
  const GF61 d=nnPair(xm-xp,Rneg);
  const GF61 r=a[0]+a[3]+a[6];
#if BACK383
  const GF61 T=U2((r.x>>2)+((r.x&3)<<59),(r.y>>2)+((r.y&3)<<59));
  const u64 adj=1ull<<60,off=4*M61-adj;
#else
  const GF61 T=modM61(r);
  const u64 adj=3ull<<60,off=4*M61-(3ull<<59);
#endif
  const GF61 t=nnPair(a[6]-a[3],Rneg);
  const GF61 A=first383(a[0]-a[6]+t+U2(2*M61+adj,2*M61+adj));
  const GF61 B=first383(a[0]-a[3]-t+U2(4*M61+adj,4*M61+adj));
  a[0]=last383(T+xp+xm);
  a[3]=last383(T-xm+d+U2(4*M61,4*M61));
  a[6]=last383(T-xp-d+U2(6*M61,6*M61));
  const GF61 x=a[1]+a[8],y=a[4]+a[5],z=a[7]+a[2];
  const GF61 f=a[1]-a[8],g=a[4]-a[5],h=a[7]-a[2];
  // Accounting for x and f (likewise y,g and z,h) together
  // gives 1.212354 P or 0.692189 P for the signed D contribution.
  // Four low limbs add at most 2P, A and B at most 0.75P+7 after
  // centering. All six final sums lie in [0,8P) without early folds.
#if BACK383
  const GF61 c0=nnPair(x-y,(u64)(-56738138884100042ll));
  const GF61 c1=nnPair(y-z,(u64)(205865624075157041ll));
  const GF61 c2=nnPair(z-x,(u64)(-149127485191056999ll));
  const GF61 s0=nnPair(f-g,(u64)(82856399568210225ll));
  const GF61 s1=nnPair(g-h,(u64)(-5557945648992647ll));
  const GF61 s2=nnPair(h-f,(u64)(-77298453919217578ll));
#else
  const GF61 c0=nnPair(x-y,(u64)(-583553019663935993ll));
  const GF61 c1=nnPair(y-z,(u64)(313963579161106374ll));
  const GF61 c2=nnPair(z-x,(u64)(269589440502829619ll));
  const GF61 s0=nnPair(f-g,(u64)(298587426097738022ll));
  const GF61 s1=nnPair(g-h,(u64)(287535632945587663ll));
  const GF61 s2=nnPair(h-f,(u64)(-586123059043325685ll));
#endif
  const GF61 U=A+U2(off,off),V=B+U2(off,off);
#if LIFT383&2
  const GF61 p0=c0+s0,p1=c1+s1,p2=c2+s2;
  const GF61 q0=c0-s0,q1=c1-s1,q2=c2-s2;
  a[1]=modM61(U+p0-p2);a[8]=modM61(V+q0-q2);
  a[4]=modM61(U+p1-p0);a[5]=modM61(V+q1-q0);
  a[7]=modM61(U+p2-p1);a[2]=modM61(V+q2-q1);
#else
  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  a[1]=modM61(U+r0+j0);a[8]=modM61(V+r0-j0);
  a[4]=modM61(U+r1+j1);a[5]=modM61(V+r1-j1);
  a[7]=modM61(U+r2+j2);a[2]=modM61(V+r2-j2);
#endif
}
#endif

#else
#if MIX623
// P=2^61-1, H=2^29 and W=2^32. For a signed input a, shift right
// r bits and wrap around at bit 61. Represent the result as x+Wh+X
// with X either 0 or 2^31. Split 2^r*c into s+H*t. Then with
// B+H*L = X*(s+H*t) mod P and F = x*t+8*h*s+L, the output is
// x*s+h*t+B + floor(F/W) + H*(F mod W). All six channel ranges
// are decided together, so the final DFT needs no interior folds.
u64 rotate623(u64 a,int r,int s,int t,u64 B,i32 L,bool center) {
  const i32 y=(i32)(u32)(a>>r);
  const i32 x=center ? (i32)((u32)y^0x80000000u):y;
  const i32 h=(r==0)?(i32)hi32(a+0x80000000ull):
     (((i32)hi32(a))>>r) + (int)((lo32(a)&((1u<<r)-1))<<(29-r)) +
      (center ? 0 : int(y<0));
#if MIX623&64
  const u64 D=nnAcc(x,s,nnAcc(h,t,B));
  const u64 F=nnAcc(h,8*s,nnAcc(x,t,(u64)(i64)L));
#else
  const u64 D=nnAcc(h,t,nnAcc(x,s,B));
  const u64 F=nnAcc(x,t,nnAcc(h,8*s,(u64)(i64)L));
#endif
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  u64 v;
#if MIX623&128
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(F)),"r"(one<<29),"l"(D));
  return nnAcc(hi32(F),one,v);
#else
  const u64 p=nnAcc(hi32(F),one,D);
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(F)),"r"(one<<29),"l"(p));
  return v;
#endif
}
#if MIX720
// P=2^61-1, W=2^32, H=2^29. After rotating the signed word by r,
// its coefficients in x+Wh are x=lo32(a>>r), h=(a>>(32+r))
// + H*(a mod 2^r)/2^r. Use opposite differences when s,t<0.
// All four products have a single signedness each. The uncentered
// split needs no correction from bit 31 of x. See bounds720.py
// for the *joint* interval on cosine and sine channels.
// B+H*L=P. F fits int64. Intermediate sums of D may wrap.
u64 ua720(u32 x,u32 y,u64 z) {
  u64 v;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(x),"r"(y),"l"(z));
  return v;
}
u64 word720(u64 a,int r,int s,int t,u64 B,int L){
  const u32 x=lo32(a>>r);
  const int h=((i32)hi32(a)>>r)+(int)((lo32(a)&((1u<<r)-1))<<(29-r));
#if MIX720&8
  const u64 D=ua720(x,s,nnAcc(h,t,B));
#else
  const u64 D=nnAcc(h,t,ua720(x,s,B));
#endif
#if MIX720&16
  const u64 F=nnAcc(h,8*s,ua720(x,t,(u64)(i64)L));
#else
  const u64 F=ua720(x,t,nnAcc(h,8*s,(u64)(i64)L));
#endif
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
#if MIX623&128
  return nnAcc(hi32(F),one,ua720(lo32(F),one<<29,D));
#else
  return ua720(lo32(F),one<<29,nnAcc(hi32(F),one,D));
#endif
}
// W=2^32, H=2^29, WH=1 mod P. For a=x+W*h the unsigned x
// and signed h may use *different* digit decompositions of the
// same coefficient. c=u+H*v=s+H*t. For x use u,v >=0; for h
// center s, so the coefficient 8*s of its second product is signed.
u64 split753(u64 a,int r,u32 u,u32 v,int s,int t){
  const u32 x=lo32(a>>r);
  const int h=((i32)hi32(a)>>r)+(int)((lo32(a)&((1u<<r)-1))<<(29-r));
#if MIX720&8
  const u64 D=ua720(x,u,nnAcc(h,t,0));
#else
  const u64 D=nnAcc(h,t,ua720(x,u,0));
#endif
#if MIX720&16
  const u64 F=nnAcc(h,8*s,ua720(x,v,0));
#else
  const u64 F=ua720(x,v,nnAcc(h,8*s,0));
#endif
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
#if MIX623&128
  return nnAcc(hi32(F),one,ua720(lo32(F),one<<29,D));
#else
  return ua720(lo32(F),one<<29,nnAcc(hi32(F),one,D));
#endif
}
GF61 pair753(GF61 a,int r,u32 u,u32 v,int s,int t){
  return U2(split753(a.x,r,u,v,s,t),split753(a.y,r,u,v,s,t));
}
GF61 pp720(GF61 a,int r,int s,int t,u64 B,int L) {
  return U2(word720(a.x,r,s,t,B,L),word720(a.y,r,s,t,B,L));
}
#if MIX720&4
// Rneg=308983076+H*1185127755. d is evaluated on X=xm+4P-xp.
// d <= .576P + (.277 X) + P + 2^32. Consequently
// d-xm <= 2.69P and d+xp <= 5.69P. The three DC sums stay
// inside the unsigned 64-bit range. t lies in [0,2.42P].
u64 base720(u64 a) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const u32 x=lo32(a),h=hi32(a),s=308983076,t=1185127755;
  const u64 D=ua720(x,s,ua720(h,t,0));
  const u64 F=ua720(h,8*s,ua720(x,t,0));
  return ua720(lo32(F),one<<29,ua720(hi32(F),one,D));
}
GF61 root720(GF61 a) {return U2(base720(a.x),base720(a.y));}
#endif
#endif
GF61 both623(GF61 a,int r,int s,int t,u64 B,int L,bool ctr) {
  return U2(rotate623(a.x,r,s,t,B,L,ctr),rotate623(a.y,r,s,t,B,L,ctr));
}
#endif
#define SPLIT793 ((SHARE767&4096) && ((SHARE767>>13)>0) && ((SHARE767>>13)<=3))
#if SPLIT793
#if !MIX720 || MIX623!=179
#error Phased odd transform requires split coefficients
#endif
// A common real scale for each pair of opposite bins. On the way
// back, rescale the three DC inputs by 2^(2*(qf-df)) to match the
// square of the non-DC scale. The two groups then agree in every bin.
u64 rot793(u64 x,unsigned d){
  return ((x<<d)&M61)+(x>>(61-d));
}
GF61 rotPair793(GF61 x,unsigned d){return U2(rot793(x.x,d),rot793(x.y,d));}
#endif
void win9_61(GF61 *a) {
  const Z61 Rneg=636260618972345636ull;
  const GF61 xp=a[1]+a[4]+a[7], xm=a[8]+a[5]+a[2];
#if SPLIT793 || (MIX720&64)
  const GF61 d=pair753(xm-xp,0,308983076,1185127755,-227887836,1185127756);
#if SPLIT793 && !PACK322 && (SHARE767>>13)>1
  const GF61 T=rotPair793(a[0]+a[3]+a[6],(SHARE767>>13)==2?53:58);
#else
  const GF61 T=modM61(a[0]+a[3]+a[6]);
#endif
  const GF61 t=pair753(a[6]-a[3],0,308983076,1185127755,-227887836,1185127756);
#elif MIX720&4
  const GF61 d=root720(xm+U2(4*M61,4*M61)-xp);
  const GF61 T=modM61(a[0]+a[3]+a[6]);
  const GF61 t=root720(a[6]+U2(2*M61,2*M61)-a[3]);
#else
  const GF61 d=nnPair(xm-xp,Rneg);
  const GF61 T=modM61(a[0]+a[3]+a[6]);
  const GF61 t=nnPair(a[6]-a[3],Rneg);
#endif
#if SPLIT793
#if PACK322
  const u32 k793=(SHARE767>>13)==3?40:8;
#else
  const u32 k793=(SHARE767>>13)==3?5:(SHARE767>>13)==2?0:8;
#endif
  const u64 mid9=1ull<<(60-k793);
  const GF61 A=rotPair793(a[0]-a[6]+t+U2(2*M61+mid9,2*M61+mid9),k793);
  const GF61 B=rotPair793(a[0]-a[3]-t+U2(4*M61+mid9,4*M61+mid9),k793);
#else
  const u64 mid9=1ull<<60;
  const GF61 A=modM61(a[0]-a[6]+t+U2(2*M61+mid9,2*M61+mid9));
  const GF61 B=modM61(a[0]-a[3]-t+U2(4*M61+mid9,4*M61+mid9));
#endif
#if SHARE767&4096
  // Retain the exact unsigned bit patterns that entered modM61.
  a[0]=T+xp+xm;
  a[3]=T-xm+d+U2(4*M61,4*M61);
  a[6]=T-xp-d+U2(6*M61,6*M61);
#else
  a[0]=modM61(T+xp+xm);
  a[3]=modM61q(T-xm+d,4);
  a[6]=modM61q(T-xp-d,6);
#endif
  const GF61 x=a[1]+a[8], y=a[4]+a[5], z=a[7]+a[2];
  const GF61 f=a[1]-a[8], g=a[4]-a[5], h=a[7]-a[2];
#if MIX623
#if SPLIT793
#if PACK322 && (SHARE767>>13)==3
  const GF61 c0=pair753(x-y,0,215608629,828402675,215608629,828402675);
  const GF61 c1=pair753(z-y,0,154967163,310615506,154967163,310615506);
  const GF61 c2=pair753(x-z,0,60641466,517787169,60641466,517787169);
  const GF61 s0=pair753(f-g,0,213576111,1125278226,213576111,1125278226);
  const GF61 s1=pair753(h-g,0,125687840,765660673,125687840,765660673);
  const GF61 s2=pair753(f-h,0,87888271,359617553,87888271,359617553);
#else
  const GF61 c0=pair753(x-y,0,103550334,1826221365,103550334,1826221365);
  const GF61 c1=pair753(z-y,0,38826938,1228708987,38826938,1228708987);
  const GF61 c2=pair753(x-z,0,64723396,597512378,64723396,597512378);
  const GF61 s0=pair753(f-g,0,140659778,1287317935,140659778,1287317935);
  const GF61 s1=pair753(h-g,0,95707584,662558752,95707584,662558752);
  const GF61 s2=pair753(f-h,0,44952194,624759183,44952194,624759183);
#endif
#elif MIX720&32
#if (MIX720&3)==0
  const GF61 c0=pair753(y-x,2,90656714,105683019,90656714,105683019);
  const GF61 c1=pair753(y-z,2,41336369,383454606,41336369,383454606);
  const GF61 c2=pair753(z-x,0,146547814,1004298927,146547814,1004298927);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,0,0,false);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,0,0,false);
  const GF61 s2=pair753(f-h,1,63265749,71989795,63265749,71989795);
#elif (MIX720&3)==1
  const GF61 c0=pair753(y-x,2,90656714,105683019,90656714,105683019);
  const GF61 c1=pair753(y-z,2,41336369,383454606,41336369,383454606);
  const GF61 c2=pair753(z-x,0,146547814,1004298927,146547814,1004298927);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,0,0,false);
  const GF61 s1=pair753(h-g,3,2990862,20704961,2990862,20704961);
  const GF61 s2=pair753(f-h,1,63265749,71989795,63265749,71989795);
#elif (MIX720&3)==2
  const GF61 c0=pair753(y-x,2,90656714,105683019,90656714,105683019);
  const GF61 c1=pair753(y-z,2,41336369,383454606,41336369,383454606);
  const GF61 c2=pair753(z-x,0,146547814,1004298927,146547814,1004298927);
  const GF61 s0=pair753(f-g,3,256053858,308664141,256053858,308664141);
  const GF61 s1=pair753(h-g,3,2990862,20704961,2990862,20704961);
  const GF61 s2=pair753(f-h,1,63265749,71989795,63265749,71989795);
#elif (MIX720&3)==3
  const GF61 c0=pair753(y-x,2,90656714,105683019,90656714,105683019);
  const GF61 c1=pair753(y-z,2,41336369,383454606,41336369,383454606);
  const GF61 c2=pair753(x-z,7,32361698,298756189,32361698,298756189);
  const GF61 s0=pair753(f-g,0,367551052,1112324841,-169319860,1112324842);
  const GF61 s1=pair753(h-g,3,2990862,20704961,2990862,20704961);
  const GF61 s2=pair753(f-h,1,63265749,71989795,63265749,71989795);
#endif
#elif MIX720
#if MIX720&2
  const GF61 c0=pp720(y-x,2,90656714,105683019,2089882396336848895ull,402257988);
  const GF61 c1=both623(y-z,0,-258101364,1169605476,2305843009213693951ull,0,false);
  const GF61 c2=pp720(z-x,0,146547814,1004298927,1991133974998548479ull,586191256);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,false);
  const GF61 s1=pp720(h-g,3,2990862,20704961,2294556979768590335ull,21021868);
  const GF61 s2=pp720(f-h,1,63265749,71989795,2160318540899418111ull,271060445);
#else
  const GF61 c0=pp720(y-x,2,90656714,105683019,2089882396336848895ull,402257988);
  const GF61 c1=both623(y-z,0,-258101364,1169605476,2305843009213693951ull,0,false);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,false);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,false);
  const GF61 s1=pp720(h-g,3,2990862,20704961,2294556979768590335ull,21021868);
  const GF61 s2=pp720(f-h,1,63265749,71989795,2160318540899418111ull,271060445);
#endif
#elif ((MIX623>>2)&15)==0
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2327119811194126335ull,-39631132,0);
  const GF61 c1=both623(y-z,2,41336369,383454606,2228643400335228927ull,143795477,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316071997439ull,-17997449,0);
#elif ((MIX623>>2)&15)==1
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2327119811194126335ull,-39631132,0);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2244797002116235263ull,113707049,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316071997439ull,-17997449,0);
#elif ((MIX623>>2)&15)==2
  const GF61 c0=both623(x-y,19,7074663,-815158901,2524660143098953727ull,-407578673,0);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2244797002116235263ull,113707049,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316071997439ull,-17997449,0);
#elif ((MIX623>>2)&15)==3
  const GF61 c0=both623(x-y,19,7074663,-815158901,2524660143098953727ull,-407578673,0);
  const GF61 c1=both623(y-z,2,41336369,383454606,2228643400335228927ull,143795477,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316071997439ull,-17997449,0);
#elif ((MIX623>>2)&15)==4
  const GF61 c0=both623(x-y,19,7074663,-815158901,2524660143098953727ull,-407578673,0);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2244797002116235263ull,113707049,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,4,30744920,-575918361,2450777610477633535ull,-269961732,0);
#elif ((MIX623>>2)&15)==5
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2327119811194126335ull,-39631132,0);
  const GF61 c1=both623(y-z,2,41336369,383454606,2228643400335228927ull,143795477,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,4,30744920,-575918361,2450777610477633535ull,-269961732,0);
#elif ((MIX623>>2)&15)==6
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2327119811141284825ull,1745225660,1);
  const GF61 c1=both623(y-z,2,41336369,383454606,2228643400526956230ull,309140953,1);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316036002541ull,1876423203,1);
#elif ((MIX623>>2)&15)==7
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2327119811141284825ull,1745225660,1);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2244797002229942746ull,-7642219,1);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316036002541ull,1876423203,1);
#elif ((MIX623>>2)&15)==8
  const GF61 c0=both623(x-y,19,7074663,-815158901,2524660142154503364ull,1768203628,1);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2244797002229942746ull,-7642219,1);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316036002541ull,1876423203,1);
#elif ((MIX623>>2)&15)==9
  const GF61 c0=both623(x-y,19,7074663,-815158901,2524660142154503364ull,1768203628,1);
  const GF61 c1=both623(y-z,2,41336369,383454606,2228643400526956230ull,309140953,1);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2315505316036002541ull,1876423203,1);
#elif ((MIX623>>2)&15)==10
  const GF61 c0=both623(x-y,19,7074663,-815158901,2524660142154503364ull,1768203628,1);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2244797002229942746ull,-7642219,1);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,4,30744920,-575918361,2450777609652803442ull,2000501597,1);
#elif ((MIX623>>2)&15)==11
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2327119811141284825ull,1745225660,1);
  const GF61 c1=both623(y-z,2,41336369,383454606,2228643400526956230ull,309140953,1);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,4,30744920,-575918361,2450777609652803442ull,2000501597,1);
#elif ((MIX623>>2)&15)==12
  const GF61 c0=both623(x-y,2,-90656714,-105683019,2305843009213693951ull,0,0);
  const GF61 c1=both623(y-z,18,-30337317,227414966,2305843009213693951ull,0,0);
  const GF61 c2=both623(z-x,0,146547814,1004298927,2305843009213693951ull,0,0);
  const GF61 s0=both623(f-g,0,-169319860,1112324842,2305843009213693951ull,0,0);
  const GF61 s1=both623(g-h,0,-67482722,1071153704,2305843009213693951ull,0,0);
  const GF61 s2=both623(h-f,1,-63265749,-71989795,2305843009213693951ull,0,0);
#else
#error Invalid ninth-root fold
#endif
#else
  GF61 c0=nnPair(x-y,1138736969885821965ull);
  GF61 c1=nnPair(y-z, 627927158322212748ull);
  GF61 c2=nnPair(z-x, 539178881005659238ull);
  GF61 s0=nnPair(f-g, 597174852195476044ull);
  GF61 s1=nnPair(g-h, 575071265891175326ull);
  GF61 s2=nnPair(h-f,1133596891127042581ull);

  c0=modM61(c0);s2=modM61(s2);
#if NINE_MAD & 8
  s1=modM61(s1);
#else
  c1=modM61(c1);
#endif
#endif
#if MIX623
#if MIX623&256
  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  a[1]=nnEnd(A+r0+j0,4);a[8]=nnEnd(B+r0-j0,4);
  a[4]=nnEnd(A+r1+j1,4);a[5]=nnEnd(B+r1-j1,4);
  a[7]=nnEnd(A+r2+j2,4);a[2]=nnEnd(B+r2-j2,4);
#else
  const GF61 p0=c0+s0,p1=c1+s1,p2=c2+s2;
  const GF61 q0=c0-s0,q1=c1-s1,q2=c2-s2;
  a[1]=nnEnd(A+p0-p2,4);a[8]=nnEnd(B+q0-q2,4);
  a[4]=nnEnd(A+p1-p0,4);a[5]=nnEnd(B+q1-q0,4);
  a[7]=nnEnd(A+p2-p1,4);a[2]=nnEnd(B+q2-q1,4);
#endif
#else
#if NINE_MAD & 16
  const GF61 p0=c0+s0,p1=c1+s1,p2=c2+s2;
  const GF61 q0=c0-s0,q1=c1-s1,q2=c2-s2;
  a[1]=nnEnd(A+p0-p2,4);a[8]=nnEnd(B+q0-q2,6);
  a[4]=nnEnd(A+p1-p0,4);a[5]=nnEnd(B+q1-q0,(NINE_MAD&8)?2:4);
  a[7]=nnEnd(A+p2-p1,4);a[2]=nnEnd(B+q2-q1,(NINE_MAD&8)?4:2);
#else
  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  a[1]=nnEnd(A+r0+j0,4);a[8]=nnEnd(B+r0-j0,6);
  a[4]=nnEnd(A+r1+j1,4);a[5]=nnEnd(B+r1-j1,(NINE_MAD&8)?2:4);
  a[7]=nnEnd(A+r2+j2,4);a[2]=nnEnd(B+r2-j2,(NINE_MAD&8)?4:2);
#endif
#endif
}
#endif
#else
void win9_61(GF61 *a) {
  const Z61 Rneg=636260618972345636ull;
  const GF61 xp=a[1]+a[4]+a[7], xm=a[8]+a[5]+a[2];
  const GF61 d=n9prod(n9bias(xm-xp,4),Rneg);
  const GF61 T=modM61(a[0]+a[3]+a[6]);
  const GF61 t=n9prod(n9bias(a[6]-a[3],2),Rneg);
  const GF61 A=modM61q(a[0]-a[6]+t,2),B=modM61q(a[0]-a[3]-t,3);
  // 0 <= d < 2.94P. The following pre-reduction bounds are
  // (0..7P+49), (0.99P..7.95P), (0.05P..7.01P), respectively.
  a[0]=modM61(T+xp+xm);
  a[3]=modM61q(T-xm+d,4);
  a[6]=modM61q(T-xp-d,6);
  const GF61 x=a[1]+a[8], y=a[4]+a[5], z=a[7]+a[2];
  const GF61 f=a[1]-a[8], g=a[4]-a[5], h=a[7]-a[2];
  GF61 c0=n9prod(n9bias(x-y,3),1138736969885821965ull);
  GF61 c1=n9prod(n9bias(y-z,3), 627927158322212748ull);
  GF61 c2=n9prod(n9bias(z-x,3), 539178881005659238ull);
  GF61 s0=n9prod(n9bias(f-g,3), 597174852195476044ull);
  GF61 s1=n9prod(n9bias(g-h,3), 575071265891175326ull);
  GF61 s2=n9prod(n9bias(h-f,3),1133596891127042581ull);
#if (WIN9_61&3)==3
  // All c_i and s_i are below 3.48P, so all sums and biased
  // differences fit below 8P. Push the folds through these pairs.
  const GF61 p0=modM61(c0+s0),p1=modM61(c1+s1),p2=modM61(c2+s2);
  const GF61 q0=modM61q(c0-s0,4),q1=modM61q(c1-s1,4),q2=modM61q(c2-s2,4);
  a[1]=modM61q(A+p0-p2,2);a[8]=modM61q(B+q0-q2,2);
  a[4]=modM61q(A+p1-p0,2);a[5]=modM61q(B+q1-q0,2);
  a[7]=modM61q(A+p2-p1,2);a[2]=modM61q(B+q2-q1,2);
#else
  c0=modM61(c0);c1=modM61(c1);c2=modM61(c2);
  s0=modM61(s0);s2=modM61(s2);
#if !(WIN9_61 & 4)
  s1=modM61(s1);
#endif
  // Only s1 may be unreduced (<2.25P). Each final value is then
  // bounded strictly between zero and 7.26P after adding the bias.
#if (WIN9_61&3)==2
  const GF61 p0=c0+s0,p1=c1+s1,p2=c2+s2;
  const GF61 q0=c0-s0,q1=c1-s1,q2=c2-s2;
  a[1]=modM61q(A+p0-p2,3);a[8]=modM61q(B+q0-q2,3);
  a[4]=modM61q(A+p1-p0,3);a[5]=modM61q(B+q1-q0,4);
  a[7]=modM61q(A+p2-p1,4);a[2]=modM61q(B+q2-q1,3);
#else
  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  a[1]=modM61q(A+r0+j0,3);a[8]=modM61q(B+r0-j0,3);
  a[4]=modM61q(A+r1+j1,3);a[5]=modM61q(B+r1-j1,4);
  a[7]=modM61q(A+r2+j2,4);a[2]=modM61q(B+r2-j2,3);
#endif
#endif
}
#endif
#endif
void OVERLOAD fft9(GF61 *u) {
#if WIN9_61 && PFA==9
  win9_61(u);
  return;
#endif
  const Z61 W1 = 1102844585000305877ull, W2 = 594418010121383343ull, W4 = 569931187132395942ull;
  // 3 x 3 Cooley-Tukey: radix-3 down the columns u[n1 + 3 n2], twiddles w^(n1 k2), radix-3 along the rows, then transpose.  (Paired
  // 64x64-bit dot products, as in fft7/fft11, need about 24 products per component here instead of 10.)
  fft3by(u, 0, 3, 9);
  fft3by(u, 1, 3, 9);
  fft3by(u, 2, 3, 9);
#if PFA9_FOLD61
  u[4] = radix9Scale61(u[4], W1);
  u[7] = radix9Scale61(u[7], W2);
  u[5] = radix9Scale61(u[5], W2);
  u[8] = radix9Scale61(u[8], W4);
#else
  u[4] = mul(u[4], W1);
  u[7] = mul(u[7], W2);
  u[5] = mul(u[5], W2);
  u[8] = mul(u[8], W4);
#endif
  fft3by(u, 0, 1, 9);
  fft3by(u, 3, 1, 9);
  fft3by(u, 6, 1, 9);
  SWAP(u[1], u[3]);
  SWAP(u[2], u[6]);
  SWAP(u[5], u[7]);
}

#endif
