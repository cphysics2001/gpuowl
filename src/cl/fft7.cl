// Copyright (C) Mihai Preda & George Woltman

#pragma once

#define A(k) u[(base + k * step) % M]

#if FFT_FP64

// 38 FMA + 18 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 7-k, then each output pair j, 7-j is
// (u0 + sum_k cos(j*k*tau/7) sum_k) +- sum_k sin(j*k*tau/7) dif_k, with w = e^(2*pi*i/7).  cbase = u0 + cos(2*tau/7) * sum zeroes one
// term per cos row (the cosine nearest the middle of the range: the smallest coefficients), and the sin rows are scaled by sin(3*tau/7),
// the most accurately represented sine.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms by |coef| rank 1,0 (largest first), sin terms smallest first.
void OVERLOAD fft7by(T2 *u, u32 base, u32 step, u32 M) {
  const double COS2 = -0.2225209339563144042889;   // cos(2*tau/7): subtracted from every cos coefficient, it zeroes one term per cos row
  const double C1_C2 = 0.8460107358150479348139;   // cos(1*tau/7) - cos(2*tau/7)
  const double C3_C2 = -0.6784479339461047219472;  // cos(3*tau/7) - cos(2*tau/7)
  const double SIN3 = 0.4338837391175581204758;    // sin(3*tau/7): factored out of the sin rows, it makes one term per row a plain add
  const double S1_S3 = 1.8019377358048382524722;   // sin(1*tau/7) / sin(3*tau/7)
  const double S2_S3 = 2.2469796037174670610500;   // sin(2*tau/7) / sin(3*tau/7)

  X2_mul_t4(A(1), A(6));
  X2_mul_t4(A(2), A(5));
  X2_mul_t4(A(3), A(4));

  T2 sum = A(1) + A(2) + A(3);
  T2 cbase = fmaT2(COS2, sum, A(0));			// A(0) + COS2 * sum: each cos row below then has one term fewer
  A(0) = A(0) + sum;

  T2 tmp27a = fmaT2(C1_C2, A(1), cbase);
  T2 tmp36a = fmaT2(C1_C2, A(3), cbase);
  T2 tmp45a = fmaT2(C1_C2, A(2), cbase);

  tmp27a = fmaT2(C3_C2, A(3), tmp27a);
  tmp36a = fmaT2(C3_C2, A(2), tmp36a);
  tmp45a = fmaT2(C3_C2, A(1), tmp45a);

  T2 tmp27b = fmaT2(S1_S3, A(6), A(4));
  T2 tmp36b = fmaT2(S1_S3, -A(4), -A(5));
  T2 tmp45b = fmaT2(S1_S3, -A(5), A(6));

  tmp27b = fmaT2(S2_S3, A(5), tmp27b);
  tmp36b = fmaT2(S2_S3, A(6), tmp36b);
  tmp45b = fmaT2(S2_S3, A(4), tmp45b);

  fma_addsub(A(1), A(6), SIN3, tmp27a, tmp27b);
  fma_addsub(A(2), A(5), SIN3, tmp36a, tmp36b);
  fma_addsub(A(3), A(4), SIN3, tmp45a, tmp45b);
}

void OVERLOAD fft7(T2 *u) { return fft7by(u, 0, 1, 7); }

#endif

/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// 38 FMA + 18 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 7-k, then each output pair j, 7-j is
// (u0 + sum_k cos(j*k*tau/7) sum_k) +- sum_k sin(j*k*tau/7) dif_k, with w = e^(2*pi*i/7).  cbase = u0 + cos(2*tau/7) * sum zeroes one
// term per cos row (the cosine nearest the middle of the range: the smallest coefficients), and the sin rows are scaled by sin(3*tau/7),
// the most accurately represented sine.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms by |coef| rank 1,0 (largest first), sin terms smallest first.
void OVERLOAD fft7by(F2 *u, u32 base, u32 step, u32 M) {
  const float COS2 = -0.2225209339563144042889f;   // cos(2*tau/7): subtracted from every cos coefficient, it zeroes one term per cos row
  const float C1_C2 = 0.8460107358150479348139f;   // cos(1*tau/7) - cos(2*tau/7)
  const float C3_C2 = -0.6784479339461047219472f;  // cos(3*tau/7) - cos(2*tau/7)
  const float SIN3 = 0.4338837391175581204758f;    // sin(3*tau/7): factored out of the sin rows, it makes one term per row a plain add
  const float S1_S3 = 1.8019377358048382524722f;   // sin(1*tau/7) / sin(3*tau/7)
  const float S2_S3 = 2.2469796037174670610500f;   // sin(2*tau/7) / sin(3*tau/7)

  X2_mul_t4(A(1), A(6));
  X2_mul_t4(A(2), A(5));
  X2_mul_t4(A(3), A(4));

  F2 sum = A(1) + A(2) + A(3);
  F2 cbase = fmaT2(COS2, sum, A(0));			// A(0) + COS2 * sum: each cos row below then has one term fewer
  A(0) = A(0) + sum;

  F2 tmp27a = fmaT2(C1_C2, A(1), cbase);
  F2 tmp36a = fmaT2(C1_C2, A(3), cbase);
  F2 tmp45a = fmaT2(C1_C2, A(2), cbase);

  tmp27a = fmaT2(C3_C2, A(3), tmp27a);
  tmp36a = fmaT2(C3_C2, A(2), tmp36a);
  tmp45a = fmaT2(C3_C2, A(1), tmp45a);

  F2 tmp27b = fmaT2(S1_S3, A(6), A(4));
  F2 tmp36b = fmaT2(S1_S3, -A(4), -A(5));
  F2 tmp45b = fmaT2(S1_S3, -A(5), A(6));

  tmp27b = fmaT2(S2_S3, A(5), tmp27b);
  tmp36b = fmaT2(S2_S3, A(6), tmp36b);
  tmp45b = fmaT2(S2_S3, A(4), tmp45b);

  fma_addsub(A(1), A(6), SIN3, tmp27a, tmp27b);
  fma_addsub(A(2), A(5), SIN3, tmp36a, tmp36b);
  fma_addsub(A(3), A(4), SIN3, tmp45a, tmp45b);
}

void OVERLOAD fft7(F2 *u) { return fft7by(u, 0, 1, 7); }

#endif

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if PFA == 7 && PFA_W31 != 1205362885u
#error PFA_W31 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-7 DFT, y_j = sum_k u_k w^(jk) with w = 7^((p-1)/7) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  The method of
// the FP version above: pair inputs k and 7-k (X2 makes the sums and differences), then output pair j, 7-j is
// (u0 + sum_k c_jk sum_k) +- sum_k s_jk dif_k, with c_m = (w^m + w^-m)/2 and s_m = (w^m - w^-m)/2 in Z/pZ.  base = u0 + c1 * (the sum of
// the sums) zeroes one term per cos row.  Each row is a GF31q (64-bit) dot product reduced once.
#if DFT7_DOT31 && PFA==7
i64 dot7Acc31(i64 z,i32 x,i32 k) {
#if HAS_PTX && !(DFT7_DOT31 & 4)
  i64 a; __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(a) : "r"(x), "r"(k), "l"(z)); return a;
#else
  return z+(i64)x*k;
#endif
}
u32 dot7Fold31(i64 z) { return modM31(hi32(z)+(lo32(z)>>1)); }
#endif
void OVERLOAD fft7by(GF31 *u, u32 base, u32 step, u32 M) {
#if DFT7_DOT31 && PFA==7
// b = w^4, S=sum_{i>0}(x_i) mod P. For j!=0,
// 2*y_j = 2*x_0 + 2*b*S + sum_{i>0} 2*(w^(i*j)-b)*x_i (mod P).
// Use doubled centered coefficients. One term per row vanishes.
// Add B=3*P*2^30 so 0<acc<2^63 at EVERY step, for S,x_i in [0,P].
// Therefore the high word plus half the low word is in [0,2*P].
#if DFT7_DOT31 & 2
  GF31 s=add(add(add(A(1),A(2)),add(A(3),A(4))),add(A(5),A(6)));
#else
  GF31 s=U2(modM31((u64)A(1).x+A(2).x+A(3).x+A(4).x+A(5).x+A(6).x),
            modM31((u64)A(1).y+A(2).y+A(3).y+A(4).y+A(5).y+A(6).y));
#endif
  const i64 B0=(i64)M31*(3LL<<30);
  GF31 t[7];
  t[0]=add(A(0),s);
  const i64 startx=dot7Acc31(B0+2*(i64)A(0).x,(i32)s.x,-1220625808);
  const i64 starty=dot7Acc31(B0+2*(i64)A(0).y,(i32)s.y,-1220625808);
  t[1].x=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(startx,(i32)A(1).x,-663615716),(i32)A(2).x,124839686),(i32)A(3).x,-1285830674),(i32)A(5).x,127568900),(i32)A(6).x,430858062));
  t[1].y=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(starty,(i32)A(1).y,-663615716),(i32)A(2).y,124839686),(i32)A(3).y,-1285830674),(i32)A(5).y,127568900),(i32)A(6).y,430858062));
  t[2].x=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(startx,(i32)A(1).x,124839686),(i32)A(3).x,430858062),(i32)A(4).x,-663615716),(i32)A(5).x,-1285830674),(i32)A(6).x,127568900));
  t[2].y=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(starty,(i32)A(1).y,124839686),(i32)A(3).y,430858062),(i32)A(4).y,-663615716),(i32)A(5).y,-1285830674),(i32)A(6).y,127568900));
  t[3].x=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(startx,(i32)A(1).x,-1285830674),(i32)A(2).x,430858062),(i32)A(3).x,124839686),(i32)A(4).x,127568900),(i32)A(5).x,-663615716));
  t[3].y=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(starty,(i32)A(1).y,-1285830674),(i32)A(2).y,430858062),(i32)A(3).y,124839686),(i32)A(4).y,127568900),(i32)A(5).y,-663615716));
  t[4].x=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(startx,(i32)A(2).x,-663615716),(i32)A(3).x,127568900),(i32)A(4).x,124839686),(i32)A(5).x,430858062),(i32)A(6).x,-1285830674));
  t[4].y=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(starty,(i32)A(2).y,-663615716),(i32)A(3).y,127568900),(i32)A(4).y,124839686),(i32)A(5).y,430858062),(i32)A(6).y,-1285830674));
  t[5].x=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(startx,(i32)A(1).x,127568900),(i32)A(2).x,-1285830674),(i32)A(3).x,-663615716),(i32)A(4).x,430858062),(i32)A(6).x,124839686));
  t[5].y=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(starty,(i32)A(1).y,127568900),(i32)A(2).y,-1285830674),(i32)A(3).y,-663615716),(i32)A(4).y,430858062),(i32)A(6).y,124839686));
  t[6].x=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(startx,(i32)A(1).x,430858062),(i32)A(2).x,127568900),(i32)A(4).x,-1285830674),(i32)A(5).x,124839686),(i32)A(6).x,-663615716));
  t[6].y=dot7Fold31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(dot7Acc31(starty,(i32)A(1).y,430858062),(i32)A(2).y,127568900),(i32)A(4).y,-1285830674),(i32)A(5).y,124839686),(i32)A(6).y,-663615716));
  A(0)=t[0]; A(1)=t[1]; A(2)=t[2]; A(3)=t[3]; A(4)=t[4]; A(5)=t[5]; A(6)=t[6];
#elif H7_WIN31
  // Diagonal sign changes on coordinate three give two symmetric
  // three-by-three maps. See the four-product identity in the GF61 path.
  X2(A(1), A(6)); X2(A(2), A(5)); X2(A(4), A(3));
  const GF31 x=A(1), y=A(2), z=A(4), d=A(6), e=A(5), f=A(3);
  const GF31 sum=add(add(x,y),z);
  const GF31 cp=add(A(0),mul(sum,357913941u));
  const GF31 sp=mul(add(add(d,e),f),1089460797u);
  const GF31 c0=mul(sub(x,y),1978866522u), s0=mul(sub(d,e),16401277u);
  const GF31 c1=mul(sub(y,z),2100158082u), s1=mul(sub(e,f),289337418u);
  const GF31 c2=mul(sub(z,x),215942690u), s2=mul(sub(f,d),1841744952u);
  const GF31 a=add(cp,sub(c0,c2)), b=add(sp,sub(s0,s2));
  const GF31 c=add(cp,sub(c1,c0)), h=add(sp,sub(s1,s0));
  const GF31 j=add(cp,sub(c2,c1)), k=add(sp,sub(s2,s1));
  A(0)=add(A(0),sum);
  A(1)=add(a,b); A(6)=sub(a,b);
  A(2)=add(c,h); A(5)=sub(c,h);
  A(4)=add(j,k); A(3)=sub(j,k);
#else
  const Z31 C1 = 405239506u;
  const Z31 C2_C1 = 121291560u;    // c2 - c1
  const Z31 C3_C1 = 1884215392u;    // c3 - c1
  const Z31 S1 = 800123379u;
  const Z31 S2 = 1073059520u;
  const Z31 S3 = 752284155u;

  X2(A(1), A(6));
  X2(A(2), A(5));
  X2(A(3), A(4));

  GF31 sum = add(add(A(1), A(2)), A(3));
  GF31q cbase = madq(sum, C1, A(0));                   // u0 + c1 * sum
  A(0) = add(A(0), sum);

  // One row at a time, each k's cos and sin products together; the outputs are kept until the last row.  No constant is folded
  // (negAbove = M31):  the row sums still fit, saving the M31 - x subtracts.  The comments give each row's maximum values; subq needs
  // tmpNNb <= M31 * 2^32 (about 4*2^61) and tmpNNa below about 4*2^61, addq needs the sum below 8*2^61 (modM31's limit 0xFFFFFFFF7FFFFFFF).
  GF31q tmp27a = cbase;
  GF31q tmp27b = mulq(A(6), S1);
  tmp27a = madq(A(2), C2_C1, tmp27a);
  tmp27b = madq(A(5), S2, tmp27b);
  tmp27a = madq(A(3), C3_C1, tmp27a, M31);
  tmp27b = madq(A(4), S3, tmp27b);
  GF31 y1 = modM31(addq(tmp27a, tmp27b)), y6 = modM31(subq(tmp27a, tmp27b));  // tmp27a < 2.25*2^61, tmp27b < 2.45*2^61

  GF31q tmp36a = cbase;
  tmp36a = madq(A(1), C2_C1, tmp36a);
  GF31q tmp36b = mulq(A(6), S2);
  tmp36a = madq(A(2), C3_C1, tmp36a, M31);
  tmp36b = madq(A(5), (M31 - S3), tmp36b, M31);
  tmp36b = madq(A(4), (M31 - S1), tmp36b, M31);
  GF31 y2 = modM31(addq(tmp36a, tmp36b)), y5 = modM31(subq(tmp36a, tmp36b));  // tmp36a < 2.25*2^61, tmp36b < 3.56*2^61

  GF31q tmp45a = cbase;
  tmp45a = madq(A(1), C3_C1, tmp45a, M31);
  GF31q tmp45b = mulq(A(6), S3);
  tmp45b = madq(A(5), (M31 - S1), tmp45b, M31);
  tmp45a = madq(A(3), C2_C1, tmp45a);
  tmp45b = madq(A(4), S2, tmp45b);
  GF31 y3 = modM31(addq(tmp45a, tmp45b)), y4 = modM31(subq(tmp45a, tmp45b));  // tmp45a < 2.25*2^61, tmp45b < 2.96*2^61

  A(1) = y1; A(6) = y6;
  A(2) = y2; A(5) = y5;
  A(3) = y3; A(4) = y4;
#endif
}

void OVERLOAD fft7(GF31 *u) { fft7by(u, 0, 1, 7); }

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if PFA == 7 && PFA_W61 != 1165310750493918737ull
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-7 DFT, y_j = sum_k u_k w^(jk) with w = 37^((p-1)/7) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  The method of
// the FP version above: pair inputs k and 7-k (X2 makes the sums and differences), then output pair j, 7-j is
// (u0 + sum_k c_jk sum_k) +- sum_k s_jk dif_k, with c_m = (w^m + w^-m)/2 and s_m = (w^m - w^-m)/2 in Z/pZ.  base = u0 + c1 * (the sum of
// the sums) zeroes one term per cos row, and sbase = s1 * (the sum of the differences) one term per sin row.  Each row is a 128-bit dot
// product reduced once.
// Multiply this bounded radix7 dot product by8, then fold at bit64.
// Bounds are specific to these constants and quick input ranges: every8*P<2^127.
#if SCALE61_DOT7
Z61q OVERLOAD dot7ScaleMul(Z61 x,Z61 c) { return makeZ61q(mul64(x,c<<3)); }
GF61q OVERLOAD dot7ScaleMul(GF61 a,Z61 c) { return makeGF61q(dot7ScaleMul(a.x,c),dot7ScaleMul(a.y,c)); }
Z61q OVERLOAD dot7ScaleMad(Z61 x,Z61 c,Z61q acc) { return makeZ61q(mad64(x,c<<3,acc.v)); }
Z61q OVERLOAD dot7ScaleMad(Z61 x,Z61 c,Z61 acc) {
  // acc may reachq+7; retain the high bits of8*acc in the128-bit addend.
  return makeZ61q(mad64(x,c<<3,make_u128(acc>>61,acc<<3)));
}
GF61q OVERLOAD dot7ScaleMad(GF61 a,Z61 c,GF61q acc) { return makeGF61q(dot7ScaleMad(a.x,c,acc.x),dot7ScaleMad(a.y,c,acc.y)); }
GF61q OVERLOAD dot7ScaleMad(GF61 a,Z61 c,GF61 acc) { return makeGF61q(dot7ScaleMad(a.x,c,acc.x),dot7ScaleMad(a.y,c,acc.y)); }
GF61 dot7ScaleWeak(GF61q a,u32 n) { return U2(scale61Fold(a.x.v),scale61Fold(a.y.v)); }
#define DOT7_MUL dot7ScaleMul
#define DOT7_MAD dot7ScaleMad
#define DOT7_WEAK dot7ScaleWeak
#else
#define DOT7_MUL mulq
#define DOT7_MAD madq
#define DOT7_WEAK weakModM61q
#endif
#if H7_WIN61
// For a symmetric reverse circulant with first row (a,b,c), write
// m=(a+b+c)/3, t0=(m-b)(x-y), t1=(m-a)(y-z), t2=(m-c)(z-x).
// Its result is m(x+y+z) + (t0-t2, t1-t0, t2-t1).
// The difference channel uses (s1,s2,-s3), negating input and output 3.
// Thus each component uses four scalar products per channel.
GF61 h7Bias(GF61 a,u32 n) { return U2(a.x+n*M61,a.y+n*M61); }
GF61 h7Product(GF61 a,Z61 k) {
  // Multiply by 8k for a fold at bit 64. Here X*k < 2.01*P^2.
  return U2(scale61Fold(mul64(a.x,k<<3)),scale61Fold(mul64(a.y,k<<3)));
}
#endif

#if LIFT384
#if !CUDA_BACKEND || PFA!=7 || H7_WIN61!=3 || MID361!=3 || PFA_M2!=1 || !HAS_PTX
#error Invalid private 7-point scaling
#endif
// Scalar product modulo 2^61-1. Decompose a into centered low 32 and
// signed high 32, c into centered low 29 and signed high 32.
// No full-width product. An affine bound on both channels allows the
// six difference products to go straight to the final butterfly.
u64 mad384(int x,int y,u64 z) {
  u64 r;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(r):"r"(x),"r"(y),"l"(z));
  return r;
}
u64 scalar384(u64 a,int s,int t) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const int x=(int)a,h=(int)hi32(a+0x80000000ull);
#if LIFT384&4
  const u64 d=mad384(x,s,mad384(h,t,M61));
  const u64 f=mad384(h,s*8,mad384(x,t,0));
#else
  const u64 d=mad384(h,t,mad384(x,s,M61));
  const u64 f=mad384(x,t,mad384(h,s*8,0));
#endif
  u64 v;
  const u64 u=mad384(hi32(f),one,d);
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(v):"r"(lo32(f)),"r"(one<<29),"l"(u));
  return v;
}
GF61 pair384(GF61 a,int s,int t){
  return U2(scalar384(a.x,s,t),scalar384(a.y,s,t));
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
  const u64 d=s<0?mad384(h,t,0-acc454(x,-s,0-bias)):
    mad384(h,t,acc454(x,s,bias));
  const u64 f=t<0?mad384(h,s*8,0-acc454(x,-t,0)):
    mad384(h,s*8,acc454(x,t,0));
  return acc454(lo32(f),one<<29,mad384(hi32(f),one,d));
}
GF61 pair454(GF61 a,int s,int t,u64 bias) {
  return U2(word454(a.x,s,t,bias),word454(a.y,s,t,bias));
}
#endif
GF61 rot384(GF61 a,u32 k) {
  return U2(((a.x<<k)&M61)+(a.x>>(61-k)),((a.y<<k)&M61)+(a.y>>(61-k)));
}
#endif
void OVERLOAD fft7by(GF61 *u, u32 base, u32 step, u32 M) {
#if LIFT384
  X2q(&A(1),&A(6)); X2q(&A(2),&A(5)); X2q(&A(4),&A(3));
  const GF61 x=A(1),y=A(2),z=A(4),d=A(6),e=A(5),f=A(3);
  const GF61 sum=x+y+z;
  const GF61 centered=sum-U2(3*M61,3*M61);
#if RAW_MIDDLE61
  // The forward DC bin carries 2^7 and each remaining bin 2^43.
  // In the inverse, 2^50 = 2^(14-86) in this field. The extra
  // factor 5 is common to the original scaled seven-point inverse.
#if BACK384
  const u32 k384=50;
  const GF61 c=pair454(centered,-178956971,1429908139,M61);
  const GF61 s=pair454(d+e+f,139592340,-653918151,M61);
  const GF61 c0=pair454(y-x,207642511,1239443485,0ull);
  const GF61 c1=pair454(y-z,149595080,482624506,0ull);
  const GF61 c2=pair454(z-x,58047431,756818979,0ull);
  const GF61 s0=pair454(d-e,92339099,104119222,0ull);
  const GF61 s1=pair454(f-e,64119115,-1183550166,0ull);
  const GF61 s2=pair454(d-f,28219984,1287669388,0ull);
#else
  const u32 k384=43;
  const GF61 c=pair454(centered,-178956971,1431653035,M61);
  const GF61 s=pair454(U2(0ull,0ull)-d-e-f,166715186,725797478,M61);
  const GF61 c0=pair454(y-x,24651405,-1615386992,0ull);
  const GF61 c1=pair454(z-y,4799422,2093042456,0ull);
  const GF61 c2=pair454(z-x,29450827,477655464,0ull);
  const GF61 s0=pair454(d-e,45442763,181356619,0ull);
  const GF61 s1=pair454(e-f,179416025,357526276,0ull);
  const GF61 s2=pair454(d-f,224858788,538882895,0ull);
#endif
#if CUBE386 && BACK384
  const GF61 dc=modM61(U2(A(0).x*5,A(0).y*5));
  const GF61 cp=dc+c;
  const GF61 tr=rot384(sum,k384);
  // rot384 on six inputs is below P+2^34. dc <= P+5.
  A(0)=(dc+U2(tr.x*5,tr.y*5));
#elif BACK384
  const GF61 cp=A(0)+c;
  A(0)=(A(0)+rot384(sum,k384));
#else
  const GF61 cp=rot384(A(0),k384)+c;
  A(0)=(A(0)+sum);
#endif
  const u64 h=1ull<<60,b=3*M61+h,o=4*M61-h;
  const GF61 p=modM61(cp+s+U2(h,h))+U2(o,o);
  const GF61 n=modM61(cp-s+U2(b,b))+U2(o,o);
#if LIFT384&2
  const GF61 u0=c0+s0,u1=c1+s1,u2=c2+s2;
  const GF61 v0=c0-s0,v1=c1-s1,v2=c2-s2;
  A(1)=(p+u0-u2); A(6)=(n+v0-v2);
  A(2)=(p+u1-u0); A(5)=(n+v1-v0);
  A(4)=(p+u2-u1); A(3)=(n+v2-v1);
#else
  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  A(1)=(p+r0+j0); A(6)=(n+r0-j0);
  A(2)=(p+r1+j1); A(5)=(n+r1-j1);
  A(4)=(p+r2+j2); A(3)=(n+r2-j2);
#endif
#else
  // Multiply the six nonzero output bins by 2^k. The inverse
  // absorbs 2^(-2k) into the constants of the six nonzero inputs.
// There is no cube root of 4/7 in this field. Scaling the
  // inverse odd transform by 5 changes this to 4/35. The two
  // directions lift the six non-DC entries by 15 and -30 bits.
#if CUBE386 && !BACK384
  const u32 k384=15;
  const GF61 c=pair384(centered,178951509,1431655765);
  const GF61 s=pair384(d+e+f,159017779,1627524317);
  const GF61 c0=pair384(x-y,9548512,-394422474);
  const GF61 c1=pair384(y-z,108882384,-76790760);
  const GF61 c2=pair384(z-x,-118430896,471213234);
  const GF61 s0=pair384(d-e,-174157674,727084209);
  const GF61 s1=pair384(e-f,178181641,-1424310895);
  const GF61 s2=pair384(f-d,-4023967,697226686);
#elif CUBE386 && BACK384
  const u32 k384=31;
  const GF61 c=pair384(centered,178956971,-1431655769);
  const GF61 s=pair384(d+e+f,-134159094,1079147297);
  const GF61 c0=pair384(x-y,-27293068,-200403260);
  const GF61 c1=pair384(y-z,-250615523,1417216921);
  const GF61 c2=pair384(z-x,-258962321,-1216813660);
  const GF61 s0=pair384(d-e,-219227984,527655111);
  const GF61 s1=pair384(e-f,237721478,-1277777711);
  const GF61 s2=pair384(f-d,-18493494,750122600);
#elif !BACK384 && !(LIFT384&8)
  const u32 k384=14;
  const GF61 c=pair384(centered,-178959701,-1431655765);
  const GF61 s=pair384(d+e+f,-188926566,-1333721489);
  const GF61 c0=pair384(x-y,4774256,-197211237);
  const GF61 c1=pair384(y-z,54441192,-38395380);
  const GF61 c2=pair384(z-x,-59215448,235606617);
  const GF61 s0=pair384(d-e,181356619,363542104);
  const GF61 s1=pair384(e-f,-179344636,1435328201);
  const GF61 s2=pair384(f-d,-2011983,-1798870305);
#elif BACK384 && (LIFT384&8)
  const u32 k384=56;
  const GF61 c=pair384(centered,178956971,-1454025387);
  const GF61 s=pair384(d+e+f,68795032,-1498204656);
  const GF61 c0=pair384(x-y,-80843767,455999112);
  const GF61 c1=pair384(y-z,-125292440,-694353993);
  const GF61 c2=pair384(z-x,206136207,238354881);
  const GF61 s0=pair384(d-e,215572826,-385260875);
  const GF61 s1=pair384(e-f,-176479574,-312440142);
  const GF61 s2=pair384(f-d,-39093252,697701017);
#else
  const u32 k384=33;
  const GF61 c=pair384(centered,-178956971,1431655763);
  const GF61 s=pair384(d+e+f,214795272,863317837);
  const GF61 c0=pair384(x-y,192913910,1557664310);
  const GF61 c1=pair384(y-z,121630129,274780077);
  const GF61 c2=pair384(z-x,222326873,-1832444388);
  const GF61 s0=pair384(d-e,39365978,-1295862830);
  const GF61 s1=pair384(e-f,-131945365,-163228709);
  const GF61 s2=pair384(f-d,92579387,1459091539);
#endif
#if CUBE386 && BACK384
  const GF61 dc=modM61(U2(A(0).x*5,A(0).y*5));
  const GF61 cp=dc+c;
  const GF61 tr=rot384(sum,k384);
  // rot384 on six inputs is below P+2^34. dc <= P+5.
  A(0)=modM61(dc+U2(tr.x*5,tr.y*5));
#elif BACK384
  const GF61 cp=A(0)+c;
  A(0)=modM61(A(0)+rot384(sum,k384));
#else
  const GF61 cp=rot384(A(0),k384)+c;
  A(0)=modM61(A(0)+sum);
#endif
  const u64 h=1ull<<60,b=3*M61+h,o=4*M61-h;
  const GF61 p=modM61(cp+s+U2(h,h))+U2(o,o);
  const GF61 n=modM61(cp-s+U2(b,b))+U2(o,o);
#if LIFT384&2
  const GF61 u0=c0+s0,u1=c1+s1,u2=c2+s2;
  const GF61 v0=c0-s0,v1=c1-s1,v2=c2-s2;
  A(1)=modM61(p+u0-u2); A(6)=modM61(n+v0-v2);
  A(2)=modM61(p+u1-u0); A(5)=modM61(n+v1-v0);
  A(4)=modM61(p+u2-u1); A(3)=modM61(n+v2-v1);
#else
  const GF61 r0=c0-c2,r1=c1-c0,r2=c2-c1;
  const GF61 j0=s0-s2,j1=s1-s0,j2=s2-s1;
  A(1)=modM61(p+r0+j0); A(6)=modM61(n+r0-j0);
  A(2)=modM61(p+r1+j1); A(5)=modM61(n+r1-j1);
  A(4)=modM61(p+r2+j2); A(3)=modM61(n+r2-j2);
#endif
#endif

#elif H7_WIN61
#if H7_WIN61 >= 3
  // Winograd DFT7 with six lazy products. Inputs are in [0,P+7],
  // P=2^61-1. For X>=0 and k<P the folded product h satisfies
  //   X*k-P <= 2^61*h <= X*k + P^2 .
  // Bound the combined affine forms using the six original inputs
  // (the sum and difference of a pair are correlated). For all six
  // biased outputs the interval lies strictly inside [0,8P].
  X2q(&A(1),&A(6)); X2q(&A(2),&A(5)); X2q(&A(4),&A(3));
  const GF61 x=A(1), y=A(2), z=A(4), d=A(6), e=A(5), f=A(3);
  const GF61 sum=x+y+z;
  const GF61 cp=modM61(A(0)+h7Product(sum,384307168202282325ull));
  const GF61 sp=modM61(h7Product(h7Bias(neg(d+e+f,0),4),374686897387646219ull));
  A(0)=modM61(A(0)+sum);
  const GF61 c0=h7Product(h7Bias(x-y,3),916476061952082211ull);
  const GF61 s0=h7Product(h7Bias(d-e,4),298797600326036285ull);
  const GF61 c1=h7Product(h7Bias(z-y,4),399695725068940037ull);
  const GF61 s1=h7Product(h7Bias(f-e,3),755994754610342594ull);
  const GF61 c2=h7Product(h7Bias(x-z,3),516780336883142174ull);
  const GF61 s2=h7Product(h7Bias(f-d,5),457197154284306309ull);
#if H7_WIN61 == 3
  const GF61 p=cp+sp, n=cp-sp;
  const GF61 u0=c0+s0, u1=c1+s1, u2=c2+s2;
  const GF61 v0=c0-s0, v1=c1-s1, v2=c2-s2;
  A(1)=modM61q(p+u0-u2,3); A(6)=modM61q(n+v0-v2,3);
  A(2)=modM61q(p+u1-u0,3); A(5)=modM61q(n+v1-v0,5);
  A(4)=modM61q(p+u2-u1,3); A(3)=modM61q(n+v2-v1,4);
#else
  const GF61 r0=cp+c0-c2, r1=cp+c1-c0, r2=cp+c2-c1;
  const GF61 i0=sp+s0-s2, i1=sp+s1-s0, i2=sp+s2-s1;
  A(1)=modM61q(r0+i0,3); A(6)=modM61q(r0-i0,3);
  A(2)=modM61q(r1+i1,3); A(5)=modM61q(r1-i1,5);
  A(4)=modM61q(r2+i2,3); A(3)=modM61q(r2-i2,4);
#endif
#else
  // Inputs in [0,P+7], P=M61. Unsigned differences may wrap until
  // h7Bias restores a nonnegative representative below 2^64.
  X2q(&A(1),&A(6)); X2q(&A(2),&A(5)); X2q(&A(4),&A(3));
  const GF61 x=A(1), y=A(2), z=A(4), d=A(6), e=A(5), f=A(3);
  const GF61 sum=x+y+z;
  const GF61 cp=modM61(A(0)+h7Product(sum,384307168202282325ull));
  const GF61 sp=h7Product(h7Bias(neg(d+e+f,0),4),374686897387646219ull);
  A(0)=modM61(A(0)+sum);
  // Biased differences in [P-14,5P+14]. The weak products below are
  // each less than 3P.  For c1,c2,s1 the coefficient sign is reversed.
  GF61 c0=h7Product(h7Bias(x-y,3),916476061952082211ull);
  GF61 s0=h7Product(h7Bias(d-e,3),298797600326036285ull);
  GF61 c1=h7Product(h7Bias(z-y,3),399695725068940037ull);
  GF61 s1=h7Product(h7Bias(f-e,3),755994754610342594ull);
  GF61 c2=h7Product(h7Bias(x-z,3),516780336883142174ull);
  GF61 s2=h7Product(h7Bias(f-d,3),457197154284306309ull);
#if H7_WIN61 == 1
  c0=modM61(c0); c1=modM61(c1); c2=modM61(c2);
  s0=modM61(s0); s1=modM61(s1); s2=modM61(s2);
  const GF61 p=cp+modM61(sp), n=cp-modM61(sp);
  const GF61 u0=c0+s0, u1=c1+s1, u2=c2+s2;
  const GF61 v0=c0-s0, v1=c1-s1, v2=c2-s2;
  // Positive outputs are in (-3P,5P), negative ones in (-4P,4P).
  A(1)=modM61q(p+u0-u2,3); A(6)=modM61q(n+v0-v2,4);
  A(2)=modM61q(p+u1-u0,3); A(5)=modM61q(n+v1-v0,4);
  A(4)=modM61q(p+u2-u1,3); A(3)=modM61q(n+v2-v1,4);
#else
  // Reduce after combining the two channels. sp < 2.14P. All biased
  // results lie in [0,7P+O(1)], so no carry out of bit 63 is lost.
  const GF61 p=cp+sp, n=cp-sp;
  const GF61 u0=modM61(c0+s0), u1=modM61(c1+s1), u2=modM61(c2+s2);
  const GF61 v0=modM61q(c0-s0,3), v1=modM61q(c1-s1,3), v2=modM61q(c2-s2,3);
  A(1)=modM61q(p+u0-u2,2); A(6)=modM61q(n+v0-v2,4);
  A(2)=modM61q(p+u1-u0,2); A(5)=modM61q(n+v1-v0,4);
  A(4)=modM61q(p+u2-u1,2); A(3)=modM61q(n+v2-v1,4);
#endif
#endif
#else
  const Z61 C1 = 784002893271222362ull;
  const Z61 C2_C1 = 989671222192671703ull;            // c2 - c1
  const Z61 C3_C1 = 117084611814202137ull;            // c3 - c1
  const Z61 S1 = 381307857222696375ull;
  const Z61 S2_S1 = 1251050654277315072ull;           // s2 - s1
  const Z61 S3_S1 = 450576194449256153ull;            // s3 - s1
  const Z61 NS2_S1 = 292176640490986129ull;           // -s2 - s1
  const Z61 NS3_S1 = 1092651100319045048ull;          // -s3 - s1

  // Quick (unreduced) arithmetic, ranges in M61s as in math.cl.  Inputs 0..1+.
  X2qp(&A(1), &A(6));    // A(1) = 0..2+, A(6) = 1-..3+
  X2qp(&A(2), &A(5));    // A(2) = 0..2+, A(5) = 1-..3+
  X2qp(&A(3), &A(4));    // A(3) = 0..2+, A(4) = 1-..3+

  GF61 sum = modM61q(A(1) + A(2) + A(3), 0);     // 0..6+ before the mod
  GF61q cbase = DOT7_MAD(sum, C1, A(0));             // u0 + c1 * sum
  A(0) = modM61q(A(0) + sum, 0);                 // 0..2+ before the mod
  GF61 dsum = modM61q(A(6) + A(5) + A(4), -2);  // the sum of the differences:  3 (1-..3+) - 2 = 1-..7+ before the mod
  GF61q sbase = DOT7_MUL(dsum, S1);                 // s1 * dsum

  // One row at a time, each k's cos and sin products together; the outputs are kept until the last row.  The sin rows start from
  // sbase = s1 * dsum:  each row's s1 term cancels (a row whose s1 term is negative computes its negated sines and swaps its outputs),
  // saving one multiply per row.  Each product of a quick value (sums below 2 M61, differences below 3 M61, dsum below 1+) and a constant
  // gives the n passed to weakModM61q, which keeps pc + qs and pc - qs + K M61 below 2^64 for modM61q.
  GF61q tmp27a = cbase;
  GF61q tmp27b = sbase;
  tmp27a = DOT7_MAD(A(2), C2_C1, tmp27a);
  tmp27b = DOT7_MAD(A(5), S2_S1, tmp27b);
  tmp27a = DOT7_MAD(A(3), C3_C1, tmp27a);
  tmp27b = DOT7_MAD(A(4), S3_S1, tmp27b);
  GF61 pc1 = DOT7_WEAK(tmp27a, 2), qs1 = DOT7_WEAK(tmp27b, 3);   // below 3 M61 and 4 M61
  GF61 y1 = modM61q(pc1 + qs1, 0), y6 = modM61q(pc1 - qs1, 4);   // below 7 M61 before the mods

  GF61q tmp36a = cbase;
  GF61q tmp36b = sbase;
  tmp36a = DOT7_MAD(A(1), C2_C1, tmp36a);
  tmp36b = DOT7_MAD(A(6), NS2_S1, tmp36b);
  tmp36a = DOT7_MAD(A(2), C3_C1, tmp36a);
  tmp36b = DOT7_MAD(A(5), S3_S1, tmp36b);
  GF61 pc2 = DOT7_WEAK(tmp36a, 2), qs2 = DOT7_WEAK(tmp36b, 2);   // below 3 M61 and 3 M61
  GF61 y5 = modM61q(pc2 + qs2, 0), y2 = modM61q(pc2 - qs2, 3);   // below 6 M61 before the mods  (sines negated)

  GF61q tmp45a = cbase;
  GF61q tmp45b = sbase;
  tmp45a = DOT7_MAD(A(1), C3_C1, tmp45a);
  tmp45b = DOT7_MAD(A(6), NS3_S1, tmp45b);
  tmp45a = DOT7_MAD(A(3), C2_C1, tmp45a);
  tmp45b = DOT7_MAD(A(4), NS2_S1, tmp45b);
  GF61 pc3 = DOT7_WEAK(tmp45a, 2), qs3 = DOT7_WEAK(tmp45b, 2);   // below 3 M61 and 3 M61
  GF61 y4 = modM61q(pc3 + qs3, 0), y3 = modM61q(pc3 - qs3, 3);   // below 6 M61 before the mods  (sines negated)

  A(1) = y1; A(6) = y6;
  A(2) = y2; A(5) = y5;
  A(3) = y3; A(4) = y4;
#endif
}

#undef DOT7_MUL
#undef DOT7_MAD
#undef DOT7_WEAK

void OVERLOAD fft7(GF61 *u) { fft7by(u, 0, 1, 7); }

#endif


#undef A
