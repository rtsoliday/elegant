/*************************************************************************\
* Copyright (c) 2026 The University of Chicago, as Operator of Argonne
* National Laboratory.
* This file is distributed subject to a Software License Agreement found
* in the file LICENSE that is included with this distribution.
\*************************************************************************/

/* Frozen-phase linear-energy-gain RF cavity model used by RFCA/RFCW with N_KICKS<=0 and no
 * body-focus model.  Shared, unchanged, by matrix-method tracking (simple_rfca.c), the cavity
 * matrix's reference slip rate (compute_matrices.c), and the CUDA kernel (gpu/gpu_cuda_runtime.cu),
 * so that all three use the same model.  See doc/rfca.tex.  Only the functions the CUDA kernel
 * must call on the device live here; host-only setup functions (rfcaLgEntrancePhaseFromCenter(),
 * rfcaKickPhaseSetup()) are ordinary functions in simple_rfca.c.
 *
 * Each particle's phase psi is set by its arrival time at the entrance and slips linearly through
 * the cavity at the rate kappa = k*(cT/L - iBw), where cT is the particle's own time of flight
 * (times c) and iBw = 1/beta_wave (1 for a traveling wave at c, 0 for a standing wave).  The gain,
 * dGMax*sinc(kappa L/2)*sin(psi + kappa L/2), is distributed linearly in z; with px, py constant the
 * transverse motion (x'=px/pz) and the time of flight are integrated exactly.
 */
#ifndef RFCA_LINEAR_GAIN_H
#define RFCA_LINEAR_GAIN_H

#include <math.h>

#ifdef __CUDACC__
#  define RFCA_LG_FN static __host__ __device__ inline
#else
#  define RFCA_LG_FN static inline
#endif

/* m-th derivative (m=0,1,2) of sinc(u) = sin(u)/u.  The closed forms cancel catastrophically near
 * u=0, so a power series, sum_n (-1)^n u^(2n)/(2n+1)!, differentiated term by term, is used there. */
RFCA_LG_FN double rfcaLgSinc(double u, long m) {
  double sum = 0, term, fact;
  long n, j;
  if (fabs(u) < 0.5) {
    for (n = 0; n < 14; n++) {
      if (2 * n < m)
        continue;
      term = 1;
      for (j = 0; j < m; j++)
        term *= 2 * n - j;
      for (j = 0; j < 2 * n - m; j++)
        term *= u;
      fact = 1;
      for (j = 2; j <= 2 * n + 1; j++)
        fact *= j;
      sum += (n % 2 ? -1 : 1) * term / fact;
    }
    return sum;
  }
  switch (m) {
  case 0:
    return sin(u) / u;
  case 1:
    return (u * cos(u) - sin(u)) / (u * u);
  case 2:
    return -sin(u) / u - 2 * cos(u) / (u * u) + 2 * sin(u) / (u * u * u);
  default:
    return 0;
  }
}

/* Residual f and derivative fp of kappa - k*((G0+G1)/(Pz0+Pz1) - iBw).  Returns 0 if the particle
 * stops (or turns back) for this trial slip.  psi is the entrance phase, or, if atCenter is nonzero,
 * the phase at the cavity center (psi_entrance + kappa L/2), which is then held fixed. */
RFCA_LG_FN long rfcaLgSlipResidual(double kap, double G0, double Pz0, double pt2, double dGMax, double psi,
                                   double L, double k, double iBw, int atCenter, double *f, double *fp) {
  double u, s0, s1, G1, Pz1sq, Pz1, D, dG1, psiC;
  u = kap * L / 2;
  s0 = rfcaLgSinc(u, 0);
  psiC = atCenter ? psi : psi + u;
  G1 = G0 + dGMax * s0 * sin(psiC);
  if (G1 <= 1 || (Pz1sq = G1 * G1 - 1 - pt2) <= 0)
    return 0;
  Pz1 = sqrt(Pz1sq);
  D = Pz0 + Pz1;
  *f = kap - k * ((G0 + G1) / D - iBw);
  s1 = rfcaLgSinc(u, 1);
  dG1 = dGMax * L / 2 * (s1 * sin(psiC) + (atCenter ? 0 : s0 * cos(psiC)));
  *fp = 1 - k * (D - (G0 + G1) * G1 / Pz1) / (D * D) * dG1;
  return 1;
}

/* Solve for the slip rate kappa of a particle with entrance energy G0, longitudinal momentum Pz0,
 * and pt2 = px^2+py^2 (units of mc^2, mc), entrance phase psi, k = omega/c.  Newton's method with an
 * analytic derivative, damped when the residual doesn't decrease, from the entrance-speed estimate.
 * Returns 1 on success, 0 if the particle stops, -1 if the iteration fails to converge. */
RFCA_LG_FN long rfcaLgSolveSlipRate(double G0, double Pz0, double pt2, double dGMax, double psi, double L,
                                    double k, double iBw, int atCenter, double *kappa) {
  double kap, f = 0, fp = 0, dk, fNew = 0, fpNew = 0;
  long iter, ihalf;
  if (k == 0) {
    *kappa = 0;
    return 1;
  }
  kap = k * (G0 / Pz0 - iBw);
  if (!rfcaLgSlipResidual(kap, G0, Pz0, pt2, dGMax, psi, L, k, iBw, atCenter, &f, &fp))
    return 0;
  for (iter = 0; iter < 100; iter++) {
    if (f == 0) {
      *kappa = kap;
      return 1;
    }
    if (fp == 0)
      return -1;
    dk = f / fp;
    for (ihalf = 0; ihalf < 30; ihalf++) {
      if (rfcaLgSlipResidual(kap - dk, G0, Pz0, pt2, dGMax, psi, L, k, iBw, atCenter, &fNew, &fpNew) &&
          (fabs(fNew) < fabs(f) || fabs(dk) <= 1e-14 * (fabs(kap) + k)))
        break;
      dk /= 2;
    }
    if (ihalf == 30)
      return 0;
    kap -= dk;
    f = fNew;
    fp = fpNew;
    if (fabs(dk) <= 1e-14 * (fabs(kap) + k)) {
      *kappa = kap;
      return 1;
    }
  }
  if (fabs(f) <= 1e-12 * (fabs(kap) + k)) {
    *kappa = kap;
    return 1;
  }
  return -1;
}

/* Track one particle through the cavity.  coord[] uses elegant's coordinates (x, x', y, y', s, delta)
 * with s at the entrance already adjusted for any CHANGE_T offset; Pc is the central momentum.
 * psi is the entrance phase.  If fixedGain is nonzero, dgammaFixed is used as the energy gain and
 * there is no slip (LINEARIZE=1).  end1Focus/end2Focus add the thin entrance/exit lenses, whose
 * strengths use the local gradient at each end (the average gain for LINEARIZE=1).
 * On return *dgammaOut and *gammaOut hold the energy gain and entrance energy.  Returns 1 normally,
 * 0 if the particle is lost (stopped), -1 if lost because the slip rate couldn't be found; for a lost
 * particle coord[5] is set to -1. */
RFCA_LG_FN long rfcaLgTrackParticle(double *coord, double Pc, double length, double dGMax, double psi,
                                    int fixedGain, double dgammaFixed, double k, double iBw,
                                    int end1Focus, int end2Focus, double *dgammaOut, double *gammaOut) {
  double P, gamma, beta, root, Pz0, Px, Py, kap, u, dgamma, G1, P1, Pz1sq, Pz1, cTL, Ilog, inverseF;
  double grad1, grad2; /* local gain per length times L, at entrance and exit, for the end lenses */
  long code;

  *dgammaOut = 0;
  P = Pc * (1 + coord[5]);
  gamma = sqrt(P * P + 1);
  *gammaOut = gamma;
  beta = P / gamma;
  /* The end lenses (thin-lens fringe-field focusing) depend on the accelerating gradient at the
   * end, which is set by the phase there: psi at the entrance, psi + kappa L at the exit (the
   * average gain for LINEARIZE).  This is the limit of kick tracking, whose lenses use the first
   * and last kicks.  The entrance lens acts before the body, so the slip rate below is solved with
   * the transverse momentum the particle has inside the cavity. */
  grad1 = fixedGain ? dgammaFixed : dGMax * sin(psi);
  if (end1Focus && length) {
    inverseF = grad1 / (2 * gamma * length);
    coord[1] -= coord[0] * inverseF;
    coord[3] -= coord[2] * inverseF;
  }
  if (fixedGain)
    grad2 = dgamma = dgammaFixed;
  else {
    root = sqrt(1 + coord[1] * coord[1] + coord[3] * coord[3]);
    Pz0 = P / root;
    if ((code = rfcaLgSolveSlipRate(gamma, Pz0, P * P - Pz0 * Pz0, dGMax, psi, length, k, iBw, 0, &kap)) != 1) {
      coord[5] = -1;
      return code;
    }
    u = kap * length / 2;
    dgamma = dGMax * rfcaLgSinc(u, 0) * sin(psi + u);
    grad2 = dGMax * sin(psi + 2 * u);
  }
  *dgammaOut = dgamma;

  G1 = gamma + dgamma;
  root = sqrt(1 + coord[1] * coord[1] + coord[3] * coord[3]);
  Pz0 = P / root;
  Px = coord[1] * Pz0;
  Py = coord[3] * Pz0;
  if (G1 <= 1 || (Pz1sq = G1 * G1 - 1 - Px * Px - Py * Py) <= 0) {
    coord[5] = -1;
    return 0;
  }
  Pz1 = sqrt(Pz1sq);
  P1 = sqrt(G1 * G1 - 1);
  cTL = (gamma + G1) / (Pz0 + Pz1); /* c*(time of flight)/length */
  if (length) {
    /* integral of dz/pz for the linear energy profile, (L/dgamma)*ln((G1+Pz1)/(G0+Pz0)) */
    if (dgamma)
      Ilog = length * log1p(dgamma * (1 + cTL) / (gamma + Pz0)) / dgamma;
    else
      Ilog = length / Pz0;
    coord[0] += Px * Ilog;
    coord[2] += Py * Ilog;
  }
  coord[1] = Px / Pz1;
  coord[3] = Py / Pz1;
  coord[4] = P1 / G1 * (coord[4] / beta + length * cTL);
  coord[5] = (P1 - Pc) / Pc;
  if (end2Focus && length) {
    inverseF = -grad2 / (2 * G1 * length);
    coord[1] -= coord[0] * inverseF;
    coord[3] -= coord[2] * inverseF;
  }
  return 1;
}

#endif
