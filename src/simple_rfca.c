/*************************************************************************\
* Copyright (c) 2002 The University of Chicago, as Operator of Argonne
* National Laboratory.
* Copyright (c) 2002 The Regents of the University of California, as
* Operator of Los Alamos National Laboratory.
* This file is distributed subject to a Software License Agreement found
* in the file LICENSE that is included with this distribution. 
\*************************************************************************/

/* file: simple_rfca.c
 * contents: simple_rf_cavity()
 *
 * Michael Borland, 1991
 */
#include "mdb.h"
#include "track.h"
#include "rfcaLinearGain.h"
#ifdef HAVE_GPU
#  include "gpu_simple_rfca.h"
#endif

void add_to_particle_energy2(double *coord, double timeOfFlight, double Po, double dgamma, double dpx, double dpy);

static char *fiducialModeChoice[4] = {
  "light",
  "tmean",
  "first",
  "pmaximum",
};

long trackRfCavityWithWakes(double **part, int64_t np, RFCA *rfca, double **accepted,
                            double *P_central, double zEnd, long iPass, RUN *run,
                            CHARGE *charge, WAKE *wake, TRWAKE *trwake, LSCKICK *LSCKick,
                            long wakesAtEnd);

unsigned long parseFiducialMode(char *modeString) {
  long code;

  if (!modeString)
    return FID_MODE_TMEAN;
  switch (code = match_string(modeString, fiducialModeChoice, 4, 0)) {
  case 0:
  case 1:
  case 2:
  case 3:
    return FID_MODE_LIGHT << code;
  default:
    return 0;
  }
}

static long fiducializationBunch = -1;
static int64_t idSlotsPerBunch = -1;
void setFiducializationBunch(long b, int64_t n) {
  fiducializationBunch = b;
  idSlotsPerBunch = n;
#if USE_MPI && MPI_DEBUG
  printf("Fiducialization will use bunch %ld, idSlotsPerBunch=%" PRId64 "\n",
         fiducializationBunch, idSlotsPerBunch);
  fflush(stdout);
#endif
}

/* --- tracking-clock register --------------------------------------------
 * Macro-scale absolute time (seconds) that is deliberately NOT carried in
 * part[][4] (=beta*c*t), so intra-bunch precision is preserved even in
 * long-timescale (multi-step / many-turn) simulations.  Time-dependent
 * consumers and time outputs reconstruct the true absolute time as
 *     t_true = part[][4]/(c*beta) + trackingClockOffset().
 *   base  : per-step macro offset (P1, set from run_control step_frequency);
 *           set once per step and persists.
 *   accum : per-turn CHANGE_T removals (P2); reset at the top of each
 *           do_tracking() call.
 * The base/accum split keeps the per-step base (set in track_beam before
 * do_tracking) safe from the accum reset performed inside do_tracking.
 *
 * Precision.  The state is kept in portable double arithmetic: accum plus an exact (two-sum)
 * compensation word, so together they hold the sum to about 106 bits on every IEEE platform
 * and every MPI rank.  Phases are formed by reducing the time modulo the consumer's period
 * before multiplying by omega (see clockReducedPhase()), so the large integer number of cycles
 * never enters the result.  The reduction uses whichever is more precise on the platform:
 * long double if its significand is wider than double-double's (~106 bits, e.g., IEEE quad), otherwise
 * double-double arithmetic (x86-64 long double has 64 bits; MSVC's long double is double).  This is
 * decided at run time by measuring the long double significand (clockLongDoubleBits()); sizeof()
 * can't tell, since x86 extended and IEEE quad are both 16 bytes.  So a wider long double is used
 * automatically, with no recoding.
 */

static double trackingClockBase_s = 0.0;
static double trackingClockAccum_s = 0.0;   /* plain running sum -> trackingClockOffset() */
static double trackingClockAccumC_s = 0.0;  /* compensation (low word): sum of exact rounding errors */

/* error-free transforms for double-double arithmetic */
static void clockTwoSum(double a, double b, double *s, double *e) {
  double bb;
  *s = a + b;
  bb = *s - a;
  *e = (a - (*s - bb)) + (b - bb);
}

static CLOCK_DD clockQuickTwoSum(double a, double b) {
  /* requires |a| >= |b| or a == 0 */
  CLOCK_DD r;
  r.hi = a + b;
  r.lo = b - (r.hi - a);
  return r;
}

/* (a + b + c) as a normalized double-double; c is a small correction */
static CLOCK_DD clockSum3(double a, double b, double c) {
  double s, e;
  clockTwoSum(a, b, &s, &e);
  return clockQuickTwoSum(s, e + c);
}

static CLOCK_DD clockDDAdd(CLOCK_DD x, CLOCK_DD y) {
  double s, e;
  clockTwoSum(x.hi, y.hi, &s, &e);
  return clockQuickTwoSum(s, e + (x.lo + y.lo));
}

static CLOCK_DD clockDDSub(CLOCK_DD x, CLOCK_DD y) {
  double s, e;
  clockTwoSum(x.hi, -y.hi, &s, &e);
  return clockQuickTwoSum(s, e + (x.lo - y.lo));
}

/* Significand width of long double in bits, measured once at run time: the number of halvings of
 * eps before 1 + eps rounds to 1.  volatile forces each sum to be rounded to long double.  Gives 53
 * where long double is double (MSVC), 64 for x86 extended, 113 for IEEE quad. */
static int clockLongDoubleBits(void) {
  static int bits = 0;
  if (!bits) {
    volatile long double one = 1, eps = 1, sum;
    int n = 0;
    do {
      eps /= 2;
      sum = one + eps;
      n++;
    } while (sum != one && n < 1024);
    bits = n; /* 1 + 2^-(n-1) was representable, 1 + 2^-n was not: n significand bits */
  }
  return bits;
}

/* omega * (t modulo 2*PI/omega), in [0, 2*PI), omega > 0, in long double arithmetic */
static double clockReducedPhaseLongDouble(CLOCK_DD t, double omega) {
  /* 2*PI to full long double precision (PIx2 is only a double) */
  const long double twoPi = 6.283185307179586476925286766559005768394338798750211641949889L;
  long double off, period, resid, phase;
  off = (long double)t.hi + (long double)t.lo;
  period = twoPi / (long double)omega;
  resid = fmodl(off, period); /* exact remainder */
  if (resid < 0)
    resid += period;
  phase = (long double)omega * resid;
  if (phase >= twoPi)
    phase -= twoPi;
  return (double)phase;
}

/* omega * (t modulo 2*PI/omega), in [0, 2*PI), omega > 0, in double-double arithmetic */
static double clockReducedPhaseDD(CLOCK_DD t, double omega) {
  /* 2*PI as a double-double */
  const double twoPiHi = 6.283185307179586232e+00, twoPiLo = 2.449293598294706414e-16;
  CLOCK_DD period, nT, r;
  double q1, p, pe, n, phase;
  long i;
  /* period = 2*PI/omega as a double-double */
  q1 = twoPiHi / omega;
  p = q1 * omega;
  pe = fma(q1, omega, -p); /* exact: q1*omega = p + pe */
  period = clockQuickTwoSum(q1, (((twoPiHi - p) - pe) + twoPiLo) / omega);
  /* subtract n whole periods; n*period is formed exactly to double-double precision */
  n = floor((t.hi + t.lo) / period.hi);
  p = n * period.hi;
  pe = fma(n, period.hi, -p) + n * period.lo;
  nT = clockQuickTwoSum(p, pe);
  r = clockDDSub(t, nT);
  /* n may be off by one from rounding of the quotient */
  for (i = 0; i < 4 && r.hi < 0; i++)
    r = clockDDAdd(r, period);
  for (i = 0; i < 4 && (r.hi > period.hi || (r.hi == period.hi && r.lo >= period.lo)); i++)
    r = clockDDSub(r, period);
  phase = omega * r.hi + omega * r.lo;
  if (phase >= PIx2)
    phase -= PIx2;
  if (phase < 0)
    phase += PIx2;
  return phase;
}

/* omega * (t modulo 2*PI/omega), in [0, 2*PI).  t is a double-double time.  Uses long double only if
 * it is more precise than double-double (more than 2*53 significand bits). */
static double clockReducedPhase(CLOCK_DD t, double omega) {
  double phase;
  if (omega == 0)
    return 0.0;
  if (omega < 0) {
    /* (-omega*t) mod 2*PI = 2*PI - (omega*t mod 2*PI) */
    phase = clockReducedPhase(t, -omega);
    return phase == 0 ? 0 : PIx2 - phase;
  }
  if (clockLongDoubleBits() > 2 * 53)
    return clockReducedPhaseLongDouble(t, omega);
  return clockReducedPhaseDD(t, omega);
}

void setTrackingClockBase(double t_s) {
  trackingClockBase_s = t_s;
}

void resetTrackingClock(void) {
  trackingClockAccum_s = 0.0;
  trackingClockAccumC_s = 0.0;
}

void accumulateTrackingClock(double dt_s) {
  /* The plain sum trackingClockAccum_s drives trackingClockOffset() and is
   * bit-for-bit what it was before, so the linear-difference consumers (HOM damping,
   * ionEffects drift interval) are unaffected.  The compensation word collects the exact
   * rounding error of each addition, so accum + accumC holds the sum to double-double
   * precision for the phase functions below. */
  double t, e;
  clockTwoSum(trackingClockAccum_s, dt_s, &t, &e);
  trackingClockAccumC_s += e;
  trackingClockAccum_s = t;
}

double trackingClockOffset(void) {
  return trackingClockBase_s + trackingClockAccum_s;
}

/* Reduced clock phase for a time-dependent consumer of angular frequency
 * omega: returns (omega * trueOffset) wrapped into [0, 2*PI).  CHANGE_T
 * subtracts a whole number of RF fundamental periods from part[][4] each
 * turn and (Bundle P2) accumulates the removed time here; a consumer whose
 * frequency is NOT an integer harmonic of that fundamental cannot simply
 * drop the offset from its phase advance.  Instead it adds the difference
 * of this quantity across the gap. */
double trackingClockPhase(double omega) {
  return clockReducedPhase(clockSum3(trackingClockBase_s, trackingClockAccum_s, trackingClockAccumC_s), omega);
}

/* CHANGE_T-only clock: the time removed by CHANGE_T=1 so far, excluding the step_frequency base.  RF
 * cavities that do not themselves have CHANGE_T=1 see particle times that have been reduced by whole
 * periods of the CHANGE_T cavity.  To recover their true phase they add the phase, at their own
 * frequency, of the time removed since they were fiducialized.  Leaving out the base keeps cavity
 * behavior across steps unchanged.  (&fast_orbit_feedback continues the accumulator across its
 * do_tracking calls with CONTINUE_TRACKING_RUN, so this needs no special handling.) */
CLOCK_DD trackingClockChangeTValue(void) {
  return clockQuickTwoSum(trackingClockAccum_s, trackingClockAccumC_s);
}

/* The clock offset excluding CHANGE_T removals, for consumers whose own time accumulator already runs on
 * laboratory time (e.g., RAMPRF's Ts) and so must not add the CHANGE_T time again: the step_frequency
 * base. */
double trackingClockOffsetExcludingChangeT(void) {
  return trackingClockBase_s;
}

double trackingClockChangeTSince(CLOCK_DD mark) {
  CLOCK_DD d = clockDDSub(trackingClockChangeTValue(), mark);
  return d.hi + d.lo;
}

double trackingClockChangeTPhaseSince(double omega, CLOCK_DD mark) {
  CLOCK_DD elapsed;
  elapsed = clockDDSub(trackingClockChangeTValue(), mark);
  if (omega == 0 || (elapsed.hi == 0 && elapsed.lo == 0))
    return 0.0;
  return clockReducedPhase(elapsed, omega);
}

/* An rf element's fiducial phase is -omegaFiducial*t0, with t0 measured in reduced time, i.e., after CHANGE_T
 * had removed time mark.  The CHANGE_T=0 fiducial phase is -omegaFiducial*(t0+mark).  The phase compensation
 * (trackingClockChangeTPhaseSince) restores the time removed since mark at the present frequency omega, so
 * the remaining difference is (omega-omegaFiducial)*mark mod 2*PI.  It is zero unless the element has been
 * retuned since setting its phase (modulate_elements, ramp_elements, ...) or took its phase from a shared
 * phase reference set at another frequency (including FREQ=0, for which omegaFiducial=0). */
double changeTFiducialMarkPhase(CLOCK_DD mark, double omega, double omegaFiducial) {
  double dOmega;
  if (omega == 0 || (mark.hi == 0 && mark.lo == 0))
    return 0.0;
  if ((dOmega = omega - omegaFiducial) == 0)
    return 0.0;
  return clockReducedPhase(mark, dOmega);
}

/* The CHANGE_T cavity removes whole periods of its frequency at the time of each removal, so it needs
 * no phase compensation as long as that frequency never changes.  If it does change (modulate_elements,
 * ramp_elements, &fast_orbit_feedback, ...), the time removed earlier at other frequencies is not a
 * whole number of periods at the present one, and without compensation the cavity's phase would differ
 * from the CHANGE_T=0 result by omega*(that time) mod 2*PI.  rfcaChangeTNoteFrequency() records the
 * CHANGE_T clock when the frequency changes; call it before the pass's own removal, which is at the new
 * frequency.  A clock that went backward (reset for a new do_tracking call) restarts the record. */
static void rfcaChangeTNoteFrequency(RFCA *rfca) {
  CLOCK_DD now, d;
  now = trackingClockChangeTValue();
  if (rfca->freq != rfca->changeTFreq) {
    rfca->changeTFreq = rfca->freq;
    rfca->changeTFreqClock = now;
    return;
  }
  d = clockDDSub(now, rfca->changeTFreqClock);
  if (d.hi < 0 || (d.hi == 0 && d.lo < 0))
    rfca->changeTFreqClock = now;
}

/* The CHANGE_T cavity's phase compensation: the phase, at its present frequency, of the time removed
 * since fiducialization at other frequencies.  Exactly zero if the frequency hasn't changed since. */
static double rfcaChangeTProducerPhase(RFCA *rfca, double omega) {
  CLOCK_DD d;
  d = clockDDSub(rfca->changeTFreqClock, rfca->clockMark);
  if (omega == 0 || d.hi < 0 || (d.hi == 0 && d.lo <= 0))
    return 0.0;
  return clockReducedPhase(d, omega);
}

/* Phase continuity across frequency changes made during tracking by &fast_orbit_feedback.  The cavity phase is
 * referencePhase + omega*t, so changing omega by dOmega at time t would make it jump by dOmega*t; a real rf source
 * changes frequency without a phase jump, so the cavity adds -dOmega*t from then on (accumulated into a corrected
 * copy of the reference phase, in the order the actuator once applied it to the reference itself).  This is kept in the cavity,
 * not in its phase reference: the reference may be shared with cavities that are retuned differently or not at
 * all, and a cavity that takes its phase from a reference set by another one would otherwise get no correction.
 * The correction belongs to the reference phase it was made against, and is dropped if the cavity's reference is
 * established anew (re-fiducialization at the new frequency needs none).  Does nothing if the reference isn't set
 * yet, since the cavity will then fiducialize at the new frequency. */
void rfcaNoteFrequencyChange(RFCA *rfca, double dOmega, double t) {
  double referencePhase;
  if (!rfca->phase_reference || get_phase_reference(&referencePhase, rfca->phase_reference) != REF_PHASE_RETURNED)
    return;
  if (!rfca->freqChanged || referencePhase != rfca->freqChangeRefPhase) {
    rfca->freqChanged = 1;
    rfca->freqChangeRefPhase = rfca->freqChangePhase = referencePhase;
  }
  rfca->freqChangePhase -= dOmega * t;
}

/* The phase to use in place of the reference phase, allowing for frequency changes (see rfcaNoteFrequencyChange):
 * the corrected phase if the cavity is still using the reference phase it was corrected from, else the reference
 * phase itself (and the correction is forgotten). */
/* A nested tracking call (see trackingIsNested() in do_tracking.c) must leave the cavity as the outer run has it:
 * it mustn't establish a phase reference from its test particles (e.g., if the outer run hasn't reached the cavity
 * yet on this pass), nor change the cavity's fiducial or frequency-change records.  So it works on a private copy,
 * which is discarded: returns copy (filled from rfca) in a nested call, else rfca.  With a copy, the caller mustn't
 * set the phase reference. */
RFCA *rfcaNestedPrivateCopy(RFCA *rfca, RFCA *copy) {
  if (!trackingIsNested())
    return rfca;
  if (rfca->phase_reference == 0) /* give the cavity its reference number, as the outer run would */
    rfca->phase_reference = unused_phase_reference();
  *copy = *rfca;
  return copy;
}

double rfcaFrequencyChangedPhase(RFCA *rfca, double referencePhase) {
  if (!rfca->freqChanged)
    return referencePhase;
  if (referencePhase != rfca->freqChangeRefPhase) {
    rfca->freqChanged = 0;
    return referencePhase;
  }
  return rfca->freqChangePhase;
}

long getFiducializationPidRange(unsigned long mode, int64_t *startPID,
                                int64_t *endPID) {
  if (!startPID || !endPID)
    return 0;
  if (fiducializationBunch < 0 || idSlotsPerBunch <= 0 ||
      mode & FID_MODE_FULLBEAM) {
    *startPID = *endPID = -1;
  } else {
    *startPID = fiducializationBunch * idSlotsPerBunch + 1;
    *endPID = *startPID + idSlotsPerBunch - 1;
  }
  return 1;
}

double findFiducialTime(double **part, int64_t np, double s0, double sOffset,
                        double p0, unsigned long mode) {
  double tFid = 0.0;
  int64_t i;
  int64_t startPID, endPID;

  getFiducializationPidRange(mode, &startPID, &endPID);
#if USE_MPI
  mpiAbort = 0;
#  if MPI_DEBUG
  printf("startPID = %" PRId64 ", endPID = %" PRId64 "\n", startPID, endPID);
#  endif
#endif

  /* TEMPORARILY not using the GPU code until it can be updated to match the non-GPU code */
  /*
#ifdef HAVE_GPU
  if(getElementOnGpu()){
    startGpuTimer();
    tFid = gpu_findFiducialTime(np, s0, sOffset, p0, mode);
#ifdef GPU_VERIFY     
    startCpuTimer();
    findFiducialTime(part, np, s0, sOffset, p0, mode);
    compareGpuCpu(np, "findFiducialTime");
#endif
    return tFid;
  }
#endif
  */

  if (mode & FID_MODE_LIGHT) {
    printf("Performing \"light\" mode fiducialization with s0=%21.15e, sOffset=%21.15e\n",
           s0, sOffset);
    tFid = (s0 + sOffset) / c_mks;
  } else if (mode & FID_MODE_FIRST) {
#if (!USE_MPI)
    long found = 0;
    if (np) {
      for (i = 0; i < np; i++) {
        if ((startPID < 0 && endPID < 0) || (part[i][6] >= startPID && part[i][6] <= endPID)) {
          tFid = (part[i][4] + sOffset) / (c_mks * beta_from_delta(p0, part[i][5]));
          found = 1;
          break;
        }
      }
    }
    if (!found)
      bombElegant("No available particle for the FID_MODE_FIRST mode in findFiducialTime", NULL);
#else
    if (distributedBeam) {
      if (myid == 1) { /* If the first particle is lost, Pelegant and elegant will not have the same fiducial time */
        long found = 0;
        if (np) {
          for (i = 0; i < np; i++) {
            if ((startPID < 0 && endPID < 0) || (part[i][6] >= startPID && part[i][6] <= endPID)) {
              tFid = (part[i][4] + sOffset) / (c_mks * beta_from_delta(p0, part[i][5]));
              found = 1;
              break;
            }
          }
        }
        if (!found)
          mpiAbort = MPI_ABORT_RF_FIDUCIALIZATION_ERROR;
      }
      MPI_Bcast(&tFid, 1, MPI_DOUBLE, 1, MPI_COMM_WORLD);
    } else {
      /* Replicated beam (e.g. rank-parallel optimization): each rank holds the
         full beam and computes tFid locally, exactly as the serial path does.
         No collective here — ranks may diverge in control flow. */
      long found = 0;
      if (np) {
        for (i = 0; i < np; i++) {
          if ((startPID < 0 && endPID < 0) || (part[i][6] >= startPID && part[i][6] <= endPID)) {
            tFid = (part[i][4] + sOffset) / (c_mks * beta_from_delta(p0, part[i][5]));
            found = 1;
            break;
          }
        }
      }
      if (!found)
        bombElegant("No available particle for the FID_MODE_FIRST mode in findFiducialTime", NULL);
    }
#endif
  } else if (mode & FID_MODE_PMAX) {
    long ibest;
    int64_t i;
    double best;
#if (!USE_MPI)
    best = part[0][5];
#else /* np could be 0 for some of the slave processors */
    best = -DBL_MAX;
#endif
    ibest = -1;
    if (isSlave || !distributedBeam)
      for (i = 0; i < np; i++) {
        if (((startPID < 0 && endPID < 0) || (part[i][6] >= startPID && part[i][6] <= endPID)) && best < part[i][5]) {
          best = part[i][5];
          ibest = i;
        }
      }
#if (!USE_MPI)
    if (ibest >= 0 && ibest < np)
      tFid = (part[ibest][4] + sOffset) / (c_mks * beta_from_delta(p0, part[ibest][5]));
    else
      bombElegant("No available particle for RF cavity fiducialization", NULL);
#else
    if (distributedBeam) {
      double sBest;
      struct {
        double val;
        int rank;
      } in, out;
      MPI_Comm_rank(MPI_COMM_WORLD, &(in.rank));
      in.val = best;
      /* find the global best value and its location, i.e., on which processor */
      MPI_Allreduce(&in, &out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
      best = out.val;
      /* broadcast the part[ibest][4] corresponding to the global best value */
      if (in.rank == out.rank) {
        if (ibest >= 0 && ibest < np)
          sBest = part[ibest][4];
        else {
          sBest = -DBL_MAX;
          mpiAbort = MPI_ABORT_RF_FIDUCIALIZATION_ERROR;
        }
      }
      MPI_Bcast(&sBest, 1, MPI_DOUBLE, out.rank, MPI_COMM_WORLD);
      tFid = (sBest + sOffset) / (c_mks * beta_from_delta(p0, best));
    } else {
      if (ibest >= 0 && ibest < np)
        tFid = (part[ibest][4] + sOffset) / (c_mks * beta_from_delta(p0, part[ibest][5]));
      else {
        tFid = -DBL_MAX;
        mpiAbort = MPI_ABORT_RF_FIDUCIALIZATION_ERROR;
      }
    }
#endif
  } else if (mode & FID_MODE_TMEAN) {
    double tsum = 0;
    int64_t ip, nsum = 0;
#ifdef USE_KAHAN
    double error = 0.0;
#endif
#if USE_MPI && MPI_DEBUG
    printf("fiducializing using TMEAN, isSlave=%ld, distributedBeam=%ld\n", isSlave, distributedBeam);
    fflush(stdout);
#endif

    if (isSlave || !distributedBeam) {
#if USE_MPI && MPI_DEBUG
      printf("doing fiducilization sum for %" PRId64 " particles\n", np);
      fflush(stdout);
#endif
      for (ip = tsum = 0; ip < np; ip++) {
        if ((startPID < 0 && endPID < 0) || (part[ip][6] >= startPID && part[ip][6] <= endPID)) {
#ifndef USE_KAHAN
          tsum += (part[ip][4] + sOffset) / (c_mks * beta_from_delta(p0, part[ip][5]));
#else
          tsum = KahanPlus(tsum, (part[ip][4] + sOffset) / (c_mks * beta_from_delta(p0, part[ip][5])), &error);
#endif
          nsum++;
        }
      }
    }
#if (!USE_MPI)
    if (nsum > 0)
      tFid = tsum / nsum;
    else
      bombElegant("No available particle for RF cavity fiducilization", NULL);
#else
#  if MPI_DEBUG
    printf("tsum = %le, nsum = %" PRId64 "\n", tsum, nsum);
    fflush(stdout);
#  endif
    if (distributedBeam) {
      if (USE_MPI) {
        double tsum_total;
        int64_t nsum_total;

        if (isMaster) {
          tsum = 0.0;
          nsum = 0;
        }
        MPI_Allreduce(&nsum, &nsum_total, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#  ifndef USE_KAHAN
        MPI_Allreduce(&tsum, &tsum_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#  else
        tsum_total = KahanParallel(tsum, error, MPI_COMM_WORLD);
#  endif
#  if MPI_DEBUG
        printf("tsum total = %le, nsum total = %" PRId64 "\n", tsum_total, nsum_total);
        fflush(stdout);
#  endif
        if (nsum_total > 0)
          tFid = tsum_total / nsum_total;
        else {
          tFid = -DBL_MAX;
          mpiAbort = MPI_ABORT_RF_FIDUCIALIZATION_ERROR;
        }
      }
    } else {
#  if MPI_DEBUG
      printf("Found %" PRId64 " particles for fiducialization\n", np);
      fflush(stdout);
#  endif
      if (np > 0)
        tFid = tsum / np;
      else {
        tFid = -DBL_MAX;
        mpiAbort = MPI_ABORT_RF_FIDUCIALIZATION_ERROR;
      }
    }
#endif
  } else
    bombElegant("invalid fiducial mode in findFiducialTime", NULL);

#ifdef DEBUG
  printf("Fiducial time (mode %lx): %21.15e\n", mode, tFid);
#endif
  return tFid;
}

/* For PHASE_AT_CENTER: given the reference particle's (central momentum P0, on axis) phase phiC at the
 * cavity center, return its entrance phase phiC - kappa0 L/2 and its slip rate kappa0.  Tracking with
 * this entrance phase gives the reference particle the center phase phiC.  Return codes as for
 * rfcaLgSolveSlipRate(). */
long rfcaLgEntrancePhaseFromCenter(double P0, double dGMax, double phiC, double L, double k, double iBw,
                                   double *phiEntrance, double *kappa0) {
  double kap = 0;
  long code;
  code = rfcaLgSolveSlipRate(sqrt(P0 * P0 + 1), P0, 0.0, dGMax, phiC, L, k, iBw, 1, &kap);
  *kappa0 = kap;
  *phiEntrance = phiC - kap * L / 2;
  return code;
}

/* Phase setup for kick tracking (N_KICKS=N>0), which gives kick ik, at z_ik=(ik+1/2)L/N, the phase
 *   omega*(t_ik - iBw*ik*L/(N c)) + phaseFiducial + PHASE + *shift
 * where t_ik is the arrival time there and phaseFiducial = -omega*t0, with t0 the fiducial (or
 * T_REFERENCE) time at s = *sOffset past the entrance.  So that this matches the matrix method, the
 * fiducial is at the center (sOffset=L/2) if atCenter, else at the entrance (sOffset=0), and *shift
 * is chosen so that the reference particle (P0, on axis, at the fiducial time) sees the wave phase
 * PHASE (phi, radians) at the cavity center, or at the entrance.  For the center, the reference
 * particle's arrival time there, tc, is found self-consistently by tracking it through the kicks
 * upstream of the center (dGMax is the total peak gain).  With LOCK_PHASE, times are measured from
 * the bunch's average at the first kick instead of from t0, and *lockShift replaces *shift.
 * Returns 1, or 0 if the reference particle stops. */
long rfcaKickPhaseSetup(double P0, double dGMax, double phi, double L, long N, double omega, double iBw,
                        int atCenter, double *sOffset, double *shift, double *lockShift) {
  double c = 299792458.0, k = omega / c, l, beta0, tc, t, z, zk, gamma, beta, tcHalf;
  long ik, iter;

  if (N < 1)
    N = 1;
  l = L / N;
  beta0 = P0 / sqrt(P0 * P0 + 1);
  if (!atCenter) {
    *sOffset = 0;
    *shift = -k * iBw * l / 2;
    *lockShift = *shift + omega * l / (2 * beta0 * c);
    return 1;
  }
  *sOffset = L / 2;
  tcHalf = L / (2 * beta0 * c);
  tc = tcHalf;
  for (iter = 0; iter < 100; iter++) {
    gamma = sqrt(P0 * P0 + 1);
    beta = beta0;
    t = z = 0;
    for (ik = 0; 2 * ik + 1 < N; ik++) {
      zk = (ik + 0.5) * l;
      t += (zk - z) / (beta * c);
      z = zk;
      gamma += dGMax / N * sin(omega * (t - tc) - k * iBw * (zk - L / 2) + phi);
      if (gamma <= 1)
        return 0;
      beta = sqrt(1 - 1 / (gamma * gamma));
    }
    t += (L / 2 - z) / (beta * c);
    if (fabs(t - tc) <= 1e-15 * tc) {
      tc = t;
      break;
    }
    tc = t;
  }
  *shift = -omega * (tc - tcHalf) + k * iBw * (L - l) / 2;
  *lockShift = *shift - omega * (L - l) / (2 * beta0 * c);
  return 1;
}

#ifdef HAVE_GPU
/* The reference each particle of a frequency-map batch set at an RFCA on its first turn (see
 * simple_rf_cavity()), by particle ID.  Forgotten when a particle's tracking run starts
 * (rfcaForgetTuneReferences()), and carried to the particle's new ID in the second interval
 * (rfcaRemapTuneReferences()). */
typedef struct {
  RFCA *rfca;
  int64_t n;
  char *set;
  double *phaseFiducial, *omegaFiducial;
  CLOCK_DD *clockMark;
} RFCA_TUNE_REFERENCES;
static RFCA_TUNE_REFERENCES *rfcaTuneReference = NULL;
static long rfcaTuneReferences = 0;

void rfcaForgetTuneReferences(double **rows, int64_t n) {
  long i;
  int64_t ip, id;
  for (i = 0; i < rfcaTuneReferences; i++)
    for (ip = 0; ip < n; ip++)
      if ((id = (int64_t)rows[ip][particleIDIndex]) >= 0 && id < rfcaTuneReference[i].n)
        rfcaTuneReference[i].set[id] = 0;
}

/* particle ID k+1 of a frequency map's second interval was ID oldIndex[k]+1 in the first; oldIndex increases */
void rfcaRemapTuneReferences(const long *oldIndex, long n) {
  long i, k;
  int64_t from, to;
  RFCA_TUNE_REFERENCES *r;
  for (i = 0; i < rfcaTuneReferences; i++) {
    r = rfcaTuneReference + i;
    for (k = 0; k < n; k++) {
      from = oldIndex[k] + 1;
      to = k + 1;
      if (to >= r->n)
        break;
      if (from < r->n && r->set[from]) {
        r->set[to] = 1;
        r->phaseFiducial[to] = r->phaseFiducial[from];
        r->omegaFiducial[to] = r->omegaFiducial[from];
        r->clockMark[to] = r->clockMark[from];
      } else
        r->set[to] = 0;
    }
  }
}

static RFCA_TUNE_REFERENCES *rfcaTuneReferencesFor(RFCA *rfca, int64_t id) {
  long i;
  RFCA_TUNE_REFERENCES *r;
  for (i = 0; i < rfcaTuneReferences; i++)
    if (rfcaTuneReference[i].rfca == rfca)
      break;
  if (i == rfcaTuneReferences) {
    rfcaTuneReference = (RFCA_TUNE_REFERENCES *)SDDS_Realloc(rfcaTuneReference,
                                                             sizeof(*rfcaTuneReference) * (rfcaTuneReferences + 1));
    memset(rfcaTuneReference + i, 0, sizeof(*rfcaTuneReference));
    rfcaTuneReference[i].rfca = rfca;
    rfcaTuneReferences++;
  }
  r = rfcaTuneReference + i;
  if (id >= r->n) {
    int64_t n = id + 1 > 2 * r->n ? id + 1 : 2 * r->n;
    r->set = (char *)SDDS_Realloc(r->set, sizeof(*r->set) * n);
    r->phaseFiducial = (double *)SDDS_Realloc(r->phaseFiducial, sizeof(*r->phaseFiducial) * n);
    r->omegaFiducial = (double *)SDDS_Realloc(r->omegaFiducial, sizeof(*r->omegaFiducial) * n);
    r->clockMark = (CLOCK_DD *)SDDS_Realloc(r->clockMark, sizeof(*r->clockMark) * n);
    if (!r->set || !r->phaseFiducial || !r->omegaFiducial || !r->clockMark)
      bombElegant("memory allocation failure (rfcaTuneReferencesFor)", NULL);
    memset(r->set + r->n, 0, n - r->n);
    r->n = n;
  }
  return r;
}
#endif

long simple_rf_cavity(
  double **part, int64_t np, RFCA *rfca, double **accepted, double *P_central, double zEnd) {

#ifdef HAVE_GPU
  int64_t nLeft;
#  ifdef GPU_VERIFY
  double P_central_input = *P_central;
#  endif

  if (gpuTuneOwnRfReference() && rfca && rfca->volt != 0 && np > 0 && !getElementOnGpu()) {
    /* A batch of a frequency map: elegant would track these particles one at a time, one turn for
     * each do_tracking() call, and with reset_rf_for_each_step the first turn's call deletes the phase
     * references and clears fiducial_seen; later turns keep the reference that particle set.  So each
     * particle is a beam of its own here: it sets its reference on its first turn, which is kept by
     * particle ID and restored on later turns.  A particle the cavity removes is swapped to the end, as
     * in any element. */
    int64_t ip, id;
    RFCA_TUNE_REFERENCES *r;

    nLeft = np;
    for (ip = 0; ip < nLeft; ip++) {
      long survived;
      id = (int64_t)part[ip][particleIDIndex];
      if (id < 0)
        bombElegant("invalid particle ID in batched tune tracking (simple_rf_cavity)", NULL);
      r = rfcaTuneReferencesFor(rfca, id);
      delete_phase_references();
      if ((rfca->fiducial_seen = r->set[id])) {
        rfca->phase_fiducial = r->phaseFiducial[id];
        rfca->omegaFiducial = r->omegaFiducial[id];
        rfca->clockMark = r->clockMark[id];
      }
      survived = trackRfCavityWithWakes(part + ip, 1, rfca, accepted ? accepted + ip : NULL, P_central, zEnd, 0,
                                        NULL, NULL, NULL, NULL, NULL, 0) == 1;
      if (!r->set[id] && rfca->fiducial_seen) {
        r->set[id] = 1;
        r->phaseFiducial[id] = rfca->phase_fiducial;
        r->omegaFiducial[id] = rfca->omegaFiducial;
        r->clockMark[id] = rfca->clockMark;
      }
      if (!survived) {
        double *lost = part[ip];
        part[ip] = part[nLeft - 1];
        part[nLeft - 1] = lost;
        if (accepted) {
          lost = accepted[ip];
          accepted[ip] = accepted[nLeft - 1];
          accepted[nLeft - 1] = lost;
        }
        nLeft--;
        ip--;
      }
    }
    return nLeft;
  }
  if (getElementOnGpu()) {
    startGpuTimer();
    nLeft = gpu_trackRfCavityWithWakes(np, rfca, accepted, P_central, zEnd, 0,
                                       NULL, NULL, NULL, NULL, NULL, 0);
#  ifdef GPU_VERIFY
    if (getElementOnGpu()) {
#    if USE_MPI
      /* the device path made trackRfCavityWithWakes()'s collective calls (gpu_trackRfCavityWithWakes());
       * the reference run on this rank's particles makes none */
      long distributedBeamSaved = distributedBeam;
      distributedBeam = 0;
#    endif
      startCpuTimer();
      trackRfCavityWithWakes(part, np, rfca, accepted, &P_central_input, zEnd, 0,
                             NULL, NULL, NULL, NULL, NULL, 0);
#    if USE_MPI
      distributedBeam = distributedBeamSaved;
#    endif
      compareGpuCpu(np, "simple_rf_cavity");
      if (*P_central / P_central_input - 1 > 1e-12) {
        printf("simple_rf_cavity: Warning: GPU P_central=%le vs CPU=%le\n",
               *P_central, P_central_input);
      }
    }
#  endif
    return nLeft;
  }
#endif

  return trackRfCavityWithWakes(part, np, rfca, accepted, P_central, zEnd, 0,
                                NULL, NULL, NULL, NULL, NULL, 0);
}

static void trackRfCavityAddLSCKick(double **part, int64_t np,
                                    LSCKICK *LSCKick, double Po,
                                    CHARGE *charge, double length,
                                    double dgammaOverGammaAve) {
#ifdef HAVE_GPU
  if (gpu_track_rfcw_lsc_kick_only(part, np, LSCKick, Po, charge,
                                   length, dgammaOverGammaAve))
    return;
#endif
  addLSCKick(part, np, LSCKick, Po, charge, length, dgammaOverGammaAve);
}

/* CHANGE_T decides which cavity removes time and banks it in the tracking clock; that choice is made once per
 * do_tracking call (checkRFCAChangeTConflicts) and the clock bookkeeping assumes it doesn't change mid-run.  So
 * commands that alter element parameters during tracking (modulate_elements, ramp_elements, link_elements) may
 * not target it.  Use alter_elements (between runs/steps) instead. */
void forbidChangeTModification(const char *command, ELEMENT_LIST *eptr, long iParam) {
  if ((eptr->type == T_RFCA || eptr->type == T_RFCW) && iParam >= 0 &&
      strcmp(entity_description[eptr->type].parameter[iParam].name, "CHANGE_T") == 0)
    bombElegantVA("%s can't change CHANGE_T (element %s, type %s). The CHANGE_T cavity is chosen once for each "
                  "tracking run and must stay fixed during it; use alter_elements to set CHANGE_T.\n",
                  command, eptr->name, entity_name[eptr->type]);
}

long trackRfCavityWithWakes(
  double **part, int64_t np,
  RFCA *rfca,
  double **accepted,
  double *P_central, double zEnd,
  long iPass,
  RUN *run,
  CHARGE *charge,
  WAKE *wake,
  TRWAKE *trwake,
  LSCKICK *LSCKick,
  long wakesAtEnd) {
  int64_t ip;
  long same_dgamma, nKicks, linearize, ik;
  double timeOffset, dc4, x, xp, clockSince;
  double P, gamma, gamma1, dgamma = 0.0, dgammaMax = 0.0, phase, length, dtLight, volt, To, dpr;
  double *coord, t, t0, omega, beta_i, tau, dt, tAve = 0, dgammaAve = 0, centerSlip = 0;
  double kickSOffset = 0, kickShift = 0, kickLockShift = 0;
  short useSRSModel = 0, twFocusing1 = 0, matrixMethod;
  double dgammaOverGammaAve = 0;
  long dgammaOverGammaNp = 0;
  long lockPhase = 0;
  RFCA rfcaCopy;
  short nestedCopy;
#ifdef USE_KAHAN
  double error = 0.0;
#endif
#if USE_MPI
  long np_total, np_tmp;
  long i;
  double error_sum = 0.0, *sumArray, *errorArray;
#endif

#ifdef DEBUG
  printf("Tracking through rf cavity with V=%le, Phase=%le\n",
         rfca->volt, rfca->phase);
  fflush(stdout);
#endif

  /* a nested tracking call works on a private copy (see rfcaNestedPrivateCopy()) */
  nestedCopy = (rfca = rfcaNestedPrivateCopy(rfca, &rfcaCopy)) == &rfcaCopy;

  matrixMethod = 0;
  identifyRfcaBodyFocusModel(rfca, T_RFCA, &matrixMethod, &useSRSModel, &twFocusing1);

  if (rfca->freq < 1e3 && rfca->freq)
    printWarningForTracking("RFCA frequency is less than 1kHz.", "This may be an error. Consult manual for units.");
  if (fabs(rfca->volt) < 100 && rfca->volt)
    printWarningForTracking("RFCA voltage is less than 100V.", "This may be an error. Consult manual for units.");
  if (isSlave) {
    if (!part)
      bombElegant("NULL particle data pointer (trackRfCavityWithWakes)", NULL);
  }
  if (isSlave || !distributedBeam) {
    for (ip = 0; ip < np; ip++)
      if (!part[ip]) {
        fprintf(stderr, "NULL pointer for particle %" PRId64 " (trackRfCavityWithWakes)\n", ip);
        fflush(stderr);
#if USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        abort();
      }
  }
  if (!rfca)
    bombElegant("NULL rfca pointer (trackRfCavityWithWakes)", NULL);

#if (!USE_MPI)
  if (np <= 0) {
    log_exit("trackRfCavityWithWakes");
    return (np);
  }
#else
  if (distributedBeam) {
    if (isMaster)
      np_tmp = 0;
    else
      np_tmp = np;
    MPI_Allreduce(&np_tmp, &np_total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (np_total <= 0) {
      log_exit("trackRfCavityWithWakes");
      return (np_total);
    }
  } else if (np <= 0) {
    log_exit("trackRfCavityWithWakes");
    return (np);
  }
#endif
  if (RFCA_CHANGE_T(rfca) && rfca->Q)
    bombElegant("incompatible RF cavity parameters: change_t!=0 && Q!=0", NULL);

  length = rfca->length;

  if (rfca->volt == 0 && !wake && !trwake && !LSCKick) {
    /* No voltage: a drift, but CHANGE_T still removes whole rf periods exactly as below, so time
     * removal doesn't stop when VOLT is (or is modulated/ramped to) zero, and a zero-voltage cavity
     * can serve as the timing cavity.  Same MPI-consistent reference and clock bookkeeping as the
     * main path; findFiducialTime is collective and every rank reaches this branch together. */
    timeOffset = 0;
    if (rfca->freq && RFCA_CHANGE_T(rfca) && (distributedBeam || np != 0)) {
      double tRef;
      omega = PIx2 * rfca->freq;
      To = PIx2 / omega;
      tRef = findFiducialTime(part, np, 0.0, 0.0, *P_central, parseFiducialMode(rfca->fiducial));
      rfcaChangeTNoteFrequency(rfca);
      if (tRef > (0.9 * To)) {
        timeOffset = ((long)(tRef / To + 0.5)) * To;
        accumulateTrackingClock(timeOffset);
      }
    }
    if (isSlave || !distributedBeam) {
      for (ip = 0; ip < np; ip++) {
        coord = part[ip];
        if (timeOffset && coord[5] != -1) {
          P = *P_central * (1 + coord[5]);
          beta_i = P / sqrt(sqr(P) + 1);
          coord[4] = (coord[4] / (c_mks * beta_i) - timeOffset) * c_mks * beta_i;
        }
        if (rfca->length) {
          coord[0] += coord[1] * length;
          coord[2] += coord[3] * length;
          coord[4] += length * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
        }
      }
    }
    log_exit("trackRfCavityWithWakes");
    return (np);
  }

  omega = PIx2 * rfca->freq;
  volt = rfca->volt / (1e6 * particleMassMV * particleRelSign);
  if (omega)
    tau = rfca->Q / omega;
  else
    tau = 0;

  nKicks = length ? rfca->nKicks : 1;
  if (nKicks <= 0) {
    matrixMethod = 1;
    nKicks = 1;
  }
  length /= nKicks;
  volt /= nKicks;
  dtLight = length / c_mks;

  if (rfca->standingWave && rfca->phaseAtCenter && !useSRSModel && rfca->length)
    printWarningForTracking("RFCA/RFCW with STANDING_WAVE=1 and PHASE_AT_CENTER=1 (the default): PHASE is the phase at the cavity center.",
                            "This differs greatly from the phase at the entrance (by about 90 degrees for a half-wavelength cell). Set PHASE_AT_CENTER=0 to refer PHASE to the entrance.");

  /* Kick tracking: fiducial location and phase shift that refer PHASE to the cavity center or entrance,
   * consistent with the matrix method (see rfcaKickPhaseSetup()).  Backtracking keeps its own convention. */
  kickSOffset = length / 2;
  if (!matrixMethod && !rfca->backtrack && omega &&
      !rfcaKickPhaseSetup(*P_central, volt * nKicks, PI / 180 * (rfca->phase + rfca->dphase), rfca->length, nKicks,
                          omega, rfca->standingWave ? 0 : 1, rfca->phaseAtCenter, &kickSOffset, &kickShift,
                          &kickLockShift))
    bombElegant("RFCA: reference particle is stopped by the cavity", NULL);

  if (rfca->phase_reference == 0) {
    rfca->phase_reference = unused_phase_reference();
#if defined(DEBUG)
    printf("RFCA assigned to phase reference %ld\n", rfca->phase_reference);
#endif
  }

  switch (get_phase_reference(&phase, rfca->phase_reference)) {
  case REF_PHASE_RETURNED:
    /* the CHANGE_T clock when the shared fiducial phase was set, and the frequency that defines it */
    get_phase_reference_clock(rfca->phase_reference, &rfca->clockMark);
    if (!get_phase_reference_omega(rfca->phase_reference, &rfca->omegaFiducial))
      rfca->omegaFiducial = omega; /* set by an element that doesn't record its frequency: no correction */
    break;
  case REF_PHASE_NOT_SET:
  case REF_PHASE_NONEXISTENT:
    if (!rfca->fiducial_seen) {
      unsigned long mode;
      if (!(mode = parseFiducialMode(rfca->fiducial)))
        bombElegant("invalid fiducial mode for RFCA element", NULL);
      if (rfca->tReference != -1)
        t0 = rfca->tReference;
      else {
        if (matrixMethod && !useSRSModel && !rfca->phaseAtCenter)
          /* linear-energy-gain (matrix) model with PHASE_AT_CENTER=0: PHASE is the phase at the entrance */
          t0 = findFiducialTime(part, np, zEnd - rfca->length, 0.0, *P_central, mode);
        else if (matrixMethod)
          t0 = findFiducialTime(part, np, zEnd - rfca->length, length / 2, *P_central, mode);
        else if (!rfca->backtrack)
          t0 = findFiducialTime(part, np, zEnd - rfca->length, kickSOffset, *P_central, mode);
        else {
          double beta, P;
          long ik0;
          /* t0 = findFiducialTime(part, np, zEnd, -(fabs(rfca->length)-fabs(length/2)), *P_central, mode); */
          t0 = findFiducialTime(part, np, 0.0, 0.0, *P_central, mode);
#if !USE_MPI && defined(DEBUG)
          printf("t0 = %21.15e\n", t0);
#endif
          P = *P_central;
          beta = beta_from_delta(P, 0.0);
          for (ik0 = 0; ik0 < nKicks; ik0++) {
            t0 -= fabs(length / 2) / (beta * c_mks);
            P += volt * sin((rfca->phase + rfca->dphase) * PI / 180); /* DELTA_PHASE: additive offset */
            beta = beta_from_delta(P, 0.0);
            if (ik0 != (nKicks - 1))
              t0 -= fabs(length / 2) / (beta * c_mks);
          }
#if !USE_MPI && defined(DEBUG)
          printf("t0 = %21.15e, P = %21.15e\n", t0, P);
#endif
        }
      }
#if !USE_MPI && defined(DEBUG)
      printf("t0 = %21.15e, part[0][4] = %21.15e, part[0][5] = %21.15e, P0=%21.15e, dP/P=%le\n",
             t0, part[0][4], part[0][5], *P_central, volt * sin(rfca->phase * PI / 180));
      fflush(stdout);
#endif
      rfca->phase_fiducial = -omega * t0;
      rfca->omegaFiducial = omega;
      rfca->fiducial_seen = 1;
      rfca->clockMark = trackingClockChangeTValue();
    }
    phase = rfca->phase_fiducial;
    if (!nestedCopy) {
      set_phase_reference(rfca->phase_reference, phase);
      set_phase_reference_clock(rfca->phase_reference, rfca->clockMark);
      set_phase_reference_omega(rfca->phase_reference, rfca->omegaFiducial);
    }
#if defined(DEBUG)
    printf("RFCA fiducial phase is %e\n", phase);
#endif
    break;
  default:
    bombElegant("unknown return value from get_phase_reference()", NULL);
    break;
  }

  /* phase continuity across &fast_orbit_feedback frequency changes (LOCK_PHASE refers the phase to the bunch, so
     needs none) */
  if (!rfca->lockPhase)
    phase = rfcaFrequencyChangedPhase(rfca, phase);
  if (omega) {
    t0 = -rfca->phase_fiducial / omega;
    rfca->t_fiducial = t0; /* in case the user asks us to save it */
    To = PIx2 / omega;
  } else
    t0 = To = 0;
  phase += rfca->phase * PI / 180.0;
  phase += rfca->dphase * PI / 180.0; /* DELTA_PHASE: additive post-fiducial phase offset */
  centerSlip = 0;
  if (matrixMethod && !useSRSModel && rfca->phaseAtCenter && omega) {
    /* PHASE_AT_CENTER: the fiducial time refers to the cavity center, and PHASE is the reference
     * particle's phase there.  The particle phase below is computed from the entrance time, so shift
     * it by omega*L/(2*beta0*c) to refer the fiducial to the entrance, then by -kappa0*L/2 so that the
     * reference particle, slipping at kappa0 (see rfcaLinearGain.h), has phase PHASE at the center.
     * There is no slip with LINEARIZE.  Matches rf_cavity_matrix(). */
    double phiE, kap0 = 0, beta0;
    if (!rfca->linearize &&
        rfcaLgEntrancePhaseFromCenter(*P_central, volt, PI / 180 * (rfca->phase + rfca->dphase), length,
                                      omega / c_mks, rfca->standingWave ? 0 : 1, &phiE, &kap0) != 1)
      bombElegant("RFCA: reference particle is stopped by the cavity or its phase-slip rate can't be found", NULL);
    centerSlip = -kap0 * length / 2;
    beta0 = *P_central / sqrt(sqr(*P_central) + 1);
    phase += omega * length / (2 * beta0 * c_mks) + centerSlip;
  }
  if (!matrixMethod && !rfca->backtrack)
    phase += kickShift;

  same_dgamma = 0;
  if (omega == 0 && tau == 0) {
    dgamma = volt * sin(phase);
    dgammaMax = volt;
    same_dgamma = 1;
  }

  timeOffset = 0;
  /* a nested tracking call removes no time (see trackingIsNested()): its particles' times simply grow, while
     every cavity's compensation stays at the outer run's value, as for a particle launched at that moment */
  if (omega && RFCA_CHANGE_T(rfca) && !trackingIsNested()) {
    /* Bundle P2: derive the whole-RF-period removal from an MPI-consistent, first-bunch
     * reference (findFiducialTime) so every rank removes the SAME integer of periods, and
     * ACCUMULATE the removed time into the tracking-clock register instead of discarding it.
     * Non-harmonic time-dependent elements (RFMODE HOM damping, ionEffects, ...) then see the
     * true multi-turn elapsed time via trackingClockOffset().  This operates on the reduced
     * coord[4] (as the old part[0] reference did); do NOT add trackingClockOffset() here --
     * this is the producer that drives it.  findFiducialTime runs MPI collectives, so it must
     * be called by all ranks (incl. the master, which holds np==0 and contributes zero); the
     * old "isSlave || !distributedBeam" guard is therefore removed.  In the serial (non-
     * distributed) case an empty beam is skipped to preserve the historical no-op. */
    unsigned long changeTFidMode = parseFiducialMode(rfca->fiducial);
    double tRef;
    if (distributedBeam || np != 0) {
      tRef = findFiducialTime(part, np, 0.0, 0.0, *P_central, changeTFidMode);
      rfcaChangeTNoteFrequency(rfca);
      if (tRef > (0.9 * To)) {
        timeOffset = ((long)(tRef / To + 0.5)) * To;
        accumulateTrackingClock(timeOffset);
      }
    }
  }

  linearize = rfca->linearize;
  lockPhase = rfca->lockPhase;

  /* A cavity without CHANGE_T=1 sees times reduced by whole periods of some other CHANGE_T cavity.
   * Add back the phase, at this cavity's frequency, of the time removed since fiducialization, which
   * is a multiple of 2*PI only for a harmonic cavity.  LOCK_PHASE refers the phase to the bunch
   * center, so needs no correction.  The time itself enters the fill-time factor.  Both are exactly
   * zero when no time has been removed. */
  clockSince = 0;
  if (!RFCA_CHANGE_T(rfca) && omega) {
    clockSince = trackingClockChangeTSince(rfca->clockMark);
    if (rfca->omegaFiducial != omega)
      /* fill-time factor: t0 = -phase_fiducial/omega is in reduced time; see changeTFiducialMarkPhase() */
      clockSince += (rfca->clockMark.hi + rfca->clockMark.lo) * (1 - rfca->omegaFiducial / omega);
    if (!lockPhase)
      phase += trackingClockChangeTPhaseSince(omega, rfca->clockMark) +
        changeTFiducialMarkPhase(rfca->clockMark, omega, rfca->omegaFiducial);
  } else if (omega && !lockPhase)
    /* the CHANGE_T cavity itself: time removed earlier at another frequency (zero if FREQ is constant), and
     * time removed before it set its phase, if it has since been retuned */
    phase += rfcaChangeTProducerPhase(rfca, omega) +
      changeTFiducialMarkPhase(rfca->clockMark, omega, rfca->omegaFiducial);

  if (linearize || lockPhase) {
    tAve = 0;
    if (nKicks != 1)
      bombElegant("Must use n_kicks=1 for linearized rf cavity", NULL);

    if (isSlave || !distributedBeam) {
      for (ip = 0; ip < np; ip++) {
        coord = part[ip];
        P = *P_central * (1 + coord[5]);
        beta_i = P / (gamma = sqrt(sqr(P) + 1));
        t = (coord[4] + (matrixMethod && !useSRSModel ? 0 : length / 2)) / (c_mks * beta_i) - timeOffset;
#ifndef USE_KAHAN
        tAve += t;
#else
        tAve = KahanPlus(tAve, t, &error);
#endif
      }
    }
#if (!USE_MPI)
    tAve /= np;
#else
    if (distributedBeam) {
      if (USE_MPI) {
        double tAve_total = 0.0;
#  ifndef USE_KAHAN
        MPI_Allreduce(&tAve, &tAve_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        tAve = tAve_total / np_total;
#  else
        sumArray = malloc(sizeof(double) * n_processors);
        errorArray = malloc(sizeof(double) * n_processors);

        MPI_Allgather(&tAve, 1, MPI_DOUBLE, sumArray, 1, MPI_DOUBLE, MPI_COMM_WORLD);
        /* collect errors from all processors */
        MPI_Allgather(&error, 1, MPI_DOUBLE, errorArray, 1, MPI_DOUBLE, MPI_COMM_WORLD);
        for (i = 1; i < n_processors; i++) {
          tAve_total = KahanPlus(tAve_total, sumArray[i], &error_sum);
          tAve_total = KahanPlus(tAve_total, errorArray[i], &error_sum);
        }
        tAve = tAve_total / np_total;

        free(sumArray);
        free(errorArray);
#  endif
      }
    } else
      tAve /= np;
#endif
    if (lockPhase) {
      phase = PI / 180 * (rfca->phase + rfca->dphase) + /* DELTA_PHASE: additive offset */
        (matrixMethod ? centerSlip : (rfca->backtrack ? 0 : kickLockShift));
      dgammaAve = volt * sin(phase);
    } else
      dgammaAve = volt * sin(omega * tAve + phase); /* tAve already has timeOffset removed */
  }
  if (isSlave || !distributedBeam) {
    for (ip = 0; ip < np; ip++) {
      coord = part[ip];
      coord[0] -= rfca->dx;
      coord[2] -= rfca->dy;
    }
  }

  if (!matrixMethod) {
    double *inverseF;
    inverseF = calloc(sizeof(*inverseF), np);

    if (!rfca->backtrack) {
      for (ik = 0; ik < nKicks; ik++) {
        dgammaOverGammaAve = dgammaOverGammaNp = 0;
        if (isSlave || !distributedBeam) {
          for (ip = 0; ip < np; ip++) {
            dpr = 0;
            coord = part[ip];
            if (coord[5] == -1)
              continue;
            if (length)
              /* compute distance traveled to center of this section */
              dc4 = length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
            else
              dc4 = 0;

            /* compute energy kick */
            P = *P_central * (1 + coord[5]);
            beta_i = P / (gamma = sqrt(sqr(P) + 1));
            /* CHANGE_T: coord[4] is reduced by timeOffset on the first kick, so subtract it only then */
            t = (coord[4] + dc4) / (c_mks * beta_i) - (ik == 0 ? timeOffset : 0);
            if (ik == 0 && timeOffset && RFCA_CHANGE_T(rfca))
              coord[4] = t * c_mks * beta_i - dc4;
            if ((dt = t - t0 + clockSince) < 0)
              dt = 0;
            if (!same_dgamma) {
              if (!linearize) {
                if (rfca->standingWave)
                  dgamma = volt * sin(omega * (t - (lockPhase ? tAve : 0) ) + phase) * (tau ? sqrt(1 - exp(-dt / tau)) : 1);
                else {
                  double phi, dfactor;
                  phi = omega * (t - (lockPhase ? tAve : 0) - ik * dtLight) + phase;
                  dfactor = tau ? sqrt(1 - exp(-dt / tau)) : 1;
                  dgamma = volt * sin(phi) * dfactor;
                  if (twFocusing1)
                    dpr = volt/(2*beta_i)*(omega/c_mks)*(1-beta_i)*cos(phi);
                }
              } else
                dgamma = dgammaAve + volt * omega * (t - tAve) * cos(omega * tAve + phase);
            }
            if (gamma) {
              dgammaOverGammaNp++;
              dgammaOverGammaAve += dgamma / gamma;
            }

            if (length) {
              if (rfca->end1Focus && ik == 0) {
                /* apply focus kick */
                inverseF[ip] = dgamma / (2 * gamma * length);
                coord[1] -= coord[0] * inverseF[ip];
                coord[3] -= coord[2] * inverseF[ip];
              }
              /* apply initial drift */
              coord[0] += coord[1] * length / 2;
              coord[2] += coord[3] * length / 2;
              coord[4] += length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
            }

            /* apply energy kick */
            if (dpr!=0)
              add_to_particle_energy2(coord, t, *P_central, dgamma, dpr*coord[0], dpr*coord[2]);
            else
              add_to_particle_energy(coord, t, *P_central, dgamma);
            if ((gamma1 = gamma + dgamma) <= 1)
              coord[5] = -1;
            else
              /* compute inverse focal length for exit kick */
              inverseF[ip] = -dgamma / (2 * gamma1 * length);
          }
        }
        if (!wakesAtEnd) {
          /* do wakes */
          if (wake)
            track_through_wake(part, np, wake, P_central, run, iPass, charge);
          if (trwake)
            track_through_trwake(part, np, trwake, *P_central, run, iPass, charge);
          if (LSCKick) {
#if !USE_MPI
            if (dgammaOverGammaNp)
              dgammaOverGammaAve /= dgammaOverGammaNp;
#else
            if (distributedBeam) {
              double t1 = dgammaOverGammaAve;
              long t2 = dgammaOverGammaNp;
              MPI_Allreduce(&t1, &dgammaOverGammaAve, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
              MPI_Allreduce(&t2, &dgammaOverGammaNp, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
              if (dgammaOverGammaNp)
                dgammaOverGammaAve /= dgammaOverGammaNp;
            } else if (dgammaOverGammaNp)
              dgammaOverGammaAve /= dgammaOverGammaNp;

#endif
            trackRfCavityAddLSCKick(part, np, LSCKick, *P_central, charge,
                                    length, dgammaOverGammaAve);
          }
        }
        if (length) {
          if (isSlave || !distributedBeam) {
            /* apply final drift and focus kick if needed */
            for (ip = 0; ip < np; ip++) {
              coord = part[ip];
              coord[0] += coord[1] * length / 2;
              coord[2] += coord[3] * length / 2;
              coord[4] += length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
              if (rfca->end2Focus && (ik == nKicks - 1)) {
                coord[1] -= coord[0] * inverseF[ip];
                coord[3] -= coord[2] * inverseF[ip];
              }
            }
          }
        }

        if (wakesAtEnd) {
          /* do wakes */
          if (wake)
            track_through_wake(part, np, wake, P_central, run, iPass, charge);
          if (trwake)
            track_through_trwake(part, np, trwake, *P_central, run, iPass, charge);
          if (LSCKick) {
#if !USE_MPI
            if (dgammaOverGammaNp)
              dgammaOverGammaAve /= dgammaOverGammaNp;
#else
            if (dgammaOverGammaNp) {
              if (distributedBeam) {
                double t1 = dgammaOverGammaAve;
                long t2 = dgammaOverGammaNp;
                MPI_Allreduce(&t1, &dgammaOverGammaAve, 1, MPI_DOUBLE, MPI_SUM, workers);
                MPI_Allreduce(&t2, &dgammaOverGammaNp, 1, MPI_LONG, MPI_SUM, workers);
                dgammaOverGammaAve /= dgammaOverGammaNp;
              } else
                dgammaOverGammaAve /= dgammaOverGammaNp;
            }
#endif
            trackRfCavityAddLSCKick(part, np, LSCKick, *P_central, charge,
                                    length, dgammaOverGammaAve);
          }
        }
      }
#if defined(DEBUG)
      printf("part[0][4] = %21.15le, part[0][5] = %21.15e, P0=%21.15e\n", part[0][4], part[0][5], *P_central);
#endif
    } else { /* backtracking */
      double *dgammaSave = NULL, *tSave = NULL;
      for (ik = 0; ik < nKicks; ik++) {
        dgammaOverGammaAve = dgammaOverGammaNp = 0;
        if (isSlave || !distributedBeam) {
          dgammaSave = tmalloc(sizeof(*dgammaSave) * np);
          tSave = tmalloc(sizeof(*tSave) * np);
          for (ip = 0; ip < np; ip++) {
            coord = part[ip];
            if (coord[5] == -1)
              continue;
            if (length)
              /* compute distance traveled to center of this section */
              dc4 = length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
            else
              dc4 = 0;

            /* compute energy kick */
            P = *P_central * (1 + coord[5]);
            beta_i = P / (gamma = sqrt(sqr(P) + 1));
            /* CHANGE_T: coord[4] is reduced by timeOffset on the first kick, so subtract it only then */
            t = (coord[4] + dc4) / (c_mks * beta_i) - (ik == 0 ? timeOffset : 0);
            if (ik == 0 && timeOffset && RFCA_CHANGE_T(rfca))
              coord[4] = t * c_mks * beta_i - dc4;
            if ((dt = t - t0 + clockSince) < 0)
              dt = 0;
            if (!same_dgamma) {
              if (!linearize)
                dgamma = volt * sin(omega * (t - (lockPhase ? tAve : 0) + (nKicks - 1 - ik) * dtLight) + phase) * (tau ? sqrt(1 - exp(-dt / tau)) : 1);
              else
                dgamma = dgammaAve + volt * omega * (t - tAve) * cos(omega * tAve + phase);
            }
            tSave[ip] = t;
            dgammaSave[ip] = dgamma;
            if (gamma) {
              dgammaOverGammaNp++;
              dgammaOverGammaAve += dgamma / gamma;
            }

            if (length) {
              if (rfca->end1Focus && ik == 0) {
                /* apply focus kick */
                inverseF[ip] = dgamma / (2 * gamma * length);
                coord[1] -= coord[0] * inverseF[ip];
                coord[3] -= coord[2] * inverseF[ip];
              }
              /* apply initial drift */
              coord[0] += coord[1] * length / 2;
              coord[2] += coord[3] * length / 2;
              coord[4] += length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
            }
          }
        }

        /* do wakes */
        if (LSCKick) {
#if !USE_MPI
          if (dgammaOverGammaNp)
            dgammaOverGammaAve /= dgammaOverGammaNp;
#else
          if (distributedBeam) {
            double t1 = dgammaOverGammaAve;
            long t2 = dgammaOverGammaNp;
            MPI_Allreduce(&t1, &dgammaOverGammaAve, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&t2, &dgammaOverGammaNp, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
            if (dgammaOverGammaNp)
              dgammaOverGammaAve /= dgammaOverGammaNp;
          } else if (dgammaOverGammaNp)
            dgammaOverGammaAve /= dgammaOverGammaNp;

#endif
          trackRfCavityAddLSCKick(part, np, LSCKick, *P_central, charge,
                                  length, dgammaOverGammaAve);
        }
        if (trwake)
          track_through_trwake(part, np, trwake, *P_central, run, iPass, charge);
        if (wake)
          track_through_wake(part, np, wake, P_central, run, iPass, charge);

        if (isSlave || !distributedBeam) {
          /* apply final drift and focus kick if needed */
          for (ip = 0; ip < np; ip++) {
            coord = part[ip];
            if (coord[5] == -1)
              continue;
            if (length)
              /* compute distance traveled to center of this section */
              dc4 = length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
            else
              dc4 = 0;

            /* apply energy kick */
            t = tSave[ip];
            P = *P_central * (1 + coord[5]);
            beta_i = P / (gamma = sqrt(sqr(P) + 1));
            dgamma = dgammaSave[ip];
            add_to_particle_energy(coord, t, *P_central, dgamma);
            if ((gamma1 = gamma + dgamma) <= 1)
              coord[5] = -1;
            else
              /* compute inverse focal length for exit kick */
              inverseF[ip] = -dgamma / (2 * gamma1 * length);
            coord = part[ip];
            coord[0] += coord[1] * length / 2;
            coord[2] += coord[3] * length / 2;
            coord[4] += length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
            if (rfca->end2Focus && (ik == nKicks - 1)) {
              coord[1] -= coord[0] * inverseF[ip];
              coord[3] -= coord[2] * inverseF[ip];
            }
          }
          free(dgammaSave);
          free(tSave);
        }
      }
#if defined(DEBUG)
      printf("part[0][4] = %21.15le, part[0][5] = %21.15e, P0=%21.15e\n", part[0][4], part[0][5], *P_central);
#endif
    }
    free(inverseF);
  } else { /* matrix method */
    double sin_phase = 0.0, cos_phase, inverseF;
    double R11 = 1, R21 = 0, R22, R12, dP, ds1;

    for (ik = 0; ik < nKicks; ik++) {
      dgammaOverGammaAve = dgammaOverGammaNp = 0;

      if (length < 0) {
        /* do wakes */
        if (wake)
          track_through_wake(part, np, wake, P_central, run, iPass, charge);
        if (trwake)
          track_through_trwake(part, np, trwake, *P_central, run, iPass, charge);
        if (LSCKick) {
          if (dgammaOverGammaNp)
#if !USE_MPI
            dgammaOverGammaAve /= dgammaOverGammaNp;
#else
            if (USE_MPI) {
              double t1 = dgammaOverGammaAve;
              long t2 = dgammaOverGammaNp;
              MPI_Allreduce(&t1, &dgammaOverGammaAve, 1, MPI_DOUBLE, MPI_SUM, workers);
              MPI_Allreduce(&t2, &dgammaOverGammaNp, 1, MPI_LONG, MPI_SUM, workers);
              dgammaOverGammaAve /= dgammaOverGammaNp;
            }
#endif
          trackRfCavityAddLSCKick(part, np, LSCKick, *P_central, charge,
                                  length, dgammaOverGammaAve);
        }
      }

      if (!useSRSModel && (isSlave || !distributedBeam)) {
        /* Frozen-phase linear-energy-gain model, the same one rf_cavity_matrix() expands to second order
         * (see doc/rfca.tex).  The phase psi is set by the arrival time at the entrance and slips
         * linearly through the cavity at the rate kappa = k*(cT/L - 1/beta_wave), where cT is the
         * particle's own time of flight (times c), so kappa is set by its average speed; the gain
         * dgammaMax*sinc(kappa L/2)*sin(psi + kappa L/2) is distributed linearly in z.  The transverse
         * motion (x'=px/pz) and the time of flight are then integrated exactly with px, py constant.
         * Only one step is made (n_kicks<=0).
         */
        double kRf, iBw, psi = 0, dgammaFixed = 0;
        long code, nNoConverge = 0;
        kRf = omega / c_mks;
        iBw = rfca->standingWave ? 0 : 1;
        for (ip = 0; ip < np; ip++) {
          coord = part[ip];
          if (coord[5] == -1)
            continue;
          P = *P_central * (1 + coord[5]);
          beta_i = P / sqrt(sqr(P) + 1);
          /* CHANGE_T: reduce coord[4] by timeOffset only once (nKicks is 1 here, but guard anyway) */
          t = coord[4] / (c_mks * beta_i) - (ik == 0 ? timeOffset : 0);
          if (ik == 0 && timeOffset && RFCA_CHANGE_T(rfca))
            coord[4] = t * c_mks * beta_i;
          if ((dt = t - t0 + clockSince) < 0)
            dt = 0;
          dgammaMax = volt * (tau ? sqrt(1 - exp(-dt / tau)) : 1);
          if (linearize)
            /* energy gain linear in arrival time about the bunch average; no phase slip */
            dgammaFixed = dgammaMax * omega * (t - tAve) * cos(omega * tAve + phase) + dgammaAve;
          else
            psi = omega * (t - (lockPhase ? tAve : 0)) + phase;
          code = rfcaLgTrackParticle(coord, *P_central, length, dgammaMax, psi, linearize ? 1 : 0, dgammaFixed,
                                     kRf, iBw, rfca->end1Focus ? 1 : 0, rfca->end2Focus ? 1 : 0, &dgamma, &gamma);
          if (code == -1)
            nNoConverge++;
          if (code == 1 && gamma) {
            dgammaOverGammaNp++;
            dgammaOverGammaAve += dgamma / gamma;
          }
        }
        if (nNoConverge)
          printWarningForTracking("RFCA matrix method failed to find the phase-slip rate for some particles.",
                                  "These particles are treated as lost.");
      }
      if (useSRSModel && (isSlave || !distributedBeam)) {
        for (ip = 0; ip < np; ip++) {
          coord = part[ip];

          /* use matrix to propagate particles */
          /* compute energy change using phase of arrival at center of cavity */
          P = *P_central * (1 + coord[5]);
          beta_i = P / (gamma = sqrt(sqr(P) + 1));
          ds1 = length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
          /* CHANGE_T: SRS keeps N_KICKS slices; coord[4] is reduced by timeOffset on the first slice only */
          t = (coord[4] + ds1) / (c_mks * beta_i) - (ik == 0 ? timeOffset : 0);
          if (ik == 0 && timeOffset && RFCA_CHANGE_T(rfca))
            coord[4] = t * c_mks * beta_i - ds1;
          if ((dt = t - t0 + clockSince) < 0)
            dt = 0;
          if (!same_dgamma) {
            if (!linearize) {
              sin_phase = sin(omega * (t - (lockPhase ? tAve : 0) - ik * dtLight) + phase);
              cos_phase = cos(omega * (t - (lockPhase ? tAve : 0) - ik * dtLight) + phase);
              dgamma = (dgammaMax = volt * (tau ? sqrt(1 - exp(-dt / tau)) : 1)) * sin_phase;
            } else {
              cos_phase = cos(omega * tAve + phase);
              sin_phase = omega * (t - tAve) * cos_phase;
              dgamma = (dgammaMax = volt * (tau ? sqrt(1 - exp(-dt / tau)) : 1)) * sin_phase +
                       dgammaAve;
            }
          }

          if (rfca->end1Focus && length && ik == 0) {
            /* apply end focus kick */
            inverseF = dgamma / (2 * gamma * length);
            coord[1] -= coord[0] * inverseF;
            coord[3] -= coord[2] * inverseF;
          }

          dP = sqrt(sqr(gamma + dgamma) - 1) - P;
          if (gamma) {
            dgammaOverGammaNp++;
            dgammaOverGammaAve += dgamma / gamma;
          }

          if (useSRSModel) {
            /* note that Rosenzweig and Serafini use gamma in places
               * where they should probably use momentum, but I'll keep
               * their expressions for now.
               */
            double alpha, sin_alpha, gammaf;
            gammaf = gamma + dgamma;
            if (fabs(sin_phase) > 1e-6)
              alpha = log(gammaf / gamma) / (2 * SQRT2 * sin_phase);
            else
              alpha = dgammaMax / gamma / (2 * SQRT2);
            R11 = cos(alpha);
            R22 = R11 * gamma / gammaf;
            R12 = 2 * SQRT2 * gamma * length / dgammaMax * (sin_alpha = sin(alpha));
            R21 = -sin_alpha * dgammaMax / (length * gammaf * 2 * SQRT2);
          } else {
            /* my original treatment used momentum for all 
               * computations, which I still think is correct
               */
            R22 = 1 / (1 + dP / P);
            if (fabs(dP / P) > 1e-14)
              R12 = length * (P / dP * log(1 + dP / P));
            else
              R12 = length;
          }

          coord[4] += ds1;
          x = coord[0];
          xp = coord[1];
          coord[0] = x * R11 + xp * R12;
          coord[1] = x * R21 + xp * R22;
          x = coord[2];
          xp = coord[3];
          coord[2] = x * R11 + xp * R12;
          coord[3] = x * R21 + xp * R22;
          coord[4] += length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
          coord[5] = (P + dP - (*P_central)) / (*P_central);

          if ((gamma += dgamma) <= 1)
            coord[5] = -1;
          if (rfca->end2Focus && length && ik == (nKicks - 1)) {
            inverseF = -dgamma / (2 * gamma * length);
            coord[1] -= coord[0] * inverseF;
            coord[3] -= coord[2] * inverseF;
          }
          /* adjust s for the new particle velocity */
          coord[4] = (P + dP) / gamma * coord[4] / beta_i;
        }
      }

      if (length >= 0) {
        /* do wakes */
        if (wake)
          track_through_wake(part, np, wake, P_central, run, iPass, charge);
        if (trwake)
          track_through_trwake(part, np, trwake, *P_central, run, iPass, charge);
        if (LSCKick) {
          if (dgammaOverGammaNp)
#if !USE_MPI
            dgammaOverGammaAve /= dgammaOverGammaNp;
#else
            if (USE_MPI) {
              double t1 = dgammaOverGammaAve;
              long t2 = dgammaOverGammaNp;
              MPI_Allreduce(&t1, &dgammaOverGammaAve, 1, MPI_DOUBLE, MPI_SUM, workers);
              MPI_Allreduce(&t2, &dgammaOverGammaNp, 1, MPI_LONG, MPI_SUM, workers);
              dgammaOverGammaAve /= dgammaOverGammaNp;
            }
#endif
          trackRfCavityAddLSCKick(part, np, LSCKick, *P_central, charge,
                                  length, dgammaOverGammaAve);
        }
      }
    }
  }

  if (isSlave || !distributedBeam) {
    for (ip = 0; ip < np; ip++) {
      coord = part[ip];
      coord[0] += rfca->dx;
      coord[2] += rfca->dy;
    }
    np = removeInvalidParticles(part, np, accepted, zEnd, *P_central);
  }
  if (rfca->change_p0) {
    do_match_energy(part, np, P_central, 0);
#if defined(DEBUG)
    printf("part[0][4] = %21.15le, part[0][5] = %21.15e, P0=%21.15e\n", part[0][4], part[0][5], *P_central);
#endif
  }

  return (np);
}

void add_to_particle_energy(double *coord, double timeOfFlight, double Po, double dgamma) {
  double gamma, gamma1, PRatio, P, P1, Pz1, Pz;

  P = Po * (1 + coord[5]);                     /* old momentum */
  gamma1 = (gamma = sqrt(P * P + 1)) + dgamma; /* new gamma */
  if (gamma1 <= 1)
    gamma1 = 1 + 1e-7;
  P1 = sqrt(gamma1 * gamma1 - 1); /* new momentum */
  coord[5] = (P1 - Po) / Po;

  /* adjust s for the new particle velocity */
  coord[4] = timeOfFlight * c_mks * P1 / gamma1;

  /* adjust slopes so that Px and Py are conserved */
  Pz = P / sqrt(1 + sqr(coord[1]) + sqr(coord[3]));
  Pz1 = sqrt(Pz * Pz + gamma1 * gamma1 - gamma * gamma);
  PRatio = Pz / Pz1;
  coord[1] *= PRatio;
  coord[3] *= PRatio;
}

void add_to_particle_energy2(double *coord, double timeOfFlight, double Po, double dgamma, double dpx, double dpy) {
  double gamma, gamma1, pz, P, P1;
  double px, py, beta, betaz;

  P = Po * (1 + coord[5]);                     /* old momentum */
  gamma1 = (gamma = sqrt(P * P + 1)) + dgamma; /* new gamma */
  beta = P/gamma;
  betaz = beta/sqrt(1 + coord[1]*coord[1] + coord[3]*coord[3]);
  px = coord[1]*betaz*gamma + dpx;
  py = coord[3]*betaz*gamma + dpy;

  if (gamma1 <= 1)
    gamma1 = 1 + 1e-7;
  P1 = sqrt(gamma1 * gamma1 - 1); /* new momentum */
  coord[5] = (P1 - Po) / Po;

  /* adjust s for the new particle velocity */
  coord[4] = timeOfFlight * c_mks * P1 / gamma1;

  pz = sqrt(P1*P1 - px*px - py*py);
  coord[1] = px/pz;
  coord[3] = py/pz;
}

long track_through_rfcw(double **part, int64_t np, RFCW *rfcw, double **accepted, double *P_central, double zEnd,
                        RUN *run, long i_pass, CHARGE *charge) {

#ifdef HAVE_GPU
  int64_t nLeft;
  if (getElementOnGpu()) {
    startGpuTimer();
#  ifdef GPU_VERIFY
    double P_central_input = *P_central;
#  endif
    nLeft = gpu_track_through_rfcw(np, rfcw, accepted, P_central, zEnd,
                                   run, i_pass, charge);
#  ifdef GPU_VERIFY
#    if USE_MPI
    /* the device RFCW made trackRfCavityWithWakes()'s collective calls, its wakes' included; the CPU's
     * routine would make them again on this rank only, so it isn't run, and the host takes the device's
     * result for the checks that follow */
    if (distributedBeam) {
      forceParticlesToCpu("verify: RFCW tracked on the device under MPI");
      return nLeft;
    }
#    endif
    /* If this is no longer set, a fallback has already tracked these particles on the CPU */
    if (getElementOnGpu()) {
      startCpuTimer();
      track_through_rfcw(part, np, rfcw, accepted, &P_central_input, zEnd,
                         run, i_pass, charge);
      compareGpuCpu(np, "track_through_rfcw");
      if (*P_central / P_central_input - 1 > 1e-12) {
        printf("track_through_rfcw: Warning: GPU P_central=%le vs CPU=%le\n",
               *P_central, P_central_input);
      }
    }
#  endif /* GPU_VERIFY */
    return nLeft;
  }
#endif /* HAVE_GPU */

  if (rfcw->cellLength <= 0)
    bombElegant("invalid cell length for RFCW", NULL);
  if (rfcw->length == 0)
    printWarningForTracking("RFCW element has zero length, so wakefields will scale to 0.", NULL);
  /* set up the RFCA, TRWAKE, and WAKE structures */
  rfcw->rfca.length = rfcw->length;
  rfcw->rfca.volt = rfcw->volt;
  rfcw->rfca.phase = rfcw->phase;
  rfcw->rfca.freq = rfcw->freq;
  rfcw->rfca.Q = rfcw->Q;
  rfcw->rfca.change_p0 = rfcw->change_p0;
  rfcw->rfca.change_t = (rfcw->change_t != 0);
  rfcw->rfca.tReference = -1;
  rfcw->rfca.end1Focus = rfcw->end1Focus;
  rfcw->rfca.end2Focus = rfcw->end2Focus;
  rfcw->rfca.standingWave = rfcw->standingWave;
  if (rfcw->bodyFocusModel)
    SDDS_CopyString(&rfcw->rfca.bodyFocusModel, rfcw->bodyFocusModel);
  else
    rfcw->rfca.bodyFocusModel = NULL;
  rfcw->rfca.nKicks = rfcw->length ? rfcw->nKicks : 1;
  rfcw->rfca.dx = rfcw->dx;
  rfcw->rfca.dy = rfcw->dy;
  rfcw->rfca.tReference = rfcw->tReference;
  rfcw->rfca.linearize = rfcw->linearize;
  rfcw->rfca.phaseAtCenter = rfcw->phaseAtCenter;
  if (!rfcw->initialized) {
    rfcw->rfca.phase_reference = rfcw->phase_reference;
    if (rfcw->fiducial)
      SDDS_CopyString(&rfcw->rfca.fiducial, rfcw->fiducial);
    else
      rfcw->rfca.fiducial = NULL;
  }

  rfcw->trwake.charge = 0;
  rfcw->trwake.bunchedBeamMode = 1;
  rfcw->trwake.startBunch = rfcw->trwake.endBunch = -1;
  rfcw->trwake.xfactor = rfcw->trwake.yfactor = rfcw->trwake.factor = 1;
  rfcw->trwake.n_bins = rfcw->n_bins;
  rfcw->trwake.interpolate = rfcw->interpolate;
  rfcw->trwake.smoothing = rfcw->smoothing;
  rfcw->trwake.SGHalfWidth = rfcw->SGHalfWidth;
  rfcw->trwake.SGOrder = rfcw->SGOrder;
  /* misalignment is taken care of by code before and after wake call */
  rfcw->trwake.dx = 0;
  rfcw->trwake.dy = 0;
  rfcw->trwake.acausalAllowed = rfcw->trwake.i0 = 0;
  rfcw->trwake.xDriveExponent = rfcw->trwake.yDriveExponent = 1;
  rfcw->trwake.xProbeExponent = rfcw->trwake.yProbeExponent = 0;
  if (!rfcw->initialized && rfcw->includeTrWake) {
    rfcw->trwake.initialized = 0;
    if (rfcw->wakeFile) {
      if (rfcw->trWakeFile || rfcw->zWakeFile)
        SDDS_Bomb("You can't give wakeFile along with trWakeFile or zWakeFile for RFCW element");
      SDDS_CopyString(&rfcw->trWakeFile, rfcw->wakeFile);
      SDDS_CopyString(&rfcw->zWakeFile, rfcw->wakeFile);
    }

    if (rfcw->WxColumn || rfcw->WyColumn) {
      if (!rfcw->trWakeFile)
        SDDS_Bomb("no input file for transverse wake for RFCW element");
      SDDS_CopyString(&rfcw->trwake.inputFile, rfcw->trWakeFile);
      if (!rfcw->tColumn)
        SDDS_Bomb("no tColumn value for wake for RFCW element");
      SDDS_CopyString(&rfcw->trwake.tColumn, rfcw->tColumn);
      if (rfcw->WxColumn)
        SDDS_CopyString(&rfcw->trwake.WxColumn, rfcw->WxColumn);
      if (rfcw->WyColumn)
        SDDS_CopyString(&rfcw->trwake.WyColumn, rfcw->WyColumn);
    } else
      rfcw->WxColumn = rfcw->WyColumn = NULL;
  }

  rfcw->wake.charge = 0;
  rfcw->wake.bunchedBeamMode = 1;
  rfcw->wake.startBunch = rfcw->wake.endBunch = -1;
  rfcw->wake.n_bins = rfcw->n_bins;
  rfcw->wake.acausalAllowed = rfcw->wake.i0 = 0;
  rfcw->wake.interpolate = rfcw->interpolate;
  rfcw->wake.smoothing = rfcw->smoothing;
  rfcw->wake.SGHalfWidth = rfcw->SGHalfWidth;
  rfcw->wake.SGOrder = rfcw->SGOrder;
  rfcw->wake.change_p0 = rfcw->change_p0;
  rfcw->wake.factor = 1;
  if (!rfcw->initialized && rfcw->includeZWake) {
    if (rfcw->WzColumn) {
      if (!rfcw->zWakeFile)
        SDDS_Bomb("no input file for z wake for RFCW element");
      SDDS_CopyString(&rfcw->wake.inputFile, rfcw->zWakeFile);
      if (!rfcw->tColumn)
        SDDS_Bomb("no tColumn value for wake for RFCW element");
      SDDS_CopyString(&rfcw->wake.tColumn, rfcw->tColumn);
      SDDS_CopyString(&rfcw->wake.WColumn, rfcw->WzColumn);
      rfcw->wake.initialized = 0;
    } else
      rfcw->wake.WColumn = NULL;
  }

  rfcw->LSCKick.bins = rfcw->LSCBins;
  rfcw->LSCKick.interpolate = rfcw->LSCInterpolate;
  rfcw->LSCKick.lowFrequencyCutoff0 = rfcw->LSCLowFrequencyCutoff0;
  rfcw->LSCKick.lowFrequencyCutoff1 = rfcw->LSCLowFrequencyCutoff1;
  rfcw->LSCKick.highFrequencyCutoff0 = rfcw->LSCHighFrequencyCutoff0;
  rfcw->LSCKick.highFrequencyCutoff1 = rfcw->LSCHighFrequencyCutoff1;
  rfcw->LSCKick.radiusFactor = rfcw->LSCRadiusFactor;
  rfcw->LSCKick.backtrack = 0;

  rfcw->initialized = 1;

  if (rfcw->WzColumn && rfcw->includeZWake)
    rfcw->wake.factor = rfcw->length / rfcw->cellLength / (rfcw->rfca.nKicks ? rfcw->rfca.nKicks : 1);
  if ((rfcw->WxColumn || rfcw->WyColumn) && rfcw->includeTrWake)
    rfcw->trwake.factor = rfcw->length / rfcw->cellLength / (rfcw->rfca.nKicks ? rfcw->rfca.nKicks : 1);
  if (rfcw->backtrack) {
    rfcw->LSCKick.backtrack = 1;
    rfcw->rfca.backtrack = 1;
  }

  np = trackRfCavityWithWakes(part, np, &rfcw->rfca, accepted, P_central, zEnd,
                              i_pass, run, charge,
                              (rfcw->WzColumn && rfcw->includeZWake) ? &rfcw->wake : NULL,
                              ((rfcw->WxColumn || rfcw->WyColumn) && rfcw->includeTrWake) ? &rfcw->trwake : NULL,
                              rfcw->doLSC ? &rfcw->LSCKick : NULL,
                              rfcw->wakesAtEnd);
  return np;
}

/* See H. Wiedemann, Particle Accelerator Physics I, 8.2.2 */
double rfAcceptance_Fq(double q) {
  return 2 * (sqrt(q * q - 1) - acos(1 / q));
}

double solveForOverVoltage(double F, double q0) {
  return zeroNewton(&rfAcceptance_Fq, F, q0, 1e-6, 1000, 1e-12);
}

void identifyRfcaBodyFocusModel(void *pElem, long type, short *matrixMethod, short *useSRSModel, short *twFocusing1)
{
  char *bodyFocusModel;
  short standingWave;
  long nKicks, i;

  nKicks = 0;
  bodyFocusModel = NULL;
  standingWave = 0;

  switch (type) {
  case T_RFCA:
    bodyFocusModel = ((RFCA*)pElem)->bodyFocusModel;
    standingWave = ((RFCA*)pElem)->standingWave;
    nKicks = ((RFCA*)pElem)->nKicks;
    break;
  case T_RFCW:
    bodyFocusModel = ((RFCW*)pElem)->bodyFocusModel;
    standingWave = ((RFCW*)pElem)->standingWave;
    nKicks = ((RFCW*)pElem)->nKicks;
    break;
  default:
    bombElegantVA("Invalid type %ld in identifyRfcaBodyFocusModel. Report to developers.", type);
    break;
  }

  if (bodyFocusModel) {
    char *modelName[3] = {"none", "srs", "tw1"};
    switch (match_string(bodyFocusModel, modelName, 3, 0)) {
    case 0:
      break;
    case 1:
      *useSRSModel = 1;
      *matrixMethod = 1;
      if (!standingWave) {
        printWarningForTracking("Forcing STANDING_WAVE=1 for BODY_FOCUS_MODEL=SRS in RFCA or RFCW",
                                NULL);
        if (type==T_RFCA)
          ((RFCA*)pElem)->standingWave = 1;
        else
          ((RFCW*)pElem)->standingWave = 1;
      }
      break;
    case 2:
      *twFocusing1 = 1;
      *matrixMethod = 0;
      if (nKicks<10)
        bombElegant("When using BODY_FOCUS_MODEL=TW1 for RFCA or RFCW, must have N_KICKS>=10", NULL);
      if (standingWave)
        bombElegant("Can't use BODY_FOCUS_MODEL=TW1 in standing wave mode for RFCA", NULL);
      break;
    default:
      fprintf(stderr, "Error: BODY_FOCUS_MODEL=%s not understood for RFC%c. Known models are \n", 
              bodyFocusModel, type==T_RFCA?'A':'W');
      for (i=0; i<3; i++)
        fprintf(stderr, "%s%c ", modelName[i], i==2?'\n':',');
      exitElegant(1);
      break;
    }
  }
}
