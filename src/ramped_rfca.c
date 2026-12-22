/*************************************************************************\
* Copyright (c) 2002 The University of Chicago, as Operator of Argonne
* National Laboratory.
* Copyright (c) 2002 The Regents of the University of California, as
* Operator of Los Alamos National Laboratory.
* This file is distributed subject to a Software License Agreement found
* in the file LICENSE that is included with this distribution. 
\*************************************************************************/

/* file: ramped_rfca.c
 * contents: ramped_rf_cavity()
 *
 * Michael Borland, 1992, 1993.
 */
#include "mdb.h"
#include "track.h"
#include "table.h"
#ifdef HAVE_GPU
#  include "gpu_simple_rfca.h"
#endif

void set_up_ramped_rfca(RAMPRF *ramprf);

long ramped_rf_cavity(
  double **part, int64_t np, RAMPRF *ramprf, double P_central, double L_central, double zEnd, long pass) {
  int64_t ip;
  long i_volt, i_phase = 0, i_freq = 0, i;
  double P, gamma, beta, dgamma, phase, length, volt;
  double *coord, t, t0, omega, beta_i, tLookup;
  long fixed_freq;
  double dphase;
#if DEBUG
  static SDDS_TABLE debugTable;
  static long debugInitialized, debugCount = 0, debugLength;
#endif
#if USE_MPI
  long np_total, np_tmp;
#endif
#ifdef HAVE_GPU
  long onGpu = getElementOnGpu();
#endif
  RAMPRF ramprfCopy;
  short nestedCopy = 0;

  /* a nested tracking call (see trackingIsNested()) leaves the cavity as the outer run has it, including its
     accumulated time Ts: it works on a private copy and sets no phase reference */
  if (trackingIsNested()) {
    if (ramprf->phase_reference == 0)
      ramprf->phase_reference = unused_phase_reference();
    ramprfCopy = *ramprf;
    ramprf = &ramprfCopy;
    nestedCopy = 1;
  }

  log_entry("ramped_rf_cavity");

  if (ramprf->freq < 1e3 && ramprf->freq)
    printWarningForTracking("RAMPRF frequency is less than 1kHz.", "This may be an error. Consult manual for units.");
  if (fabs(ramprf->volt) < 100 && ramprf->volt)
    printWarningForTracking("RAMPRF voltage is less than 100V.", "This may be an error. Consult manual for units.");
#if (!USE_MPI)
  if (np <= 0) {
    log_exit("ramped_rf_cavity");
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
      log_exit("ramped_rf_cavity");
      return (np_total);
    }
  } else if (np <= 0) {
    log_exit("ramped_rf_cavity");
    return (np);
  }
#endif

  length = ramprf->length;

  if (ramprf->volt == 0) {
#ifdef HAVE_GPU
    if (onGpu) {
      gpu_ramped_rf_cavity(np, P_central, length, 0, 0, 0, 1);
#  ifndef GPU_VERIFY
      log_exit("ramped_rf_cavity");
      return (np);
#  else
      startCpuTimer();
#  endif
    }
#endif
    if (isSlave || !distributedBeam) {
      if (ramprf->length) {
        for (ip = 0; ip < np; ip++) {
          coord = part[ip];
          coord[0] += coord[1] * length;
          coord[2] += coord[3] * length;
          coord[4] += length;
        }
      }
    }
#if defined(HAVE_GPU) && defined(GPU_VERIFY)
    if (onGpu)
      compareGpuCpu(np, "ramped_rf_cavity");
#endif
    log_exit("ramped_rf_cavity");
    return (np);
  }

  if (!ramprf->t_Vf)
    set_up_ramped_rfca(ramprf);

  if (!ramprf->t_Vf || !ramprf->Vfactor || !ramprf->n_Vpts)
    bombElegant("no (valid) waveform data for RAMPRF", NULL);

  gamma = sqrt(sqr(P_central) + 1);
  beta = P_central / gamma;
  if (pass == 0)
    ramprf->Ts = (zEnd - length) / (beta * c_mks);
  else
    ramprf->Ts += L_central / (beta * c_mks);
  t0 = ramprf->Ts;
  /* Sample the programmed voltage/phase/frequency ramps at the TRUE macro time
     so the ramp advances across steps/turns (mirrors RAMPP, ramp_momentum.c;
     see trackingClockOffset, simple_rfca.c).  The fast RF carrier phase below
     deliberately keeps using the offset-free t0 (=Ts), which tracks the
     particle time part[][4]/(c*beta) also carried without the macro offset, so
     omega*(t-t0) stays small and free of macro-scale rounding error. */
  /* Ts accumulates the central particle's path length, so it is already laboratory time and must not
     add the time CHANGE_T=1 removed from the particle coordinates; add only the step offset. */
  tLookup = t0 + trackingClockOffsetExcludingChangeT();

  /* find position within voltage and phase ramp arrays */
  i_volt = find_nearby_array_entry(ramprf->t_Vf, ramprf->n_Vpts, tLookup);
  fixed_freq = 0;
  if (!ramprf->pwaveform)
    fixed_freq = 1;
  if (!fixed_freq) {
    i_phase = find_nearby_array_entry(ramprf->t_dP, ramprf->n_Ppts, tLookup);
    i_freq = find_nearby_array_entry(ramprf->t_ff, ramprf->n_fpts, tLookup);
  }

  volt = ramprf->volt / (1e6 * particleMassMV * particleRelSign) * linear_interpolation(ramprf->Vfactor, ramprf->t_Vf, ramprf->n_Vpts, tLookup, i_volt);
  if (!fixed_freq) {
    omega = PIx2 * ramprf->freq * linear_interpolation(ramprf->ffactor, ramprf->t_ff, ramprf->n_fpts, tLookup, i_freq);
    phase = (dphase = linear_interpolation(ramprf->dPhase, ramprf->t_dP, ramprf->n_Ppts, tLookup, i_phase) * PI / 180.0) -
            omega * t0;
  } else {
    omega = PIx2 * ramprf->freq;
    if (ramprf->phase_reference == 0)
      ramprf->phase_reference = unused_phase_reference();

    switch (get_phase_reference(&phase, ramprf->phase_reference)) {
    case REF_PHASE_RETURNED:
      /* the CHANGE_T clock when the shared fiducial phase was set */
      get_phase_reference_clock(ramprf->phase_reference, &ramprf->clockMark);
      break;
    case REF_PHASE_NOT_SET:
    case REF_PHASE_NONEXISTENT:
      if (!ramprf->fiducial_seen) {
        unsigned long mode;
        if (!(mode = parseFiducialMode(ramprf->fiducial)))
          bombElegant("invalid fiducial mode for RAMPRF element", NULL);
#ifdef HAVE_GPU
        if (onGpu)
          t0 = gpu_findFiducialTime(np, zEnd - length, length / 2, P_central, mode);
        else
#endif
        t0 = findFiducialTime(part, np, zEnd - length, length / 2, P_central, mode);
        ramprf->phase_fiducial = -omega * t0;
        ramprf->fiducial_seen = 1;
        ramprf->clockMark = trackingClockChangeTValue();
      }
      phase = ramprf->phase_fiducial;
      if (!nestedCopy) {
        set_phase_reference(ramprf->phase_reference, phase);
        set_phase_reference_clock(ramprf->phase_reference, ramprf->clockMark);
      }
      break;
    default:
      bombElegant("unknown return value from get_phase_reference()", NULL);
      break;
    }
    if (omega) {
      t0 = -ramprf->phase_fiducial / omega;
    } else
      t0 = 0;
  }

  phase += ramprf->phase * PI / 180.0;
  /* At fixed frequency, add back the phase of the time removed by CHANGE_T=1 on another cavity since
   * fiducialization (exactly zero if none).  With PHASE_WAVEFORM/FREQ_WAVEFORM the frequency varies,
   * so no correction is made; do_tracking warns about that combination. */
  if (fixed_freq)
    phase += trackingClockChangeTPhaseSince(omega, ramprf->clockMark);

#ifdef DEBUG
  if (!debugInitialized) {
    debugInitialized = 1;
    debugCount = 0;
    if (!SDDS_InitializeOutputElegant(&debugTable, SDDS_BINARY, 0, NULL, NULL, "rampedrf.debug") ||
        SDDS_DefineColumn(&debugTable, "t", NULL, "s", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&debugTable, "t0", NULL, "s", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&debugTable, "dphase", NULL, "rad", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&debugTable, "phase", NULL, "rad", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&debugTable, "V", NULL, "V", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&debugTable, "freq", NULL, "Hz", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&debugTable, "RF", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        !SDDS_WriteLayout(&debugTable) || !SDDS_StartTable(&debugTable, debugLength = 1024))
      SDDS_PrintErrors(stderr, SDDS_EXIT_PrintErrors | SDDS_VERBOSE_PrintErrors);
  }
#endif
#ifdef HAVE_GPU
  if (onGpu) {
    gpu_ramped_rf_cavity(np, P_central, length, volt, omega, phase, 0);
#  ifndef GPU_VERIFY
    log_exit("ramped_rf_cavity");
    return (np);
#  else
    startCpuTimer();
#  endif
  }
#endif
  if (isSlave || !distributedBeam) {
    for (ip = 0; ip < np; ip++) {
      coord = part[ip];
      /* apply initial drift */
      coord[0] += coord[1] * length / 2;
      coord[2] += coord[3] * length / 2;
      coord[4] += length / 2 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));

      /* compute energy kick */
      P = P_central * (1 + coord[5]);
      beta_i = P / (gamma = sqrt(sqr(P) + 1));
      t = coord[4] / (c_mks * beta_i);
      dgamma = volt * sin(omega * t + phase);

      /* apply energy kick */
      add_to_particle_energy(coord, t, P_central, dgamma);

      /* apply final drift */
      coord[0] += coord[1] * length / 2;
      coord[2] += coord[3] * length / 2;
      coord[4] += length / 2.0 * sqrt(1 + sqr(coord[1]) + sqr(coord[3]));

#if defined(IEEE_MATH)
      for (i = 0; i < 6; i++)
        if (isnan(coord[i]) || isinf(coord[i]))
          break;
      if (i != 6) {
        printf("error: bad coordinate for particle %ld in RAMPRF\n", i);
        fflush(stdout);
        for (i = 0; i < 6; i++)
          printf("%15.8e ", coord[i]);
        fflush(stdout);
        printf("\nP = %15.8e  t = %15.8e\n", P, t);
        fflush(stdout);
        abort();
      }

#endif

#ifdef DEBUG
      if (ip == 0) {
        double redPhase1;
        if ((debugCount + 1) > debugLength && !SDDS_LengthenTable(&debugTable, (debugLength += 1024)))
          SDDS_PrintErrors(stderr, SDDS_EXIT_PrintErrors | SDDS_VERBOSE_PrintErrors);
        if (!SDDS_SetRowValues(&debugTable, SDDS_BY_INDEX | SDDS_PASS_BY_VALUE,
                               debugCount,
                               0, t, 1, t0, 2, dphase,
                               3, fmod(omega * (t - t0) + phase, PIx2), 4, volt, 5, omega / PIx2,
                               6, volt * sin(omega * (t - t0) + phase), -1) ||
            !SDDS_UpdateTable(&debugTable))
          SDDS_PrintErrors(stderr, SDDS_EXIT_PrintErrors | SDDS_VERBOSE_PrintErrors);
        debugCount++;
      }
#endif
    }
  }
#if defined(HAVE_GPU) && defined(GPU_VERIFY)
  if (onGpu)
    compareGpuCpu(np, "ramped_rf_cavity");
#endif

  log_exit("ramped_rf_cavity");
  return (np);
}

void set_up_ramped_rfca(RAMPRF *ramprf) {
  TABLE data;
  long i;

  log_entry("set_up_ramprf");

  ramprf->Ts = 0;
  ramprf->fiducial_seen = 0;

  if (!ramprf->vwaveform)
    bombElegant("no voltage waveform filename given for ramprf", NULL);

  if (!getTableFromSearchPath(&data, ramprf->vwaveform, 1, 0))
    bombElegant("unable to read voltage waveform for ramprf", NULL);

  if (data.n_data <= 1)
    bombElegant("ramprf voltage waveform contains less than 2 points", NULL);

  ramprf->t_Vf = data.c1;
  ramprf->Vfactor = data.c2;
  ramprf->n_Vpts = data.n_data;
  for (i = 0; i < ramprf->n_Vpts - 1; i++)
    if (ramprf->t_Vf[i] > ramprf->t_Vf[i + 1])
      bombElegant("time values are not monotonically increasing in ramprf voltage waveform", NULL);
  tfree(data.xlab);
  tfree(data.ylab);
  tfree(data.title);
  tfree(data.topline);
  data.xlab = data.ylab = data.title = data.topline = NULL;

  if ((ramprf->fwaveform && !ramprf->pwaveform) || (!ramprf->fwaveform && ramprf->pwaveform))
    bombElegant("you must give both a freq_waveform and a phase_waveform, or else give neither (RAMPRF)", NULL);

  if (ramprf->pwaveform) {
    if (!getTableFromSearchPath(&data, ramprf->pwaveform, 1, 0))
      bombElegant("unable to read phase waveform for ramprf", NULL);

    if (data.n_data <= 1)
      bombElegant("ramprf phase waveform contains less than 2 points", NULL);

    ramprf->t_dP = data.c1;
    ramprf->dPhase = data.c2;
    ramprf->n_Ppts = data.n_data;
    for (i = 0; i < ramprf->n_Ppts - 1; i++)
      if (ramprf->t_dP[i] > ramprf->t_dP[i + 1])
        bombElegant("time values are not monotonically increasing in phase ramprf waveform", NULL);
    tfree(data.xlab);
    tfree(data.ylab);
    tfree(data.title);
    tfree(data.topline);
    data.xlab = data.ylab = data.title = data.topline = NULL;
  }

  if (ramprf->fwaveform) {
    if (!getTableFromSearchPath(&data, ramprf->fwaveform, 1, 0))
      bombElegant("unable to read frequency waveform for ramprf", NULL);

    if (data.n_data <= 1)
      bombElegant("ramprf frequency waveform contains less than 2 points", NULL);

    ramprf->t_ff = data.c1;
    ramprf->ffactor = data.c2;
    ramprf->n_fpts = data.n_data;
    for (i = 0; i < ramprf->n_fpts - 1; i++)
      if (ramprf->t_ff[i] > ramprf->t_ff[i + 1])
        bombElegant("time values are not monotonically increasing in frequency ramprf waveform", NULL);
    tfree(data.xlab);
    tfree(data.ylab);
    tfree(data.title);
    tfree(data.topline);
    data.xlab = data.ylab = data.title = data.topline = NULL;
  }

  log_exit("set_up_ramprf");
}

long find_nearby_array_entry(double *entry, long n, double key) {
  long hi, mid, lo;

  lo = 0;
  hi = n - 1;
  if (entry[lo] > key)
    return (-1);
  if (entry[hi] < key)
    return (n - 1);
  while ((hi - lo) > 1) {
    mid = (hi + lo) / 2;
    if (key < entry[mid])
      hi = mid;
    else
      lo = mid;
  }
  return (lo);
}

double linear_interpolation(double *y, double *t, long n, double t0, long i) {
  if (i < 0)
    i = 0;
  if (i >= n - 1)
    i = n - 2;
  while (i <= n - 2 && t0 > t[i + 1])
    i++;
  if (i == n - 1)
    return (y[n - 1]);
  while (i >= 0 && t0 < t[i])
    i--;
  if (i == -1)
    return (y[0]);
  if (!(t0 >= t[i] && t0 <= t[i + 1])) {
    printf("failure to bracket point in time array: t0=%e, t[0] = %e, t[n-1] = %e\n",
           t0, t[0], t[n - 1]);
    fflush(stdout);
    abort();
  }
  return (y[i] + (y[i + 1] - y[i]) / (t[i + 1] - t[i]) * (t0 - t[i]));
}
