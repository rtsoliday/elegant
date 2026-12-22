/************************************************************************* \
* Copyright (c) 2002 The University of Chicago, as Operator of Argonne
* National Laboratory.
* Copyright (c) 2002 The Regents of the University of California, as
* Operator of Los Alamos National Laboratory.
* This file is distributed subject to a Software License Agreement found
* in the file LICENSE that is included with this distribution. 
\*************************************************************************/

#if USE_MPI
#  include "mpi.h" /* Defines the interface to MPI allowing the use of all MPI functions. */
#  if USE_MPE
#    include "mpe.h" /* Defines the MPE library */
#  endif
#endif
#include <cfloat>
#include <climits>
#include <cmath>
#include <complex>
#include <limits>
#include "mdb.h"
#include "track.h"
#include "match_string.h"
#ifdef HAVE_GPU
#  include "gpu_space_charge.h"
#endif

#ifdef HAVE_GPU
/* The device's own centroid and sigma sums (the single-bunch branches below) are this rank's alone, so
 * with a distributed beam the CPU code runs instead: its bunch count, computeRmsCoordinate() and the
 * other MPI calls over the workers, on a read-only copy of the particles (gpu-Pelegant, November 19,
 * 2026).  The kick then stays on the device when it can (the in-loop branch of trackThroughSCMULT()). */
#  if USE_MPI
#    define SCMULT_DEVICE_SUMS (!distributedBeam)
#  else
#    define SCMULT_DEVICE_SUMS 1
#  endif
static double **scmultHostParticles(double **part0, long np0, long idSlotsPerBunch, const char *reason) {
#  if USE_MPI && !defined(GPU_VERIFY)
  if (distributedBeam && (gpu_scmult_can_skip_cpu(np0, idSlotsPerBunch) || getElementOnGpu()))
    return copyParticlesToCpuReadOnly(reason);
#  endif
  if (gpu_scmult_can_skip_cpu(np0, idSlotsPerBunch) || getElementOnGpu())
    return forceParticlesToCpu(reason);
  return part0;
}
#endif

typedef struct {
  double rawSigma[3]; /* whole-bunch sizes at the SCMULT kick before filtering; dmux/dmuy are integrated with these */
  double dmux, dmuy;
  double center[3];
  double sigma[3];
} BUNCH_DATA;  

/* There's no reason to use a structure here since these are all local variables.
 * Note that they can't be part of the SCMULT elements since the information is needed
 * across such elements.
 */
typedef struct {
  double beta0;                 /* reference speed in units of c for time slices */
  long verbosity;
  long horizontal, vertical, longitudinal, uniform;
  long nonlinear, sliceThreshold, sliceInterpolation;
  double sliceDuration;
  double averagingFactor;
  double c0;   			/* c0=re*np/(2*Pi)^(3/2) -> calculate once.  */
  double c1;	 		/* c1=c0/p0^3 */
  double length;
  long nBunches;
  BUNCH_DATA *bunchData;
  long haveStartTwiss;          /* nonzero if startTwiss holds the Twiss parameters at the beamline entrance */
  TWISS startTwiss;
} SPACE_CHARGE;

static short firstCall = 1;
static SPACE_CHARGE sc;

static unsigned long historyGeneration = 1;

extern "C" void resetSCMULTHistory(void) {
  if (++historyGeneration == 0)
    bombElegant("SCMULT history generation overflow.", NULL);
}

/* Twiss parameters at the entrance of the beamline, used by accumulateSCMULT() as the entrance values
 * of the first element, which has no predecessor (set by do_tracking() before initializeSCMULT()) */
extern "C" void setSCMULTStartTwiss(TWISS *twiss0) {
  if ((sc.haveStartTwiss = (twiss0 != NULL)))
    sc.startTwiss = *twiss0;
}

void linearSCKick(double *coord, ELEMENT_LIST *eptr, double *centroid, double *sigma, double charge, long iBunch);
int nonlinearSCKick(double *coord, ELEMENT_LIST *eptr, double *centroid, double *sigma, double *kick, double charge, long iBunch);

static double linearSliceScale(const double *bunch, const double *slice, int plane);

/* Called only for an unsliced kick with averaging active: rescales the strength, integrated with the
 * unfiltered sizes in rawSigma, to the filtered sizes in sigma.  The kick consumes and resets it. */
static void scaleUnslicedStrength(BUNCH_DATA *bunch) {
  bunch->dmux *= linearSliceScale(bunch->rawSigma, bunch->sigma, 0);
  bunch->dmuy *= linearSliceScale(bunch->rawSigma, bunch->sigma, 1);
}

static void applySCKick(double *coord, ELEMENT_LIST *eptr,
                        double *centroid, double *sigma,
                        double charge, long iBunch) {
  if (!sc.nonlinear) {
    linearSCKick(coord, eptr, centroid, sigma, charge, iBunch);
  } else {
    double kick[2];
    if (!nonlinearSCKick(coord, eptr, centroid, sigma, kick, charge, iBunch)) {
      linearSCKick(coord, eptr, centroid, sigma, charge, iBunch);
      return;
    }
    if (sc.horizontal)
      coord[1] += kick[0];
    if (sc.vertical)
      coord[3] += kick[1];
  }
}

void setupSCEffect(NAMELIST_TEXT *nltext, RUN *run, LINE_LIST *beamline) {
#include "insertSCeffects.h"
  long i;

  /* process the namelist text */
  set_namelist_processing_flags(STICKY_NAMELIST_DEFAULTS);
  set_print_namelist_flags(0);
  if (processNamelist(&insert_sceffects, nltext) == NAMELIST_ERROR)
    bombElegant(NULL, NULL);
  if (echoNamelists)
    print_namelist(stdout, &insert_sceffects);

  if (clear) {
    clearSCSpecs();
    if (!name && !type)
      return;
  }
  if (disable)
    return;

  if (!name || !strlen(name))
    bombElegant((char *)"no name given", NULL);
  str_toupper(name);
  if (has_wildcards(name) && strchr(name, '-'))
    name = expand_ranges(name);
  if (type) {
    str_toupper(type);
    if (has_wildcards(type) && strchr(type, '-'))
      type = expand_ranges(type);
    for (i = 0; i < N_TYPES; i++)
      if (wild_match(entity_name[i], type))
        break;
    if (i == N_TYPES) {
      fprintf(stderr, (char *)"type pattern %s does not match any known type", type);
      exitElegant(1);
    }
  }
  if (exclude) {
    str_toupper(exclude);
    if (has_wildcards(exclude) && strchr(exclude, '-'))
      exclude = expand_ranges(exclude);
  }

  if (getSCMULTSpecCount())
    printWarning((char*)"Multiple insert_sceffects commands given.",
		 (char*)"Calculation settings will be taken from the last command.");
  
  addSCSpec(name, type, exclude, skip, verbosity);
  cp_str(&(scMultName), element_prefix);

  if (!firstCall) {
    if (sc.bunchData)
      free(sc.bunchData);
    sc.bunchData = NULL;
  }
  sc.vertical = vertical;
  sc.horizontal = horizontal;
  sc.longitudinal = longitudinal;
  sc.nonlinear = nonlinear;
  sc.uniform = uniform_distribution;
  sc.sliceDuration = slice_duration;
  sc.sliceThreshold = slice_threshold;
  sc.sliceInterpolation = slice_interpolation;
  resetSCMULTHistory();
  sc.bunchData = NULL;
  sc.nBunches = 0;
  firstCall = 0;
  
  if ((sc.averagingFactor = averaging_factor) <= 0 || averaging_factor > 1)
    bombElegant("averaging_factor must be on (0, 1]", NULL);
  if (averaging_factor < 1 && !nonlinear)
    bombElegant("averaging_factor is ignore for linear mode", NULL);

  if (longitudinal)
    printWarning((char *)"The longitudinal space-charge effect is not implemented by SCMULT.",
                 (char *)"Consider using LSCDRIFT elements.");

}

/* track through space charge element */
void trackThroughSCMULT(double **part0, int64_t np0, double Po, long iPass, ELEMENT_LIST *eptr, CHARGE *charge) {
  int64_t i;
  long *pbin = NULL;       /* array to record which bin each particle is in */
  double *time0 = NULL;    /* array to record arrival time of each particle */
  double *time = NULL;     /* array to record arrival time of each particle, for working bucket */
  double **part = NULL;    /* particle buffer for working bucket */
  long *ibParticle = NULL; /* array to record which bucket each particle is in */
  int64_t **ipBucket = NULL;  /* array to record particle indices in part0 array for all particles in each bucket */
  int64_t *npBucket = NULL;   /* array to record how many particles are in each bucket */
  /* long ib, nb = 0, n_binned = 0; */
  long iBucket, nBuckets;
  int64_t max_np = 0, ip, np;
  double tmin, tmax;
  double totalCharge;
#ifdef HAVE_GPU
  long scmultOnGpu;
  long scmultHostReadOnly = 0;
#endif

#ifdef DEBUG
  printf("entered trackThroughSCMULT\n");
  fflush(stdout);
#endif

#ifdef HAVE_GPU
  if (SCMULT_DEVICE_SUMS && (isSlave || !distributedBeam) && charge && eptr && eptr->twiss &&
      sc.bunchData && sc.nBunches == 1 &&
      gpu_scmult_single_bunch_supported(np0, charge->idSlotsPerBunch,
                                        sc.nonlinear, sc.sliceDuration,
                                        sc.horizontal, sc.vertical)) {
#  ifdef GPU_VERIFY
    if (getElementOnGpu())
      part0 = forceParticlesToCpu("trackThroughSCMULT verification");
#  endif
    if (gpu_scmult_compute_centroid_sigma(np0, Po,
                                          sc.bunchData[0].center,
                                          sc.bunchData[0].sigma) &&
        gpu_scmult_kick_supported(sc.nonlinear, sc.bunchData[0].sigma,
                                  sc.horizontal, sc.vertical,
                                  eptr->twiss->betax, eptr->twiss->betay)) {
      SCMULT *scmult = (SCMULT *)eptr->p_elem;
      totalCharge = np0 * charge->macroParticleCharge;
      for (int j = 0; j < 3; j++)
        sc.bunchData[0].rawSigma[j] = sc.bunchData[0].sigma[j];
      if (np0 && scmult->lastSigmaGeneration == historyGeneration && !(iPass == 0 || sc.averagingFactor == 1)) {
        for (int j = 0; j < 3; j++)
          sc.bunchData[0].sigma[j] =
            (1 - sc.averagingFactor) * scmult->lastSigma[j] +
            sc.averagingFactor * sc.bunchData[0].sigma[j];
        /* the kick uses the filtered sizes: rescale the strength, integrated with the unfiltered sizes */
        scaleUnslicedStrength(&sc.bunchData[0]);
      }
      if (np0) {
        for (int j = 0; j < 3; j++)
          scmult->lastSigma[j] = sc.bunchData[0].sigma[j];
        scmult->lastSigmaGeneration = historyGeneration;
      }
      if (sc.nonlinear)
        gpu_track_through_scmult_nonlinear(np0, totalCharge, sc.c1,
                                           sc.horizontal, sc.vertical,
                                           sc.uniform,
                                           sc.bunchData[0].center,
                                           sc.bunchData[0].sigma,
                                           sc.bunchData[0].dmux,
                                           sc.bunchData[0].dmuy,
                                           eptr->twiss->betax,
                                           eptr->twiss->betay);
      else
        gpu_track_through_scmult_linear(np0, totalCharge, sc.c1,
                                        sc.horizontal, sc.vertical,
                                        sc.uniform,
                                        sc.bunchData[0].center,
                                        sc.bunchData[0].sigma,
                                        sc.bunchData[0].dmux,
                                        sc.bunchData[0].dmuy,
                                        eptr->twiss->betax,
                                        eptr->twiss->betay);
#  ifdef GPU_VERIFY
#    if defined(_OPENMP)
#      pragma omp parallel for num_threads(gpuGetOmpTrackingThreads()) schedule(static) if(gpuOmpLightLoopRequested(np0))
#    endif
      for (i = 0; i < np0; i++) {
        applySCKick(part0[i], eptr, sc.bunchData[0].center,
                    sc.bunchData[0].sigma, totalCharge, 0);
      }
      compareGpuCpu(np0, sc.nonlinear ?
                    "trackThroughSCMULT nonlinear resident" :
                    "trackThroughSCMULT linear resident");
#  endif
      /* the strength integration in accumulateSCMULT() resumes from the unfiltered sizes */
      for (int j = 0; j < 3; j++)
        sc.bunchData[0].sigma[j] = sc.bunchData[0].rawSigma[j];
      sc.bunchData[0].dmux = sc.bunchData[0].dmuy = 0.0;
      return;
    }
  }
#  if USE_MPI && !defined(GPU_VERIFY)
  /* the CPU code makes the MPI calls; a read-only copy serves when the device will kick */
  if (!SCMULT_DEVICE_SUMS && getElementOnGpu() && charge &&
      (gpu_scmult_linear_supported(np0, 1, sc.nonlinear, sc.sliceDuration, sc.horizontal, sc.vertical) ||
       gpu_scmult_nonlinear_supported(np0, 1, sc.nonlinear, sc.sliceDuration, sc.horizontal, sc.vertical))) {
    part0 = copyParticlesToCpuReadOnly("trackThroughSCMULT sums under MPI");
    scmultHostReadOnly = 1;
  } else
#  endif
  if (getElementOnGpu())
    part0 = forceParticlesToCpu("trackThroughSCMULT fallback");
#endif

  if (isSlave || !distributedBeam) {
    index_bunch_assignments(part0, np0, charge->idSlotsPerBunch, Po, &time0, &ibParticle, &ipBucket, &npBucket, &nBuckets, -1);

#ifdef DEBUG
    if (nBuckets > 1) {
      printf("%ld buckets\n", nBuckets);
      fflush(stdout);
      for (iBucket = 0; iBucket < nBuckets; iBucket++) {
        printf("bucket %ld: %" PRId64 " particles\n", iBucket, npBucket ? npBucket[iBucket] : (int64_t)0);
        fflush(stdout);
      }
    }
#endif

    if (sc.nBunches!=0 && sc.nBunches!=nBuckets)
      bombElegantVA((char*)"Change in number of bunches from %ld to %ld seen in SCMULT. Not supported.\n",
		    sc.nBunches, nBuckets);
    if (!sc.bunchData)
      bombElegant("Bucket data not allocated for SCMULT (2). This is a bug!", NULL);
      
    for (iBucket = 0; iBucket < nBuckets; iBucket++) {
      int haveParticles;
      if (nBuckets == 1) {
        time = time0;
        part = part0;
        np = np0;
        pbin = (long*)trealloc(pbin, sizeof(*pbin) * (max_np = np));
      } else {
#if USE_MPI
        /* With a distributed beam a worker with none of this bucket's particles does not skip it: it makes
         * the same collective calls below with np=0.  A bucket empty on all workers is skipped by all of
         * them alike after the global count below. */
        if (isSlave && distributedBeam)
          np = npBucket ? npBucket[iBucket] : 0;
        else
#endif
        if ((np = npBucket[iBucket]) == 0)
          continue;
#ifdef DEBUG
        printf("SCMULT: copying data to work array, iBucket=%ld, np=%" PRId64 "\n", iBucket, np);
        fflush(stdout);
#endif
        if (np > max_np) {
          if (part)
            free_czarray_2d((void **)part, max_np, totalPropertiesPerParticle);
          part = (double **)czarray_2d(sizeof(double), np, totalPropertiesPerParticle);
          time = (double *)trealloc(time, sizeof(*time) * np);
          pbin = (long *)trealloc(pbin, sizeof(*pbin) * np);
          max_np = np;
        }
        GPU_OMP_PARALLEL_FOR(gpuOmpLightLoopRequested(np),
        for (ip=0; ip < np; ip++) {
          time[ip] = time0[ipBucket[iBucket][ip]];
          memcpy(part[ip], part0[ipBucket[iBucket][ip]], sizeof(double) * totalPropertiesPerParticle);
        });
      }
	
      tmax = -(tmin = DBL_MAX);
#if USE_MPI
      /* a distributed worker with none of this bucket's particles keeps the sentinels (time may be NULL);
       * find_global_min_max() ignores its values */
      if (!(isSlave && distributedBeam) || np)
#endif
        find_min_max(&tmin, &tmax, time, np);
#ifdef DEBUG
      printf("SCMULT: tmin=%21.15le, tmax=%21.15le, np=%" PRId64 "\n", tmin, tmax, np);
      fflush(stdout);
#endif
      haveParticles = np != 0;
#if USE_MPI
      totalCharge = 0;
      if (isSlave && distributedBeam) {
	int64_t np_total;
	find_global_min_max(&tmin, &tmax, np, workers);
	MPI_Allreduce(&np, &np_total, 1, MPI_INT64_T, MPI_SUM, workers);
	haveParticles = np_total != 0;
	/* a bucket of a multibunch beam empty on all workers is skipped by all of them alike, as serial does */
	if (!np_total && nBuckets != 1)
	  continue;
	totalCharge = np_total*charge->macroParticleCharge;
#ifdef DEBUG
	printf("SCMULT: global tmin=%21.15le, tmax=%21.15le, np=%" PRId64 ", Q=%le C\n", tmin, tmax, np_total, totalCharge);
	fflush(stdout);
#endif
      } else
        totalCharge = np*charge->macroParticleCharge;
#else
      totalCharge = np*charge->macroParticleCharge;
#ifdef DEBUG
      printf("SCMULT: global tmin=%21.15le, tmax=%21.15le, np=%" PRId64 ", Q=%le C\n", tmin, tmax, np, totalCharge);
      fflush(stdout);
#endif
#endif

      /* Compute rms sizes */
      for (int j=0; j<3; j++)
	sc.bunchData[iBucket].sigma[j] = computeRmsCoordinate(part, 2*j, np, &(sc.bunchData[iBucket].center[j]), NULL);
#ifdef DEBUG
      printf("SCMULT: sigmax, y, z = %le, %le, %le; %" PRId64 " particles, %le C\n", sc.bunchData[iBucket].sigma[0], sc.bunchData[iBucket].sigma[1], sc.bunchData[iBucket].sigma[2], np, totalCharge);
      fflush(stdout);
#endif
      {
	/* Values from the last pass for averaging.  With several bunches, each bunch uses its own values. */
	SCMULT *scmult = (SCMULT *)eptr->p_elem;
	double *lastSigma = scmult->lastSigma;
	unsigned long *generation = &scmult->lastSigmaGeneration;
	if (nBuckets != 1) {
	  if (scmult->lastSigmaBunches != nBuckets) {
	    if (scmult->lastSigmaBunch)
	      free(scmult->lastSigmaBunch);
	    scmult->lastSigmaBunch = (SCMULT_BUNCH_HISTORY *)calloc(nBuckets, sizeof(*scmult->lastSigmaBunch));
	    if (!scmult->lastSigmaBunch)
	      bombElegant("Unable to allocate bunch history for SCMULT.", NULL);
	    scmult->lastSigmaBunches = nBuckets;
	  }
	  lastSigma = scmult->lastSigmaBunch[iBucket].sigma;
	  generation = &scmult->lastSigmaBunch[iBucket].generation;
	}
	for (int j=0; j<3; j++)
	  sc.bunchData[iBucket].rawSigma[j] = sc.bunchData[iBucket].sigma[j];
	if (haveParticles && *generation == historyGeneration && !(iPass == 0 || sc.averagingFactor == 1)) {
	  /* average over turns if requested */
	  for (int j=0; j<3; j++)
	    sc.bunchData[iBucket].sigma[j] = (1 - sc.averagingFactor) * lastSigma[j] + sc.averagingFactor * sc.bunchData[iBucket].sigma[j];
	  /* unsliced kicks use the filtered sizes: rescale the strength, integrated with the unfiltered sizes */
	  if (sc.sliceDuration<=0)
	    scaleUnslicedStrength(&sc.bunchData[iBucket]);
	}
	/* Save values in case we need them for future averaging */
	if (haveParticles) {
	  for (int j=0; j<3; j++)
	    lastSigma[j] = sc.bunchData[iBucket].sigma[j];
	  *generation = historyGeneration;
	}
      }
      /* the kicks below divide by the beta functions at this SCMULT element */
      if (!eptr->twiss && np && (sc.nonlinear || sc.horizontal || sc.vertical))
        bombElegantVA((char*)"Twiss parameters are not available at %s#%ld for SCMULT. Twiss parameters must be calculated for every element tracked with space charge.\n",
                      eptr->name, eptr->occurence);
#ifdef HAVE_GPU
	      scmultOnGpu = 0;
	      if ((gpu_scmult_linear_supported(np, nBuckets, sc.nonlinear,
	                                       sc.sliceDuration, sc.horizontal,
	                                       sc.vertical) ||
	           gpu_scmult_nonlinear_supported(np, nBuckets, sc.nonlinear,
	                                          sc.sliceDuration, sc.horizontal,
	                                          sc.vertical)) &&
	          eptr->twiss &&
	          gpu_scmult_kick_supported(sc.nonlinear, sc.bunchData[iBucket].sigma,
	                                    sc.horizontal, sc.vertical,
	                                    eptr->twiss->betax, eptr->twiss->betay)) {
		if (sc.nonlinear)
		  gpu_track_through_scmult_nonlinear(np, totalCharge, sc.c1,
		                                   sc.horizontal, sc.vertical,
		                                   sc.uniform,
		                                   sc.bunchData[iBucket].center,
		                                   sc.bunchData[iBucket].sigma,
		                                   sc.bunchData[iBucket].dmux,
		                                   sc.bunchData[iBucket].dmuy,
		                                   eptr->twiss->betax,
		                                   eptr->twiss->betay);
		else
		  gpu_track_through_scmult_linear(np, totalCharge, sc.c1,
		                                sc.horizontal, sc.vertical,
		                                sc.uniform,
		                                sc.bunchData[iBucket].center,
		                                sc.bunchData[iBucket].sigma,
		                                sc.bunchData[iBucket].dmux,
		                                sc.bunchData[iBucket].dmuy,
		                                eptr->twiss->betax,
		                                eptr->twiss->betay);
#  ifdef GPU_VERIFY
#    if defined(_OPENMP)
#      pragma omp parallel for num_threads(gpuGetOmpTrackingThreads()) schedule(static) if(gpuOmpLightLoopRequested(np))
#    endif
		for (i = 0; i < np; i++) {
		  applySCKick(part[i], eptr, sc.bunchData[iBucket].center,
			      sc.bunchData[iBucket].sigma, totalCharge, iBucket);
		}
		compareGpuCpu(np, sc.nonlinear ?
		              "trackThroughSCMULT nonlinear" :
		              "trackThroughSCMULT linear");
#  endif
		scmultOnGpu = 1;
	      }
	      if (!scmultOnGpu) {
		if (scmultHostReadOnly) {
		  /* the CPU kicks after all: the host copy becomes the beam */
		  part0 = forceParticlesToCpu("trackThroughSCMULT CPU kick under MPI");
		  if (nBuckets == 1)
		    part = part0;
		  scmultHostReadOnly = 0;
		}
#endif
		if (sc.sliceDuration<=0) {
		  /* compute kicks using unsliced method */
		  GPU_OMP_PARALLEL_FOR(gpuOmpLightLoopRequested(np),
		  for (i = 0; i < np; i++) {
		    applySCKick(part[i], eptr, sc.bunchData[iBucket].center,
				sc.bunchData[iBucket].sigma, totalCharge, iBucket);
		  });
		} else {
		  /* compute kicks using sliced method */
		  long nSlices, iSlice;
		  double *QTime, *xyCentroidTime[2], *xySizeTime[2];
		  tmin -= sc.sliceDuration/2;
		  tmax += sc.sliceDuration/2;
		  double nSlicesDouble = (tmax-tmin)/sc.sliceDuration+1;
		  if (!(nSlicesDouble >= 1.0 && nSlicesDouble < std::ldexp(1.0, std::numeric_limits<long>::digits)))
		    bombElegantVA((char*)"Error in trackThroughSCMULT: invalid number of slices (%le), t:[%le, %le], dt=%le\n",
				  nSlicesDouble, tmin, tmax, sc.sliceDuration);
		  nSlices = (long)nSlicesDouble;
		  if ((unsigned long)nSlices > (std::numeric_limits<size_t>::max)() / sizeof(*QTime))
		    bombElegantVA((char*)"Error in trackThroughSCMULT: slice array size too large for %ld slices, t:[%le, %le], dt=%le\n",
				  nSlices, tmin, tmax, sc.sliceDuration);
#if USE_MPI
		  if (isSlave && distributedBeam && nSlices > INT_MAX)
		    bombElegantVA((char*)"Error in trackThroughSCMULT: number of slices (%ld) exceeds MPI count limit, t:[%le, %le], dt=%le\n",
				  nSlices, tmin, tmax, sc.sliceDuration);
#endif
		  QTime = (double*)calloc(nSlices, sizeof(*QTime));
		  xyCentroidTime[0] = (double*)calloc(nSlices, sizeof(*xyCentroidTime[0]));
		  xyCentroidTime[1] = (double*)calloc(nSlices, sizeof(*xyCentroidTime[1]));
		  xySizeTime[0] = (double*)calloc(nSlices, sizeof(*xySizeTime[0]));
		  xySizeTime[1] = (double*)calloc(nSlices, sizeof(*xySizeTime[1]));
		  if (!QTime || !xyCentroidTime[0] || !xyCentroidTime[1] || !xySizeTime[0] || !xySizeTime[1])
		    bombElegantVA((char*)"Error in trackThroughSCMULT: unable to allocate slice arrays for %ld slices, t:[%le, %le], dt=%le\n",
				  nSlices, tmin, tmax, sc.sliceDuration);
#if USE_MPI
		  /* a distributed worker with none of this bucket's particles keeps its calloc'd (zero) histograms
		   * (part, time and pbin may be NULL) and still joins the reductions below */
		  if (!(isSlave && distributedBeam) || np)
#endif
		  {
		    binTimeDistribution(QTime, pbin, tmin, sc.sliceDuration, nSlices, time, part, Po, np);
		    binTransverseTimeDistribution(xyCentroidTime, NULL, pbin, tmin, sc.sliceDuration, nSlices, time, part, Po, np, 0.0, 0.0, 1, 1);
		    binTransverseTimeDistribution(xySizeTime, NULL, pbin, tmin, sc.sliceDuration, nSlices, time, part, Po, np, 0.0, 0.0, 2, 2);
		  }
#if USE_MPI
	if (isSlave && distributedBeam) {
	  /* Sum charge distribution across all processors */
	  double *buffer;
	  buffer = (double*)malloc(sizeof(double) * nSlices);
	  if (!buffer)
	    bombElegantVA((char*)"Error in trackThroughSCMULT: unable to allocate MPI buffer for %ld slices\n",
			  nSlices);
	  MPI_Allreduce(QTime, buffer, nSlices, MPI_DOUBLE, MPI_SUM, workers);
	  memcpy(QTime, buffer, sizeof(double) * nSlices);
	  for (int plane=0; plane<2; plane++) {
	    MPI_Allreduce(xyCentroidTime[plane], buffer, nSlices, MPI_DOUBLE, MPI_SUM, workers);
	    memcpy(xyCentroidTime[plane], buffer, sizeof(double) * nSlices);
	    MPI_Allreduce(xySizeTime[plane], buffer, nSlices, MPI_DOUBLE, MPI_SUM, workers);
	    memcpy(xySizeTime[plane], buffer, sizeof(double) * nSlices);
	  }
	  free(buffer);
	}
#endif
		  for (iSlice=0; iSlice<nSlices; iSlice++) {
		    if (QTime[iSlice]) {
		      double d;
		      for (int plane=0; plane<2; plane++) {
		        if (QTime[iSlice]>=sc.sliceThreshold)
			  /* compute slice centroid */
			  xyCentroidTime[plane][iSlice] /= QTime[iSlice];
		        else
			  xyCentroidTime[plane][iSlice] = sc.bunchData[iBucket].center[plane];
		        /* compute slice rms size. If invalid or too few particles, use whole-beam value */
		        if (QTime[iSlice]>=sc.sliceThreshold &&
			    (d = xySizeTime[plane][iSlice]/QTime[iSlice] - sqr(xyCentroidTime[plane][iSlice]))>=0)
			  xySizeTime[plane][iSlice] = sqrt(d);
		        else
			  xySizeTime[plane][iSlice] = sc.bunchData[iBucket].sigma[plane];
		      }
		    } else {
		      /* Interpolation can use an empty neighboring slice. */
		      for (int plane=0; plane<2; plane++) {
		        xyCentroidTime[plane][iSlice] = sc.bunchData[iBucket].center[plane];
		        xySizeTime[plane][iSlice] = sc.bunchData[iBucket].sigma[plane];
		      }
		    }
		    QTime[iSlice] *= charge->macroParticleCharge;
		  }
		  GPU_OMP_PARALLEL_FOR(gpuOmpLightLoopRequested(np),
		  for (i = 0; i < np; i++) {
		    double centroid[3], sigma[3], sliceCharge;
		    long particleSlice = pbin[i];
		    double *particleCoord = part[i];
		    centroid[2] = 0;
		    sigma[2] = sc.sliceDuration*c_mks; /* not actually used */
		    if (particleSlice<0 || particleSlice>(nSlices-1))
		      continue; /* not binned, so no slice data; no kick */
		    if (sc.sliceInterpolation==0 || nSlices<2) {
		      for (int plane=0; plane<2; plane++) {
		        centroid[plane] = xyCentroidTime[plane][particleSlice];
		        sigma[plane] = xySizeTime[plane][particleSlice];
		      }
		      sliceCharge = QTime[particleSlice];
		    } else {
		      double timeOffset;
		      long ib;
		      short interpolate = sc.sliceInterpolation;
		      if ((ib = particleSlice)<0 || ib>(nSlices-1)) {
		        interpolate = 0;
		        timeOffset = 0;
		      }
		      else
		        timeOffset = time[i] - (tmin + ib*sc.sliceDuration); /* distance to bin center */
		      if (ib && (timeOffset<0 || ib==nSlices-1)) {
		        ib--;
		        timeOffset += sc.sliceDuration;
		      }
		      for (int plane=0; plane<2; plane++) {
		        if (!interpolate) {
			  centroid[plane] = xyCentroidTime[plane][particleSlice];
			  sigma[plane] = xySizeTime[plane][particleSlice];
			  sliceCharge = QTime[particleSlice];
		        } else {
			  centroid[plane] = xyCentroidTime[plane][ib] + (xyCentroidTime[plane][ib+1]-xyCentroidTime[plane][ib])/sc.sliceDuration*timeOffset;
			  sigma[plane] = xySizeTime[plane][ib] + (xySizeTime[plane][ib+1]-xySizeTime[plane][ib])/sc.sliceDuration*timeOffset;
			  sliceCharge = QTime[ib] + (QTime[ib+1]-QTime[ib])/sc.sliceDuration*timeOffset;
		        }
		      }
		    }
		    applySCKick(particleCoord, eptr, centroid, sigma,
				sliceCharge, iBucket);
		  });
		  free(QTime);
		  free(xyCentroidTime[0]);
		  free(xyCentroidTime[1]);
		  free(xySizeTime[0]);
		  free(xySizeTime[1]);
		}
#ifdef HAVE_GPU
	      }
#endif

      if (nBuckets != 1) {
	/* Move data back to input array */
        GPU_OMP_PARALLEL_FOR(gpuOmpLightLoopRequested(np),
        for (ip = 0; ip < np; ip++)
          memcpy(part0[ipBucket[iBucket][ip]], part[ip], sizeof(double) * totalPropertiesPerParticle);
        );
      }
      /* the strength integration in accumulateSCMULT() resumes from the unfiltered sizes */
      for (int j=0; j<3; j++)
	sc.bunchData[iBucket].sigma[j] = sc.bunchData[iBucket].rawSigma[j];
      sc.bunchData[iBucket].dmux = sc.bunchData[iBucket].dmuy = 0.0; /* reset space charge strength */
    }
  }

  if (pbin)
    free(pbin);
  if (time && time!=time0)
    free(time);
  if (part && part!=part0)
    free_czarray_2d((void **)part, max_np, totalPropertiesPerParticle);
  if (isSlave || !distributedBeam)
    free_bunch_index_memory(time0, ibParticle, ipBucket, npBucket, nBuckets);

#ifdef DEBUG
  printf("returning from trackThroughSCMULT\n");
  fflush(stdout);
#endif
}

/* Ratio of bunch[plane]*(bunch[0]+bunch[1]) to slice[plane]*(slice[0]+slice[1]): rescales the strength
 * dmux/dmuy, integrated with the unfiltered whole-bunch sizes in bunch, to the sizes used for the kick
 * (slice sizes, or filtered whole-bunch sizes).  Exactly 1 if the transverse sizes agree. */
static double linearSliceScale(const double *bunch, const double *slice, int plane) {
  if (bunch[0] == slice[0] && bunch[1] == slice[1])
    return 1;
  if (!(slice[plane] > 0 && bunch[plane] > 0 &&
        slice[1-plane] >= 0 && bunch[1-plane] >= 0))
    return 1;
  double bunchSum = bunch[0] + bunch[1];
  double sliceSum = slice[0] + slice[1];
  if (bunchSum > DBL_MAX || sliceSum > DBL_MAX)
    return 1;
  double scale = (bunch[plane] / slice[plane]) * (bunchSum / sliceSum);
  return scale > 0 && scale <= DBL_MAX ? scale : 1;
}

void linearSCKick(double *coord, ELEMENT_LIST *eptr, double *centroid, double *sigma, double charge, long iBunch) {
  double k0, kx, ky;
  if (sc.sliceDuration>0) {
    k0 = sc.c1 /(sc.sliceDuration*c_mks*sc.beta0) * charge * sqrt(PIx2);
  } else {
    if (sc.uniform) {
      k0 = sc.c1 / sigma[2] * charge * sqrt(PI / 6.0);
    } else {
      k0 = sc.c1 / sigma[2] * charge * exp(-sqr(coord[4] - centroid[2]) / sqr(sigma[2]) / 2.0);
    }
  }
  if (sc.horizontal) {
    kx = k0 * sc.bunchData[iBunch].dmux / eptr->twiss->betax; /* From dmux to KL */
    if (sc.sliceDuration>0)
      kx *= linearSliceScale(sc.bunchData[iBunch].rawSigma, sigma, 0);
    coord[1] += kx * (coord[0] - centroid[0]);
  }
  if (sc.vertical) {
    ky = k0 * sc.bunchData[iBunch].dmuy / eptr->twiss->betay; /* From dmuy to KL */
    if (sc.sliceDuration>0)
      ky *= linearSliceScale(sc.bunchData[iBunch].rawSigma, sigma, 1);
    coord[3] += ky * (coord[2] - centroid[1]);
  }
}

int nonlinearSCKick(double *coord, ELEMENT_LIST *eptr, double *centroid, double *sigma, double *kick, double charge, long iBunch) {
  double k0, kx, ky;
  std::complex<double> wa, wb, w1, w2, w;
  long overflow;
  double x, y, z;

  x = coord[0] - centroid[0];
  y = coord[2] - centroid[1];
  z = coord[4] - centroid[2];

  if (sc.sliceDuration>0) {
    k0 = sc.c1/(sc.sliceDuration*c_mks*sc.beta0) * charge * PI;
  } else {
    if (sc.uniform) {
      k0 = sc.c1/sigma[2] * charge * PI / sqrt(12.0);
    } else {
      k0 = sc.c1/sigma[2] * charge * exp(-sqr(z / sigma[2]) / 2.0) * sqrt(PI / 2.0);
    }
  }

  // See V. Ziemann, SLAC-PUB-5582
  if (fabs(sigma[0]-sigma[1])/sigma[0]<1e-6) {
    // special case for round beams
    double sig = (sigma[0] + sigma[1])/2;
    double normalizedX = x / sig;
    double normalizedY = y / sig;
    double t = 0.5 * (normalizedX * normalizedX + normalizedY * normalizedY);
    double shape = t == 0 ? 1 : -expm1(-t) / t;
    k0 *= sqrt(2/PI) * shape;
    kx = sc.bunchData[iBunch].dmux / eptr->twiss->betax;
    ky = sc.bunchData[iBunch].dmuy / eptr->twiss->betay;
    kick[0] = k0 * kx * x;
    kick[1] = k0 * ky * y;
  } else {
    short swapXY = 0;
    double sigmaMajor = sigma[0], sigmaMinor = sigma[1];
    if (sigmaMajor<sigmaMinor) {
      double tmp;
      swapXY = 1;
      SWAP_DOUBLE(sigmaMajor, sigmaMinor);
      tmp = x;
      x = y;
      y = -tmp;
    }

    double ay = fabs(y); // This allows handling y<0 case without numerical issues. See Ziemann SLAC-PUB-5582
    double sd = sqrt(2.0*(sqr(sigmaMajor) - sqr(sigmaMinor)));
    w1 = std::complex<double>(x / sd, ay / sd);
    w2 = std::complex<double>(x / sd * sigmaMinor / sigmaMajor, ay / sd * sigmaMajor / sigmaMinor);
    
    wa = complexErf(w1, &overflow);
    if (overflow)
      return (0);
    wb = complexErf(w2, &overflow);
    if (overflow)
      return (0);

    double C3 = exp(-sqr(x) / (2 * sqr(sigmaMajor)) - sqr(y) / (2 * sqr(sigmaMinor)));
    w = wa - C3 * wb;

    if (swapXY) {
      kx = k0 * sc.bunchData[iBunch].dmux * sigma[0] * sqrt((sigma[0] + sigma[1]) / fabs(sigma[0] - sigma[1])) / eptr->twiss->betax;
      ky = k0 * sc.bunchData[iBunch].dmuy * sigma[1] * sqrt((sigma[0] + sigma[1]) / fabs(sigma[0] - sigma[1])) / eptr->twiss->betay;

      kick[0] = -kx * w.real() * (y>0 ? 1 : -1); /* note that y is really x */
      kick[1] =  ky * w.imag();
    } else {
      kx = k0 * sc.bunchData[iBunch].dmux * sigma[0] * sqrt((sigma[0] + sigma[1]) / fabs(sigma[0] - sigma[1])) / eptr->twiss->betax;
      ky = k0 * sc.bunchData[iBunch].dmuy * sigma[1] * sqrt((sigma[0] + sigma[1]) / fabs(sigma[0] - sigma[1])) / eptr->twiss->betay;

      kick[0] = kx * w.imag();
      kick[1] = ky * w.real() * (y>0 ? 1 : -1);
    }      
  }
  if (sc.sliceDuration>0) {
    /* rescale the whole-bunch strength from the unfiltered whole-bunch sizes to the sizes of this kick */
    kick[0] *= linearSliceScale(sc.bunchData[iBunch].rawSigma, sigma, 0);
    kick[1] *= linearSliceScale(sc.bunchData[iBunch].rawSigma, sigma, 1);
  }
  return (1);
}

void initializeSCMULT(ELEMENT_LIST *eptr, double **part0, int64_t np0, double Po, long i_pass, long idSlotsPerBunch) {
  long *pbin = NULL;       /* array to record which bin each particle is in */
  double *time0 = NULL;    /* array to record arrival time of each particle */
  double *time = NULL;     /* array to record arrival time of each particle, for working bucket */
  double **part = NULL;    /* particle buffer for working bucket */
  long *ibParticle = NULL; /* array to record which bucket each particle is in */
  int64_t **ipBucket = NULL;  /* array to record particle indices in part0 array for all particles in each bucket */
  int64_t *npBucket = NULL;   /* array to record how many particles are in each bucket */
  /* long ib, nb = 0, n_binned = 0; */
  long iBucket, nBuckets;
  int64_t max_np = 0, ip, np;

  if (!eptr->twiss)
    bombElegant((char *)"Twiss parameters must be calculated before SC tracking.", NULL);

  sc.beta0 = Po / sqrt(sqr(Po) + 1.0);
#ifdef DEBUG
  printf("initializeSCMULT 1, np=%" PRId64 "\n", np0);
  fflush(stdout);
#endif

#ifdef HAVE_GPU
  if (SCMULT_DEVICE_SUMS && (isSlave || !distributedBeam) &&
      (sc.nBunches == 0 || sc.nBunches == 1) &&
      gpu_scmult_can_initialize_on_gpu(np0)) {
    long gpuBuckets = 0;
    if (gpu_scmult_count_bunches(np0, idSlotsPerBunch, &gpuBuckets) &&
        gpuBuckets == 1) {
      if (sc.nBunches == 0) {
        sc.nBunches = 1;
        sc.bunchData = (BUNCH_DATA *)calloc(1, sizeof(BUNCH_DATA));
        if (!sc.bunchData)
          bombElegant("Unable to allocate bucket data for SCMULT.", NULL);
      }
      if (gpu_scmult_compute_centroid_sigma(np0, Po,
                                            sc.bunchData[0].center,
                                            sc.bunchData[0].sigma)) {
        sc.bunchData[0].dmux = sc.bunchData[0].dmuy = 0.0;
        sc.c0 = fabs(sqrt(2.0 / PI) * particleRadius / particleCharge);
        sc.c1 = sc.c0 / sqr(Po) / sqrt(sqr(Po) + 1.0);
        sc.length = 0.0;
        return;
      }
    }
  }
  /* the CPU code below only reads the particles */
  part0 = scmultHostParticles(part0, np0, idSlotsPerBunch, "initializeSCMULT fallback");
#endif

  if (isSlave || !distributedBeam) {
#ifdef DEBUG
    printf("indexing bucket assignments\n");
    fflush(stdout);
#endif
    index_bunch_assignments(part0, np0, idSlotsPerBunch, Po, &time0, &ibParticle, &ipBucket, &npBucket, &nBuckets, -1);
#ifdef DEBUG
    printf("%ld bunches found\n", nBuckets);
    fflush(stdout);
#endif
  
    if (sc.nBunches!=0 && sc.nBunches!=nBuckets)
      bombElegantVA((char*)"Change in number of bunches from %ld to %ld seen in SCMULT. Not supported.\n",
		    sc.nBunches, nBuckets);
    if (sc.nBunches==0) {
      sc.nBunches = nBuckets;
      sc.bunchData = (BUNCH_DATA*)calloc(nBuckets, sizeof(BUNCH_DATA));
    }

    for (iBucket = 0; iBucket < nBuckets; iBucket++) {
#ifdef DEBUG
      printf("Working on bucket %ld\n", iBucket);
      fflush(stdout);
#endif
      if (nBuckets == 1) {
        time = time0;
        part = part0;
        np = np0;
        pbin = (long*)trealloc(pbin, sizeof(*pbin) * (max_np = np));
      } else {
#if USE_MPI
        /* With a distributed beam a worker with none of this bucket's particles does not skip it: it makes
         * the same collective calls below with np=0, so each bucket's statistics come from all of its
         * particles on all workers.  A bucket empty on all workers is skipped by all of them alike. */
        if (isSlave && distributedBeam) {
          int64_t npBucketTotal;
          np = npBucket ? npBucket[iBucket] : 0;
          MPI_Allreduce(&np, &npBucketTotal, 1, MPI_INT64_T, MPI_SUM, workers);
          if (npBucketTotal == 0)
            continue;
        } else
#endif
        if ((np = npBucket[iBucket]) == 0)
          continue;
#ifdef DEBUG
        printf("SCMULT: copying data to work array, iBucket=%ld, np=%" PRId64 "\n", iBucket, np);
        fflush(stdout);
#endif
        if (np > max_np) {
          if (part)
            free_czarray_2d((void **)part, max_np, totalPropertiesPerParticle);
          part = (double **)czarray_2d(sizeof(double), np, totalPropertiesPerParticle);
          time = (double *)trealloc(time, sizeof(*time) * np);
          pbin = (long *)trealloc(pbin, sizeof(*pbin) * np);
          max_np = np;
        }
        for (ip=0; ip < np; ip++) {
          time[ip] = time0[ipBucket[iBucket][ip]];
          memcpy(part[ip], part0[ipBucket[iBucket][ip]], sizeof(double) * totalPropertiesPerParticle);
        }
      }
      
#if USE_MPI
      for (int j=0; j<3; j++)
	sc.bunchData[iBucket].sigma[j] = computeRmsCoordinate(part, 2*j, np, &(sc.bunchData[iBucket].center[j]), NULL);
#else
      for (int j=0; j<3; j++)
	sc.bunchData[iBucket].sigma[j] = computeRmsCoordinate(part, 2*j, np, &(sc.bunchData[iBucket].center[j]), NULL);
#endif
      sc.bunchData[iBucket].dmux = sc.bunchData[iBucket].dmuy = 0.0;
    }
  }

#if USE_MPI
  if (distributedBeam)
    MPI_Barrier(MPI_COMM_WORLD);
#endif

  if (pbin)
    free(pbin);
  if (time && time!=time0)
    free(time);
  if (part && part!=part0)
    free_czarray_2d((void **)part, max_np, totalPropertiesPerParticle);
  if (isSlave || !distributedBeam)
    free_bunch_index_memory(time0, ibParticle, ipBucket, npBucket, nBuckets);
  
#ifdef DEBUG
  printf("initializeSCMULT 2\n");
  fflush(stdout);
#endif

  sc.c0 = fabs(sqrt(2.0 / PI) * particleRadius / particleCharge);
  sc.c1 = sc.c0 / sqr(Po) / sqrt(sqr(Po) + 1.0);

  sc.length = 0.0;

#ifdef DEBUG
  printf("initializeSCMULT 3\n");
  fflush(stdout);
#endif
}

void accumulateSCMULT(double **part0, int64_t np0, double Po, ELEMENT_LIST *eptr, long idSlotsPerBunch) {
  long *pbin = NULL;       /* array to record which bin each particle is in */
  double *time0 = NULL;    /* array to record arrival time of each particle */
  double *time = NULL;     /* array to record arrival time of each particle, for working bucket */
  double **part = NULL;    /* particle buffer for working bucket */
  long *ibParticle = NULL; /* array to record which bucket each particle is in */
  int64_t **ipBucket = NULL;  /* array to record particle indices in part0 array for all particles in each bucket */
  int64_t *npBucket = NULL;   /* array to record how many particles are in each bucket */
  /* long ib, nb = 0, n_binned = 0; */
  long iBucket, nBuckets;
  int64_t max_np = 0, ip, np;
  TWISS *twiss0, *twissEntrance;
  double dmux, dmuy, temp;
  double length;

  /* entrance Twiss parameters: those at the exit of the predecessor or, for the first element of the
   * beamline, the starting values of the beamline (NULL if not available) */
  if (eptr->pred)
    twissEntrance = eptr->pred->twiss;
  else
    twissEntrance = sc.haveStartTwiss ? &sc.startTwiss : NULL;
  twiss0 = twissEntrance;

#ifdef DEBUG
  printf("accumulateSCMULT 1, np=%" PRId64 "\n", np0);
  fflush(stdout);
#endif

#ifdef HAVE_GPU
  if (SCMULT_DEVICE_SUMS && (isSlave || !distributedBeam) && sc.nBunches == 1 && sc.bunchData &&
      eptr && eptr->twiss && twiss0 &&
      gpu_scmult_can_skip_cpu(np0, idSlotsPerBunch)) {
    temp = sc.bunchData[0].sigma[0] + sc.bunchData[0].sigma[1];
    dmux = twiss0->betax / sc.bunchData[0].sigma[0] / temp;
    dmuy = twiss0->betay / sc.bunchData[0].sigma[1] / temp;
    if (gpu_scmult_compute_centroid_sigma(np0, Po,
                                          sc.bunchData[0].center,
                                          sc.bunchData[0].sigma)) {
      twiss0 = eptr->twiss;
      temp = sc.bunchData[0].sigma[0] + sc.bunchData[0].sigma[1];
      dmux += twiss0->betax / sc.bunchData[0].sigma[0] / temp;
      dmuy += twiss0->betay / sc.bunchData[0].sigma[1] / temp;
      length = ((DRIFT *)eptr->p_elem)->length;
      sc.bunchData[0].dmux += dmux * length / 2.0;
      sc.bunchData[0].dmuy += dmuy * length / 2.0;
      return;
    }
  }
  part0 = scmultHostParticles(part0, np0, idSlotsPerBunch, "accumulateSCMULT fallback");
#endif

  if (isSlave || !distributedBeam) {
#ifdef DEBUG
    printf("indexing bucket assignments\n");
    fflush(stdout);
#endif
    index_bunch_assignments(part0, np0, idSlotsPerBunch, Po, &time0, &ibParticle, &ipBucket, &npBucket, &nBuckets, -1);
#ifdef DEBUG
    printf("%ld bunches found\n", nBuckets);
    fflush(stdout);
#endif
    
    if (sc.nBunches!=0 && sc.nBunches!=nBuckets)
      bombElegantVA((char*)"Change in number of bunches from %ld to %ld seen in SCMULT. Not supported.\n",
		    sc.nBunches, nBuckets);
    if (!sc.bunchData)
      bombElegant("Bucket data not allocated for SCMULT (1). This is a bug!", NULL);
    
    for (iBucket = 0; iBucket < nBuckets; iBucket++) {
      if (nBuckets == 1) {
        time = time0;
        part = part0;
        np = np0;
        pbin = (long*)trealloc(pbin, sizeof(*pbin) * (max_np = np));
      } else {
#if USE_MPI
        /* With a distributed beam a worker with none of this bucket's particles does not skip it: it makes
         * the same collective calls below with np=0, so each bucket's statistics come from all of its
         * particles on all workers.  A bucket empty on all workers is skipped by all of them alike. */
        if (isSlave && distributedBeam) {
          int64_t npBucketTotal;
          np = npBucket ? npBucket[iBucket] : 0;
          MPI_Allreduce(&np, &npBucketTotal, 1, MPI_INT64_T, MPI_SUM, workers);
          if (npBucketTotal == 0)
            continue;
        } else
#endif
        if ((np = npBucket[iBucket]) == 0)
          continue;
#ifdef DEBUG
        printf("SCMULT: copying data to work array, iBucket=%ld, np=%" PRId64 "\n", iBucket, np);
        fflush(stdout);
#endif
        if (np > max_np) {
          if (part)
            free_czarray_2d((void **)part, max_np, totalPropertiesPerParticle);
          part = (double **)czarray_2d(sizeof(double), np, totalPropertiesPerParticle);
          time = (double *)trealloc(time, sizeof(*time) * np);
          pbin = (long *)trealloc(pbin, sizeof(*pbin) * np);
          max_np = np;
        }
        for (ip=0; ip < np; ip++) {
          time[ip] = time0[ipBucket[iBucket][ip]];
          memcpy(part[ip], part0[ipBucket[iBucket][ip]], sizeof(double) * totalPropertiesPerParticle);
        }
      }

      /* entrance Twiss parameters for every bucket (twiss0 is set to the exit values below) */
      if (!twissEntrance || !eptr->twiss)
        bombElegantVA((char*)"Twiss parameters are not available at the entrance or exit of %s#%ld for SCMULT. Twiss parameters must be calculated for every element tracked with space charge.\n",
                      eptr->name, eptr->occurence);
      twiss0 = twissEntrance;
      temp = sc.bunchData[iBucket].sigma[0] + sc.bunchData[iBucket].sigma[1];
      dmux = twiss0->betax / sc.bunchData[iBucket].sigma[0] / temp;
      dmuy = twiss0->betay / sc.bunchData[iBucket].sigma[1] / temp;
      
      
#if USE_MPI
      for (int j=0; j<3; j++)
	sc.bunchData[iBucket].sigma[j] = computeRmsCoordinate(part, 2*j, np, &(sc.bunchData[iBucket].center[j]), NULL);
#else
      for (int j=0; j<3; j++)
	sc.bunchData[iBucket].sigma[j] = computeRmsCoordinate(part, 2*j, np, &(sc.bunchData[iBucket].center[j]), NULL);
#endif
      twiss0 = eptr->twiss;
      temp = sc.bunchData[iBucket].sigma[0] + sc.bunchData[iBucket].sigma[1];
      dmux += twiss0->betax / sc.bunchData[iBucket].sigma[0] / temp;
      dmuy += twiss0->betay / sc.bunchData[iBucket].sigma[1] / temp;
      
      length = ((DRIFT *)eptr->p_elem)->length;
      sc.bunchData[iBucket].dmux += dmux * length / 2.0;
      sc.bunchData[iBucket].dmuy += dmuy * length / 2.0;
    }
  }
#if USE_MPI
  if (distributedBeam)
    MPI_Barrier(MPI_COMM_WORLD);
#endif

  if (pbin)
    free(pbin);
  if (time && time!=time0)
    free(time);
  if (part && part!=part0)
    free_czarray_2d((void **)part, max_np, totalPropertiesPerParticle);
  if (isSlave || !distributedBeam)
    free_bunch_index_memory(time0, ibParticle, ipBucket, npBucket, nBuckets);
}

double computeRmsCoordinate(double **coord, long i1, int64_t np, double *meanReturn, long *countReturn)
/* Confusingly, this routine works fine in parallel, provided all processors except the master participate */
{
  double vrms = 0.0, xc = 0.0;
  int64_t i;
#if USE_MPI
  double xc_sum = 0.0, vrms_sum = 0.0;
  int64_t np_total;
#endif

  if (!USE_MPI || !distributedBeam) {
    if (!np)
      return (0.0);
  }
#if USE_MPI
  else {
    if (isMaster)
      np = 0;
    MPI_Allreduce(&np, &np_total, 1, MPI_INT64_T, MPI_SUM, workers);
    if (!np_total)
      return (0.0);
  }
#endif

  /* compute centroids */
  for (i = xc = 0; i < np; i++) {
    xc += coord[i][i1];
  }
  /* Compute the sum of xc across all the processors */
  if (!USE_MPI || !distributedBeam)
    xc /= np;
#if USE_MPI
  else {
    MPI_Allreduce(&xc, &xc_sum, 1, MPI_DOUBLE, MPI_SUM, workers);
    xc = xc_sum / np_total;
  }
#endif
  for (i = vrms = 0; i < np; i++) {
    vrms += sqr(coord[i][i1] - xc);
  }
  if (!USE_MPI || !distributedBeam)
    vrms /= np;
#if USE_MPI
  else {
    MPI_Allreduce(&vrms, &vrms_sum, 1, MPI_DOUBLE, MPI_SUM, workers);
    vrms = vrms_sum / np_total;
  }
#endif
  if (meanReturn)
    *meanReturn = xc;
#if USE_MPI
  if (countReturn)
    *countReturn = np_total;
#else
  if (countReturn)
    *countReturn = np;
#endif

  return (sqrt(vrms));
}

#if USE_MPI
/* We have this new function as we need treat the parallel and serial element separately */
double computeRmsCoordinate_p(double **coord, long i1, int64_t np, double *centroid, int64_t *npTotal, unsigned long classFlags) {
  double vrms = 0.0, xc = 0.0;
  int64_t np_total;
  int64_t i;

  if (centroid)
    *centroid = 0;
  if (npTotal)
    *npTotal = 0;

  if (classFlags & UNIPROCESSOR) { /* serial element, only master works */
    MPI_Bcast(&np, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    if (npTotal)
      *npTotal = np;
    if (!np)
      return (0.0);

    /* compute centroids */
    if (isMaster) {
      for (i = xc = 0; i < np; i++) {
        xc += coord[i][i1];
      }
      xc /= np;
    }
    if (centroid)
      *centroid = xc;
    /* Broadcast the xc from master to all the slaves */
    MPI_Bcast(&xc, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (isMaster) {
      for (i = vrms = 0; i < np; i++) {
        vrms += sqr(coord[i][i1] - xc);
      }
      vrms /= np;
    }
    /* Broadcast the vrms from master to all the slaves */
    MPI_Bcast(&vrms, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  } else { /* parallel element, only slaves works */
    double xc_sum = 0.0, vrms_sum = 0.0;

    if (isMaster)
      np = 0;
    MPI_Allreduce(&np, &np_total, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (npTotal)
      *npTotal = np_total;

    /* compute centroids */
    if (isSlave) {
      for (i = xc = 0; i < np; i++) {
        xc += coord[i][i1];
      }
    }
    /* Compute the sum of xc across all the processors */
    MPI_Allreduce(&xc, &xc_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    xc = xc_sum / np_total;
    if (centroid)
      *centroid = xc;

    if (isSlave) {
      for (i = vrms = 0; i < np; i++) {
        vrms += sqr(coord[i][i1] - xc);
      }
    }
    /* Compute the sum of vrms across all the processors */
    MPI_Allreduce(&vrms, &vrms_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    vrms = vrms_sum / np_total;
  }
  return sqrt(vrms);
}
#endif
