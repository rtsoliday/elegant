/*************************************************************************\
* Copyright (c) 2006 The University of Chicago, as Operator of Argonne
* National Laboratory.
* Copyright (c) 2006 The Regents of the University of California, as
* Operator of Los Alamos National Laboratory.
* This file is distributed subject to a Software License Agreement found
* in the file LICENSE that is included with this distribution. 
\*************************************************************************/

/* file: momentumAperture.c
 * purpose: Do tracking to find momentum aperture starting from the end of each element.
 * Ref: M. Belgrounne et al. PAC203, 896.
 *
 * Michael Borland, 2006
 */

#include "mdb.h"
#include "track.h"
#include "momentumAperture.h"
#if defined(HAVE_GPU)
#  include "gpu_base.h"
#  include "gpu_search.h"
#  include "gpu_tune.h"
#endif

static SDDS_DATASET SDDSma;
static double momentumOffsetValue = 0;
static long fireOnPass = 1;
static double **turnByTurnCoord = NULL;
static long turnsStored = 0;
#if USE_MPI
static long ideltaCutover;
#endif

#include "fftpackC.h"
long determineTunesFromTrackingData(double *tune, double **turnByTurnCoord, long turns, double delta);
long multiparticleLocalMomentumAcceptance(RUN *run, VARY *control, ERRORVAL *errcon, LINE_LIST *beamline, double *startingCoord);

#define MOMENTUM_APERTURE_TRACKING_FLAGS LOSS_COORDINATES_NEEDED

#if defined(HAVE_GPU)
typedef struct BATCHED_MOMENTUM_TASK {
  ELEMENT_LIST *element;
  long elementIndex;
  long side;
  long row;
  long slot;
  long firstCandidate;
  long candidates;
  long done;
  double interval;
  double start;
  double deltaLost;
  long noSurvivor;
  long noLoss;
} BATCHED_MOMENTUM_TASK;

static ELEMENT_LIST **batchedMomentumTargetElement = NULL;
static long batchedMomentumTargets = 0;
static const long *batchedMomentumTargetById = NULL;
static const double *batchedMomentumDeltaById = NULL;
static double *batchedMomentumHistory = NULL;
static double *batchedMomentumHistoryCount = NULL;
static long batchedMomentumParticles = 0;
static long batchedMomentumTurns = 0;

static long momentumBoundaryVerificationRequested(void) {
  const char *value = getenv("ELEGANT_GPU_MOMENTUM_BOUNDARY_VERIFY");

  return value && (!strcmp(value, "1") || !strcmp(value, "yes") ||
                   !strcmp(value, "true") || !strcmp(value, "on") ||
                   !strcmp(value, "YES") || !strcmp(value, "TRUE") ||
                   !strcmp(value, "ON"));
}

static long batchedMomentumTargetToken(ELEMENT_LIST *eptr) {
  long target;
  for (target = 0; target < batchedMomentumTargets; target++)
    if (batchedMomentumTargetElement[target] == eptr)
      return target;
  return -1;
}

static void momentumOffsetFunctionBatched(
  double **coord, int64_t np, long pass, long i_elem, long n_elem,
  ELEMENT_LIST *eptr, double *pCentral) {
  MALIGN mal;
  long id, target, turn;
  int64_t ip;
  (void)i_elem;
  (void)n_elem;

  target = batchedMomentumTargetToken(eptr);
  if (target < 0)
    return;
  turn = pass - fireOnPass;
  memset(&mal, 0, sizeof(mal));
  mal.dx = x_initial;
  mal.dy = y_initial;
  mal.startPID = mal.endPID = -1;
  for (ip = 0; ip < np; ip++) {
    id = (long)coord[ip][particleIDIndex] - 1;
    if (id < 0 || id >= batchedMomentumParticles ||
        batchedMomentumTargetById[id] != target)
      continue;
    if (pass == fireOnPass) {
      mal.dp = batchedMomentumDeltaById[id];
      offset_beam(coord + ip, 1, &mal, *pCentral);
    }
    if (batchedMomentumHistory && batchedMomentumHistoryCount &&
        turn >= 0 && turn < batchedMomentumTurns) {
      double *history = batchedMomentumHistory +
                        (size_t)id * 5 * batchedMomentumTurns;
      history[0 * batchedMomentumTurns + turn] = coord[ip][0];
      history[1 * batchedMomentumTurns + turn] = coord[ip][1];
      history[2 * batchedMomentumTurns + turn] = coord[ip][2];
      history[3 * batchedMomentumTurns + turn] = coord[ip][3];
      history[4 * batchedMomentumTurns + turn] = coord[ip][5];
      batchedMomentumHistoryCount[id] = turn + 1;
    }
  }
}

static long momentumOffsetFunctionBatchedGpu(
  int64_t np, long pass, long i_elem, long n_elem,
  ELEMENT_LIST *eptr, double *pCentral) {
  long target;
  (void)i_elem;
  (void)n_elem;

  target = batchedMomentumTargetToken(eptr);
  if (target < 0)
    return 1;
  return gpu_apply_batched_momentum_search(np, pass, target,
                                           x_initial, y_initial,
                                           *pCentral);
}

static void clearBatchedMomentumCallbackState(void) {
  batchedMomentumTargetElement = NULL;
  batchedMomentumTargets = 0;
  batchedMomentumTargetById = NULL;
  batchedMomentumDeltaById = NULL;
  batchedMomentumHistory = NULL;
  batchedMomentumHistoryCount = NULL;
  batchedMomentumParticles = 0;
  batchedMomentumTurns = 0;
}
#endif

static void momentumOffsetFunction(double **coord, int64_t np, long pass, double *pCentral) {
  MALIGN mal;

  if (pass == fireOnPass) {
    memset(&mal, 0, sizeof(mal));
    mal.dx = x_initial;
    mal.dy = y_initial;
    mal.dp = momentumOffsetValue;
    mal.startPID = mal.endPID = -1;
    offset_beam(coord, np, &mal, *pCentral);
    turnsStored = 0;
  }
  if (turnByTurnCoord) {
    /* N.B.: the arrays are ordered differently than normal, e.g.,
     * turnByTurnCoord[0] is the data for x, not particle/turn 0
     */
    turnByTurnCoord[0][turnsStored] = coord[0][0];
    turnByTurnCoord[1][turnsStored] = coord[0][1];
    turnByTurnCoord[2][turnsStored] = coord[0][2];
    turnByTurnCoord[3][turnsStored] = coord[0][3];
    turnByTurnCoord[4][turnsStored] = coord[0][5];
    turnsStored++;
  }
}

static long nElements;
static ELEMENT_LIST **elementArray = NULL;

#if defined(HAVE_GPU)
/* The batched searches' jobs.  Serial elegant searches every element of elementArray on both sides.
 * gpu-Pelegant's batched searches take the jobs doMomentumApertureSearch()'s loop gives a rank, from
 * momentumJobsOfThisRank(): elementArray is then that rank's elements, and momentumJobSides the sides
 * it searches of each (bit 0 negative, bit 1 positive).  momentumAllSides is the search's size for the
 * thresholds, 2 * nElem, as in serial, so that every rank batches what gpu-elegant batches. */
static const unsigned char *momentumJobSides = NULL;
static long momentumAllSides = 0;

static long momentumJobIsMine(long ie, long side) {
  return !momentumJobSides || ((momentumJobSides[ie] >> side) & 1);
}

/* This rank's jobs for the batched searches: task sides and output rows */
static void momentumJobsMine(long nElem, long *sides, long *rows) {
  long ie, side;

  *sides = *rows = 0;
  for (ie = 0; ie < nElem; ie++)
    for (side = 0; side < 2; side++)
      if (momentumJobIsMine(ie, side)) {
        (*sides)++;
        if (output_mode == 1 || side == 0)
          (*rows)++;
      }
}
#endif

#if defined(HAVE_GPU) && USE_MPI
/* The elements doMomentumApertureSearch()'s loop searches on this rank, in its order, with the sides it
 * searches of each.  With output_mode=0 the elements are dealt out and a rank's own elements count
 * toward process_elements, so each rank takes up to process_elements of its own (CPU Pelegant searches
 * up to n_processors times as many elements as elegant: see elegant-CPU-bugs-and-fixes.md); with
 * output_mode=1 the element sides are dealt out and every element counts. */
static long momentumJobsOfThisRank(ELEMENT_LIST *elem0, ELEMENT_LIST ***element, unsigned char **sides) {
  ELEMENT_LIST *elem;
  long processElements = process_elements, jobCounter = -1, n = 0, side;
  unsigned char mask;

  *element = NULL;
  *sides = NULL;
  for (elem = elem0; elem && processElements > 0; elem = elem->succ) {
    if ((include_name_pattern && !wild_match(elem->name, include_name_pattern)) ||
        (include_type_pattern && !wild_match(entity_name[elem->type], include_type_pattern)))
      continue;
    if (elem->end_pos > s_end)
      break;
    mask = 0;
    if (output_mode == 0) {
      jobCounter++;
      if (myid != jobCounter % n_processors)
        continue;
      mask = 3;
    } else
      for (side = 0; side < 2; side++) {
        jobCounter++;
        if (myid == jobCounter % n_processors)
          mask |= 1 << side;
      }
    if (mask) {
      *element = SDDS_Realloc(*element, sizeof(**element) * (n + 1));
      *sides = SDDS_Realloc(*sides, sizeof(**sides) * (n + 1));
      (*element)[n] = elem;
      (*sides)[n++] = mask;
    }
    processElements--;
  }
  return n;
}
#endif

#if defined(HAVE_GPU)
static long doMomentumApertureSearchBatched(
  RUN *run, VARY *control, LINE_LIST *beamline, double *startingCoord,
  ELEMENT_LIST *elem0, long nElem,
  int32_t **lostOnPass, short **loserFound, short **survivorFound,
  double **deltaSurvived, double **xTuneSurvived,
  double **yTuneSurvived, double **xLost, double **yLost,
  double **deltaWhenLost, double **sLost,
  double *sStart, char **ElementName, char **ElementType,
  int32_t *ElementOccurence, short *direction) {
  BATCHED_MOMENTUM_TASK *task;
  double **coord = NULL, **resultCoord = NULL;
  double *candidateDelta = NULL, *history = NULL, *historyCount = NULL;
  long *candidateTarget = NULL;
  unsigned char *seen = NULL, *candidateSurvived = NULL;
  ELEMENT_LIST **targetElement = NULL;
  long tasks, itask, ie, side, split, total, id, ip, nLeft;
  long initialParticles = 0, outputRow, maxInitialPerTask = 0, mySides, myRows, nextRow;
  long suppressed, mismatch = 0;
  double pCentral, start, limit, interval, delta;

  /* The independent search takes what it can.  Searches with too few lanes for
   * it are faster on the scalar search than here, where every candidate of a
   * split is tracked for every turn. */
  if (!fiducialize || forbid_resonance_crossing || allow_watch_file_output ||
      output_mode > 1 || nElem <= 0 || split_step_divisor <= 0)
    return -1;
  /* the thresholds take the whole search, as in serial; a rank with no job leaves it to the CPU's loop,
   * which has nothing to do there either */
  momentumJobsMine(nElem, &mySides, &myRows);
  if (!mySides || !gpu_batched_search_tracking_enabled(momentumAllSides) ||
      !gpu_batched_search_beamline_supported(beamline))
    return -1;
  for (side = 0; side < 2; side++) {
    long count = 0;
    interval = side == 0 ? -delta_step_size : delta_step_size;
    for (delta = side == 0 ? delta_negative_start : delta_positive_start;
         fabs(delta) <= fabs(side == 0 ? delta_negative_limit :
                                             delta_positive_limit);
         delta += interval)
      count++;
    if (count > maxInitialPerTask)
      maxInitialPerTask = count;
  }
  initialParticles = momentumAllSides * maxInitialPerTask;
  if (!gpu_batched_search_tracking_enabled(initialParticles))
    return -1;

  tasks = mySides;
  task = (BATCHED_MOMENTUM_TASK *)calloc((size_t)tasks, sizeof(*task));
  targetElement = (ELEMENT_LIST **)calloc((size_t)nElem,
                                           sizeof(*targetElement));
  if (!task || !targetElement)
    bombElegant("memory allocation failure (batched momentum tasks)", NULL);
  for (ie = itask = nextRow = 0; ie < nElem; ie++) {
    ELEMENT_LIST *element = elementArray[ie];
    targetElement[ie] = element->succ ? element->succ : elem0;
    for (side = 0; side < 2; side++) {
      if (!momentumJobIsMine(ie, side))
        continue;
      task[itask].element = element;
      task[itask].elementIndex = ie;
      task[itask].side = side;
      /* output_mode=0: an element's two sides share its row */
      task[itask].row = output_mode == 0 ? nextRow : nextRow++;
      task[itask].slot = output_mode == 0 ? side : 0;
      task[itask].interval = side == 0 ? -delta_step_size : delta_step_size;
      task[itask].deltaLost = (side == 0 ? -1 : 1) * DBL_MAX / 2;
      if (output_mode == 1)
        direction[task[itask].row] = side == 0 ? -1 : 1;
      ElementName[task[itask].row] = element->name;
      ElementType[task[itask].row] = entity_name[element->type];
      ElementOccurence[task[itask].row] = element->occurence;
      sStart[task[itask].row] = element->end_pos;
      lostOnPass[task[itask].slot][task[itask].row] = -1;
      itask++;
    }
    if (output_mode == 0 && momentumJobIsMine(ie, 0))
      nextRow++;
  }
  outputRow = myRows - 1;

  if (verbosity > 0) {
    printf("Batched momentum aperture search: %ld locations, %ld task sides\n",
           nElem, tasks);
    fflush(stdout);
  }

  for (split = 0; split <= splits; split++) {
    total = 0;
    for (itask = 0; itask < tasks; itask++) {
      long count = 0;
      if (task[itask].done) {
        task[itask].firstCandidate = total;
        task[itask].candidates = 0;
        continue;
      }
      side = task[itask].side;
      if (split == 0) {
        start = side == 0 ? delta_negative_start : delta_positive_start;
        limit = side == 0 ? delta_negative_limit : delta_positive_limit;
      } else {
        interval = task[itask].interval / split_step_divisor;
        start = deltaSurvived[task[itask].slot][task[itask].row] -
                steps_back * task[itask].interval + interval;
        limit = task[itask].deltaLost;
        task[itask].interval = interval;
        if ((start < 0 && side == 1) || (start > 0 && side == 0))
          start = 0;
      }
      interval = task[itask].interval;
      task[itask].start = start;
      for (delta = start; fabs(delta) <= fabs(limit); delta += interval)
        count++;
      task[itask].firstCandidate = total;
      task[itask].candidates = count;
      total += count;
    }
    if (!total)
      break;

    coord = (double **)czarray_2d(sizeof(**coord), total,
                                  totalPropertiesPerParticle);
    resultCoord = (double **)czarray_2d(sizeof(**resultCoord), total,
                                        totalPropertiesPerParticle);
    candidateDelta = (double *)malloc((size_t)total * sizeof(*candidateDelta));
    candidateTarget = (long *)malloc((size_t)total * sizeof(*candidateTarget));
    history = (double *)calloc((size_t)total * 5 * control->n_passes,
                               sizeof(*history));
    historyCount = (double *)calloc((size_t)total, sizeof(*historyCount));
    seen = (unsigned char *)calloc((size_t)total, sizeof(*seen));
    candidateSurvived = (unsigned char *)calloc((size_t)total,
                                                sizeof(*candidateSurvived));
    if (!coord || !resultCoord || !candidateDelta || !candidateTarget ||
        !history || !historyCount || !seen || !candidateSurvived)
      bombElegant("memory allocation failure (batched momentum candidates)",
                  NULL);

    for (itask = 0; itask < tasks; itask++) {
      if (!task[itask].candidates)
        continue;
      /* Step as the scalar search does, so each trial has its exact delta. */
      delta = task[itask].start;
      for (ip = 0; ip < task[itask].candidates; ip++) {
        id = task[itask].firstCandidate + ip;
        if (startingCoord)
          memcpy(coord[id], startingCoord, 6 * sizeof(**coord));
        else
          memset(coord[id], 0, 6 * sizeof(**coord));
        coord[id][particleIDIndex] = id + 1;
        candidateDelta[id] = delta;
        candidateTarget[id] = task[itask].elementIndex;
        delta += task[itask].interval;
      }
    }

    batchedMomentumTargetElement = targetElement;
    batchedMomentumTargets = nElem;
    batchedMomentumTargetById = candidateTarget;
    batchedMomentumDeltaById = candidateDelta;
    batchedMomentumHistory = history;
    batchedMomentumHistoryCount = historyCount;
    batchedMomentumParticles = total;
    batchedMomentumTurns = control->n_passes;
    gpu_configure_batched_momentum_search(candidateDelta, candidateTarget,
                                           total, control->n_passes,
                                           fireOnPass, history, historyCount);
    setTrackingOmniWedgeFunction(momentumOffsetFunctionBatched);
    setTrackingOmniWedgeGpuFunction(momentumOffsetFunctionBatchedGpu);
    pCentral = run->p_central;
    nLeft = do_tracking(
      NULL, coord, total, NULL, beamline, &pCentral,
      NULL, NULL, NULL, NULL, run, control->i_step,
      FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL + SILENT_RUNNING +
        INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS,
      control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
    setTrackingOmniWedgeGpuFunction(NULL);
    setTrackingOmniWedgeFunction(NULL);
    gpu_clear_batched_momentum_search();
    clearBatchedMomentumCallbackState();

    for (ip = 0; ip < total; ip++) {
      id = (long)coord[ip][particleIDIndex] - 1;
      if (id < 0 || id >= total || seen[id])
        bombElegant("invalid or duplicate search ID in batched momentum search",
                    NULL);
      seen[id] = 1;
      candidateSurvived[id] = ip < nLeft;
      memcpy(resultCoord[id], coord[ip],
             (size_t)totalPropertiesPerParticle * sizeof(**resultCoord));
    }
    for (id = 0; id < total; id++)
      if (!seen[id])
        bombElegant("missing search ID in batched momentum search", NULL);

    /* Candidate histories and output slots are disjoint by task.  NAFF keeps
     * its working state thread-local, so deterministic tune extraction can
     * run concurrently while the loss/survivor scan within each task remains
     * in its original order.  Restrict this to the soft-failure batched GPU
     * path so no worker can invoke the fatal error handler. */
#if defined(_OPENMP)
#  pragma omp parallel for num_threads(gpuGetOmpTrackingThreads()) schedule(static) if(gpuOmpTrackingRequested(total) && soft_failure) private(ip, id)
#endif
    for (itask = 0; itask < tasks; itask++) {
      long foundLoss = 0;
      double tune[2] = {-1, -1};
      double *turnCoord[5];
      if (!task[itask].candidates)
        continue;
      for (ip = 0; ip < task[itask].candidates; ip++) {
        id = task[itask].firstCandidate + ip;
        if (!candidateSurvived[id]) {
          lostOnPass[task[itask].slot][task[itask].row] =
            (long)resultCoord[id][lossPassIndex];
          xLost[task[itask].slot][task[itask].row] = resultCoord[id][0];
          yLost[task[itask].slot][task[itask].row] = resultCoord[id][2];
          sLost[task[itask].slot][task[itask].row] = resultCoord[id][4];
          deltaWhenLost[task[itask].slot][task[itask].row] =
            (resultCoord[id][5] - pCentral) / pCentral;
          loserFound[task[itask].slot][task[itask].row] = 1;
          task[itask].deltaLost = candidateDelta[id];
          foundLoss = 1;
          break;
        }
        tune[0] = tune[1] = -1;
        if ((long)historyCount[id] > 2) {
          long ic;
          for (ic = 0; ic < 5; ic++)
            turnCoord[ic] = history +
              ((size_t)id * 5 + ic) * control->n_passes;
          determineTunesFromTrackingData(tune, turnCoord,
                                         (long)historyCount[id],
                                         candidateDelta[id]);
        }
        deltaSurvived[task[itask].slot][task[itask].row] =
          candidateDelta[id];
        xTuneSurvived[task[itask].slot][task[itask].row] = tune[0];
        yTuneSurvived[task[itask].slot][task[itask].row] = tune[1];
        survivorFound[task[itask].slot][task[itask].row] = 1;
      }
      if (split == 0) {
        if (!survivorFound[task[itask].slot][task[itask].row]) {
          if (!soft_failure)
            bombElegant("no survivor found for initial batched momentum scan",
                        NULL);
          deltaSurvived[task[itask].slot][task[itask].row] = 0;
          survivorFound[task[itask].slot][task[itask].row] = 1;
          task[itask].done = 1;
          task[itask].noSurvivor = 1;
        }
        if (!foundLoss) {
          if (!soft_failure)
            bombElegant("no loss found for initial batched momentum scan",
                        NULL);
          loserFound[task[itask].slot][task[itask].row] = 1;
          task[itask].done = 1;
          task[itask].noLoss = 1;
        }
      }
    }

    free_czarray_2d((void **)coord, total, totalPropertiesPerParticle);
    free_czarray_2d((void **)resultCoord, total,
                    totalPropertiesPerParticle);
    free(candidateDelta);
    free(candidateTarget);
    free(history);
    free(historyCount);
    free(seen);
    free(candidateSurvived);
    coord = resultCoord = NULL;
    candidateDelta = history = historyCount = NULL;
    candidateTarget = NULL;
    seen = candidateSurvived = NULL;
  }

  if (verbosity > 0)
    for (ie = 0; ie < nElem; ie++)
      printf("Energy aperture for %s #%ld at s=%em is %e, %e\n",
             elementArray[ie]->name, elementArray[ie]->occurence,
             elementArray[ie]->end_pos,
             deltaSurvived[0][output_mode == 0 ? ie : 2 * ie],
             deltaSurvived[output_mode == 0 ? 1 : 0]
                           [output_mode == 0 ? ie : 2 * ie + 1]);

  /* Tune extraction is unusually sensitive to accumulated CPU/GPU phase
   * roundoff.  Confirm only the final surviving point for each independent
   * task with the CPU formulas.  This is O(tasks), compared with the
   * O(tasks*candidates) search that remains batched on the GPU, and it keeps
   * the long-standing momentum-aperture tune columns reproducible.  The first
   * loss is tracked again too: both must agree with the batch, and the loss
   * columns then take the CPU's values.  Otherwise the scalar search reruns. */
  suppressed = gpuGetTrackingSuppressed();
  gpuSetTrackingSuppressed(1);
  coord = (double **)czarray_2d(sizeof(**coord), 1,
                                totalPropertiesPerParticle);
  for (itask = 0; itask < tasks; itask++) {
    double tune[2] = {-1, -1};
    long row = task[itask].row;
    long slot = task[itask].slot;
    long code;
    if (!survivorFound[slot][row])
      continue;
    if (startingCoord)
      memcpy(coord[0], startingCoord, 6 * sizeof(**coord));
    else
      memset(coord[0], 0, 6 * sizeof(**coord));
    coord[0][particleIDIndex] = 1;
    momentumOffsetValue = deltaSurvived[slot][row];
    turnsStored = 0;
    setTrackingWedgeFunction(momentumOffsetFunction,
                             targetElement[task[itask].elementIndex]);
    pCentral = run->p_central;
    code = do_tracking(
      NULL, coord, 1, NULL, beamline, &pCentral,
      NULL, NULL, NULL, NULL, run, control->i_step,
      FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL + SILENT_RUNNING +
        INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS,
      control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
    setTrackingWedgeFunction(NULL, NULL);
    if (!code && !task[itask].noSurvivor) {
      mismatch = 1;
      break;
    }
    if (code && turnsStored > 2 &&
        determineTunesFromTrackingData(tune, turnByTurnCoord,
                                       turnsStored,
                                       deltaSurvived[slot][row])) {
      xTuneSurvived[slot][row] = tune[0];
      yTuneSurvived[slot][row] = tune[1];
    } else {
      xTuneSurvived[slot][row] = -1;
      yTuneSurvived[slot][row] = -1;
    }
    if (!loserFound[slot][row] || task[itask].noLoss)
      continue;
    if (startingCoord)
      memcpy(coord[0], startingCoord, 6 * sizeof(**coord));
    else
      memset(coord[0], 0, 6 * sizeof(**coord));
    coord[0][particleIDIndex] = 1;
    momentumOffsetValue = task[itask].deltaLost;
    turnsStored = 0;
    setTrackingWedgeFunction(momentumOffsetFunction,
                             targetElement[task[itask].elementIndex]);
    pCentral = run->p_central;
    code = do_tracking(
      NULL, coord, 1, NULL, beamline, &pCentral,
      NULL, NULL, NULL, NULL, run, control->i_step,
      FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL + SILENT_RUNNING +
        INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS,
      control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
    setTrackingWedgeFunction(NULL, NULL);
    if (code) {
      mismatch = 1;
      break;
    }
    lostOnPass[slot][row] = coord[0][lossPassIndex];
    xLost[slot][row] = coord[0][0];
    yLost[slot][row] = coord[0][2];
    sLost[slot][row] = coord[0][4];
    deltaWhenLost[slot][row] = (coord[0][5] - pCentral) / pCentral;
  }
  free_czarray_2d((void **)coord, 1, totalPropertiesPerParticle);
  coord = NULL;
  gpuSetTrackingSuppressed(suppressed);
  free(task);
  free(targetElement);
  if (mismatch) {
    fprintf(stderr, "elegant CUDA: batched momentum search disagreed with the CPU; rerunning the scalar search.\n");
    return -1;
  }
  return outputRow;
}
#endif

#if defined(HAVE_GPU)
#include "gpu/momentum_search.h"
#endif
/* The output_mode=2 grid search: Pelegant has its own, multiparticleLocalMomentumAcceptance() */
#if defined(HAVE_GPU) && !USE_MPI

static int64_t trackMomentumGridCandidatesOnCpu(
  RUN *run, VARY *control, LINE_LIST *beamline, double *startingCoord,
  MOMENTUM_REFERENCE *prepared, double preparedCentral,
  const double *candidateDelta, const long *candidateTarget,
  long particles, unsigned char *survivedById) {
  double **coord;
  unsigned char *seen;
  int64_t ip, nLeft;
  long id;
  double pCentral;

  coord = (double **)czarray_2d(sizeof(**coord), particles,
                                totalPropertiesPerParticle);
  seen = calloc((size_t)particles, sizeof(*seen));
  if (!coord || !seen)
    bombElegant("memory allocation failure for output_mode=2 CPU verification",
                NULL);
  for (ip = 0; ip < particles; ip++) {
    if (startingCoord)
      memcpy(coord[ip], startingCoord, 6 * sizeof(**coord));
    coord[ip][particleIDIndex] = ip + 1;
  }
  momentumReferenceRestore(prepared, beamline);
  batchedMomentumTargetElement = elementArray;
  batchedMomentumTargets = nElements;
  batchedMomentumTargetById = candidateTarget;
  batchedMomentumDeltaById = candidateDelta;
  batchedMomentumParticles = particles;
  batchedMomentumTurns = 0;
  setTrackingOmniWedgeGpuFunction(NULL);
  setTrackingOmniWedgeFunction(momentumOffsetFunctionBatched);
  gpu_momentum_search_batch_scope(1);
  gpu_batched_tune_tracking_set_cpu_only(1);
  pCentral = preparedCentral;
#if defined(_OPENMP)
#  pragma omp parallel if(gpuOmpTrackingEnabled(particles)) num_threads(gpuGetOmpTrackingThreads())
  {
#  pragma omp single
    {
#endif
  nLeft = do_tracking(NULL, coord, particles, NULL, beamline, &pCentral,
                      NULL, NULL, NULL, NULL, run, control->i_step,
                      FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL +
                        SILENT_RUNNING + INHIBIT_FILE_OUTPUT +
                        MOMENTUM_APERTURE_TRACKING_FLAGS,
                      control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
#if defined(_OPENMP)
    }
  }
#endif
  gpu_batched_tune_tracking_set_cpu_only(0);
  gpu_momentum_search_batch_scope(0);
  setTrackingOmniWedgeFunction(NULL);
  clearBatchedMomentumCallbackState();

  memset(survivedById, 0, (size_t)particles * sizeof(*survivedById));
  for (ip = 0; ip < particles; ip++) {
    id = (long)coord[ip][particleIDIndex] - 1;
    if (id < 0 || id >= particles || seen[id])
      bombElegant("invalid or duplicate particle ID in output_mode=2 CPU verification",
                  NULL);
    seen[id] = 1;
    survivedById[id] = ip < nLeft;
  }
  for (id = 0; id < particles; id++)
    if (!seen[id])
      bombElegant("missing particle ID in output_mode=2 CPU verification", NULL);
  free(seen);
  free_czarray_2d((void **)coord, particles, totalPropertiesPerParticle);
  return nLeft;
}

static double prepareMomentumGridCpuReference(
  RUN *run, VARY *control, LINE_LIST *beamline, double *startingCoord,
  MOMENTUM_REFERENCE *entry, MOMENTUM_REFERENCE *prepared) {
  double **coord;
  double pCentral = run->p_central;
  long code;

  momentumReferenceRestore(entry, beamline);
  delete_phase_references();
  reset_special_elements(beamline, RESET_INCLUDE_ALL & ~RESET_INCLUDE_RANDOM);
  coord = (double **)czarray_2d(sizeof(**coord), 1,
                                totalPropertiesPerParticle);
  if (startingCoord)
    memcpy(coord[0], startingCoord, 6 * sizeof(**coord));
  coord[0][particleIDIndex] = 1;
  gpuSetTrackingSuppressed(1);
  code = do_tracking(NULL, coord, 1, NULL, beamline, &pCentral,
                     NULL, NULL, NULL, NULL, run, control->i_step,
                     FIRST_BEAM_IS_FIDUCIAL + SILENT_RUNNING +
                       INHIBIT_FILE_OUTPUT +
                       MOMENTUM_APERTURE_TRACKING_FLAGS,
                     1, 0, NULL, NULL, NULL, NULL, NULL);
  gpuSetTrackingSuppressed(0);
  free_czarray_2d((void **)coord, 1, totalPropertiesPerParticle);
  if (!code)
    bombElegant("CPU verification fiducial particle lost in output_mode=2",
                NULL);
  momentumReferenceFree(prepared);
  momentumReferenceCapture(prepared, beamline);
  return pCentral;
}

static long doMomentumApertureGridSearch(
  RUN *run, VARY *control, LINE_LIST *beamline, double *startingCoord) {
  MOMENTUM_REFERENCE entry, prepared;
  GPU_BASE *gpu = getGpuBase();
  double **coord = NULL;
  double *candidateDelta = NULL;
  double *sStart = NULL, *deltaPositive = NULL, *deltaNegative = NULL;
  char **ElementName = NULL, **ElementType = NULL;
  int32_t *ElementOccurence = NULL;
  long *candidateTarget = NULL;
  long *candidateSide = NULL;
  unsigned char *seen = NULL, *candidateExpected = NULL;
  unsigned char *candidateSurvived = NULL, *correctionNeeded = NULL;
  unsigned long capacity, allocationCapacity;
  long idelta, ie, ip, id, side, batches = 0, code;
  long usedCuda = 0, usedCpuFallback = 0;
  long usedSingleParticleCpuFallback = 0;
  long verificationParticles = 0, correctedDirections = 0;
  long fullyGpuEligible;
  const char *gpuRestriction = NULL;
  int64_t nTotal, first, count, nLeft;
  double span, gridIntervals, roundedIntervals, roundingTolerance;
  double deltaStep, pCentral, preparedCentral;
  long nDelta, ideltaCutover;
  unsigned long fiducialFlagSave;

  span = (delta_positive_limit - delta_positive_start) +
         (delta_negative_start - delta_negative_limit);
  if (!isfinite(span) || span < 0 || delta_step_size <= 0)
    bombElegant("invalid momentum grid for output_mode=2", NULL);
  gridIntervals = span / delta_step_size;
  if (!isfinite(gridIntervals) || gridIntervals > LONG_MAX - 1)
    bombElegant("momentum grid is too large for output_mode=2", NULL);
  /* Decimal inputs that mathematically divide the requested span can land
   * just below an integer in binary floating point.  Snap only those
   * roundoff-sized cases so the requested endpoint is not dropped; retain
   * the historical truncation for genuinely fractional interval counts.
   * This correction is intentionally limited to non-MPI gpu-elegant. */
  roundedIntervals = floor(gridIntervals + 0.5);
  roundingTolerance = 16 * DBL_EPSILON * MAX(1.0, fabs(gridIntervals));
  if (fabs(gridIntervals - roundedIntervals) <= roundingTolerance)
    gridIntervals = roundedIntervals;
  nDelta = (long)gridIntervals + 1;
  if (nDelta < 2)
    bombElegant("output_mode=2 requires at least two momentum grid points", NULL);
  deltaStep = span / (nDelta - 1);
  if (!isfinite(deltaStep) || deltaStep <= 0)
    bombElegant("momentum grid step does not advance for output_mode=2", NULL);
  ideltaCutover = (long)((delta_negative_start - delta_negative_limit) /
                         deltaStep + 0.5);
  if (ideltaCutover < 0 || ideltaCutover > nDelta)
    bombElegant("invalid momentum grid cutover for output_mode=2", NULL);
  if (nElements > INT64_MAX / nDelta)
    bombElegant("particle count overflow for output_mode=2", NULL);
  nTotal = (int64_t)nElements * nDelta;
  if ((uint64_t)nElements > SIZE_MAX / sizeof(*sStart) ||
      (uint64_t)nElements > SIZE_MAX / sizeof(*deltaPositive) ||
      (uint64_t)nElements > SIZE_MAX / sizeof(*deltaNegative) ||
      (uint64_t)nElements > SIZE_MAX / sizeof(*ElementName) ||
      (uint64_t)nElements > SIZE_MAX / sizeof(*ElementType) ||
      (uint64_t)nElements > SIZE_MAX / sizeof(*ElementOccurence))
    bombElegant("element metadata allocation overflow for output_mode=2", NULL);
  capacity = gpu_momentum_ensemble_batch_capacity(totalPropertiesPerParticle);
  if (!capacity)
    bombElegant("invalid or unavailable batch capacity for output_mode=2", NULL);
  allocationCapacity = SIZE_MAX / sizeof(*coord);
  allocationCapacity = MIN(allocationCapacity,
                           SIZE_MAX / sizeof(*candidateDelta));
  allocationCapacity = MIN(allocationCapacity,
                           SIZE_MAX / sizeof(*candidateTarget));
  allocationCapacity = MIN(allocationCapacity, SIZE_MAX / sizeof(*seen));
  allocationCapacity = MIN(
    allocationCapacity,
    SIZE_MAX / sizeof(**coord) / (unsigned long)totalPropertiesPerParticle);
  if (capacity > allocationCapacity)
    capacity = allocationCapacity;
  if (!capacity)
    bombElegant("batch allocation overflow for output_mode=2", NULL);
  if ((uint64_t)capacity > (uint64_t)LONG_MAX)
    capacity = LONG_MAX;
  if ((int64_t)capacity > nTotal)
    capacity = (unsigned long)nTotal;

  sStart = tmalloc((size_t)nElements * sizeof(*sStart));
  deltaPositive = tmalloc((size_t)nElements * sizeof(*deltaPositive));
  deltaNegative = tmalloc((size_t)nElements * sizeof(*deltaNegative));
  ElementName = tmalloc((size_t)nElements * sizeof(*ElementName));
  ElementType = tmalloc((size_t)nElements * sizeof(*ElementType));
  ElementOccurence = tmalloc((size_t)nElements * sizeof(*ElementOccurence));
  for (ie = 0; ie < nElements; ie++) {
    sStart[ie] = elementArray[ie]->end_pos;
    ElementName[ie] = elementArray[ie]->name;
    ElementType[ie] = entity_name[elementArray[ie]->type];
    ElementOccurence[ie] = elementArray[ie]->occurence;
    deltaNegative[ie] = -DBL_MAX;
    deltaPositive[ie] = DBL_MAX;
  }

  fiducialFlagSave = beamline->fiducial_flag;
  beamline->fiducial_flag = 0;
  momentumReferenceCapture(&entry, beamline);
  coord = (double **)czarray_2d(sizeof(**coord), 1,
                                totalPropertiesPerParticle);
  if (startingCoord)
    memcpy(coord[0], startingCoord, 6 * sizeof(**coord));
  coord[0][particleIDIndex] = 1;
  delete_phase_references();
  reset_special_elements(beamline, RESET_INCLUDE_ALL & ~RESET_INCLUDE_RANDOM);
  pCentral = run->p_central;
  code = do_tracking(NULL, coord, 1, NULL, beamline, &pCentral,
                     NULL, NULL, NULL, NULL, run, control->i_step,
                     FIRST_BEAM_IS_FIDUCIAL + SILENT_RUNNING +
                       INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS,
                     1, 0, NULL, NULL, NULL, NULL, NULL);
  free_czarray_2d((void **)coord, 1, totalPropertiesPerParticle);
  coord = NULL;
  if (!code) {
    momentumReferenceRestore(&entry, beamline);
    momentumReferenceFree(&entry);
    beamline->fiducial_flag = fiducialFlagSave;
    bombElegant("fiducial particle lost in output_mode=2 search", NULL);
  }
  preparedCentral = pCentral;
  momentumReferenceCapture(&prepared, beamline);
  fireOnPass = control->n_passes == 1 ? 0 : 1;

  fullyGpuEligible = gpu_momentum_search_beamline_supported(
    beamline, &gpuRestriction);
  if (verbosity > 0) {
    printf("Batched output_mode=2 momentum aperture search: %ld locations, "
           "%ld momentum points, capacity=%lu\n",
           nElements, nDelta, capacity);
    fflush(stdout);
  }
  for (first = 0; first < nTotal; first += count) {
    long batchCpuOnly;

    count = nTotal - first;
    if (count > (int64_t)capacity)
      count = capacity;
    coord = (double **)czarray_2d(sizeof(**coord), (long)count,
                                  totalPropertiesPerParticle);
    candidateDelta = tmalloc((size_t)count * sizeof(*candidateDelta));
    candidateTarget = tmalloc((size_t)count * sizeof(*candidateTarget));
    seen = calloc((size_t)count, sizeof(*seen));
    if (!coord || !candidateDelta || !candidateTarget || !seen)
      bombElegant("memory allocation failure for output_mode=2 batch", NULL);
    for (ip = 0; ip < count; ip++) {
      int64_t logical = first + ip;
      ie = (long)(logical / nDelta);
      idelta = (long)(logical % nDelta);
      if (startingCoord)
        memcpy(coord[ip], startingCoord, 6 * sizeof(**coord));
      coord[ip][particleIDIndex] = ip + 1;
      candidateTarget[ip] = ie;
      candidateDelta[ip] = idelta < ideltaCutover ?
        delta_negative_limit + idelta * deltaStep :
        delta_positive_start + (idelta - ideltaCutover) * deltaStep;
    }

    momentumReferenceRestore(&prepared, beamline);
    batchedMomentumTargetElement = elementArray;
    batchedMomentumTargets = nElements;
    batchedMomentumTargetById = candidateTarget;
    batchedMomentumDeltaById = candidateDelta;
    batchedMomentumParticles = (long)count;
    batchedMomentumTurns = 0;
    gpu_configure_batched_momentum_search(candidateDelta, candidateTarget,
                                           (long)count, 0, fireOnPass,
                                           NULL, NULL);
    setTrackingOmniWedgeFunction(momentumOffsetFunctionBatched);
    setTrackingOmniWedgeGpuFunction(momentumOffsetFunctionBatchedGpu);
    gpu_momentum_search_batch_scope(1);
    /* A CUDA launch cannot amortize its setup and synchronization costs for
     * one particle.  Preserve the fixed-grid mode-2 algorithm and merely use
     * its CPU backend for a singleton batch.  Required mode is the exception:
     * it must continue to prove that the primary ensemble used CUDA. */
    batchCpuOnly = gpu->activeDevice < 0 ||
                   (count == 1 && !gpu->requiredMode);
    usedSingleParticleCpuFallback |= count == 1 && gpu->activeDevice >= 0 &&
                                     !gpu->requiredMode;
    gpu_batched_tune_tracking_set_cpu_only(batchCpuOnly);
    pCentral = preparedCentral;
#if defined(_OPENMP)
#  pragma omp parallel if(gpuOmpTrackingEnabled((long)count)) num_threads(gpuGetOmpTrackingThreads())
    {
#  pragma omp single
      {
#endif
    nLeft = do_tracking(NULL, coord, count, NULL, beamline, &pCentral,
                        NULL, NULL, NULL, NULL, run, control->i_step,
                        FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL +
                          SILENT_RUNNING + INHIBIT_FILE_OUTPUT +
                          MOMENTUM_APERTURE_TRACKING_FLAGS,
                        control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
    usedCuda |= gpu->gpuElementCount > 0;
    usedCpuFallback |= batchCpuOnly || !fullyGpuEligible ||
                       gpu->gpuSyncCpuElementCount > 0;
#if defined(_OPENMP)
      }
    }
#endif
    gpu_batched_tune_tracking_set_cpu_only(0);
    gpu_momentum_search_batch_scope(0);
    setTrackingOmniWedgeGpuFunction(NULL);
    setTrackingOmniWedgeFunction(NULL);
    gpu_clear_batched_momentum_search();
    clearBatchedMomentumCallbackState();

    for (ip = 0; ip < count; ip++) {
      id = (long)coord[ip][particleIDIndex] - 1;
      if (id < 0 || id >= count || seen[id])
        bombElegant("invalid or duplicate particle ID in output_mode=2", NULL);
      seen[id] = 1;
      if (ip >= nLeft) {
        int64_t logical = first + id;
        ie = (long)(logical / nDelta);
        if (candidateDelta[id] < 0) {
          if (candidateDelta[id] > deltaNegative[ie])
            deltaNegative[ie] = candidateDelta[id];
        } else if (candidateDelta[id] < deltaPositive[ie])
          deltaPositive[ie] = candidateDelta[id];
      }
    }
    for (id = 0; id < count; id++)
      if (!seen[id])
        bombElegant("missing particle ID in output_mode=2", NULL);
    free_czarray_2d((void **)coord, (long)count,
                    totalPropertiesPerParticle);
    free(candidateDelta);
    free(candidateTarget);
    free(seen);
    coord = NULL;
    candidateDelta = NULL;
    candidateTarget = NULL;
    seen = NULL;
    batches++;
  }

  if (usedSingleParticleCpuFallback)
    fprintf(stderr,
            "elegant CUDA: output_mode=2 singleton batch tracked with the "
            "CPU fallback (fixed-grid mode retained).\n");

  /* The full CUDA ensemble can put a particle exactly on a sensitive loss
   * boundary.  Confirm the survivor/loss pair that defines each result using
   * authoritative CPU arithmetic, as the adaptive momentum search does. */
  if (usedCuda && momentumBoundaryVerificationRequested()) {
    long maximumVerificationParticles;
    long verificationOffset, verificationCapacity = 256;

    if (nElements > LONG_MAX / 4 ||
        (uint64_t)nElements > SIZE_MAX / (4 * sizeof(*candidateDelta)) ||
        (uint64_t)nElements > SIZE_MAX / (4 * sizeof(*candidateTarget)) ||
        (uint64_t)nElements > SIZE_MAX / (4 * sizeof(*candidateSide)) ||
        (uint64_t)nElements > SIZE_MAX / (4 * sizeof(*candidateExpected)) ||
        (uint64_t)nElements > SIZE_MAX / (2 * sizeof(*correctionNeeded)))
      bombElegant("CPU verification size overflow for output_mode=2", NULL);
    maximumVerificationParticles = 4 * nElements;
    candidateDelta = tmalloc((size_t)maximumVerificationParticles *
                              sizeof(*candidateDelta));
    candidateTarget = tmalloc((size_t)maximumVerificationParticles *
                               sizeof(*candidateTarget));
    candidateSide = tmalloc((size_t)maximumVerificationParticles *
                             sizeof(*candidateSide));
    candidateExpected = tmalloc((size_t)maximumVerificationParticles *
                                 sizeof(*candidateExpected));
    candidateSurvived = tmalloc((size_t)maximumVerificationParticles *
                                 sizeof(*candidateSurvived));
    correctionNeeded = calloc((size_t)(2 * nElements),
                               sizeof(*correctionNeeded));
    if (!candidateDelta || !candidateTarget || !candidateSide ||
        !candidateExpected || !candidateSurvived || !correctionNeeded)
      bombElegant("memory allocation failure for output_mode=2 boundary verification",
                  NULL);
    preparedCentral = prepareMomentumGridCpuReference(
      run, control, beamline, startingCoord, &entry, &prepared);
    for (ie = 0; ie < nElements; ie++) {
      if (deltaNegative[ie] == -DBL_MAX) {
        candidateDelta[verificationParticles] = delta_negative_limit;
        candidateExpected[verificationParticles] = 1;
        candidateTarget[verificationParticles] = ie;
        candidateSide[verificationParticles++] = 0;
      } else {
        candidateDelta[verificationParticles] = deltaNegative[ie];
        candidateExpected[verificationParticles] = 0;
        candidateTarget[verificationParticles] = ie;
        candidateSide[verificationParticles++] = 0;
        candidateDelta[verificationParticles] = deltaNegative[ie] + deltaStep;
        candidateExpected[verificationParticles] = 1;
        candidateTarget[verificationParticles] = ie;
        candidateSide[verificationParticles++] = 0;
      }
      if (deltaPositive[ie] == DBL_MAX) {
        candidateDelta[verificationParticles] = delta_positive_limit;
        candidateExpected[verificationParticles] = 1;
        candidateTarget[verificationParticles] = ie;
        candidateSide[verificationParticles++] = 1;
      } else {
        candidateDelta[verificationParticles] = deltaPositive[ie];
        candidateExpected[verificationParticles] = 0;
        candidateTarget[verificationParticles] = ie;
        candidateSide[verificationParticles++] = 1;
        candidateDelta[verificationParticles] = deltaPositive[ie] - deltaStep;
        candidateExpected[verificationParticles] = 1;
        candidateTarget[verificationParticles] = ie;
        candidateSide[verificationParticles++] = 1;
      }
    }
    for (verificationOffset = 0;
         verificationOffset < verificationParticles;
         verificationOffset += verificationCapacity) {
      long verificationCount = MIN(
        verificationCapacity, verificationParticles - verificationOffset);
      trackMomentumGridCandidatesOnCpu(
        run, control, beamline, startingCoord, &prepared, preparedCentral,
        candidateDelta + verificationOffset,
        candidateTarget + verificationOffset, verificationCount,
        candidateSurvived + verificationOffset);
    }
    for (ip = 0; ip < verificationParticles; ip++)
      if (candidateSurvived[ip] != candidateExpected[ip])
        correctionNeeded[2 * candidateTarget[ip] + candidateSide[ip]] = 1;
    for (ie = 0; ie < nElements; ie++)
      for (side = 0; side < 2; side++)
        correctedDirections += correctionNeeded[2 * ie + side] != 0;

    if (correctedDirections) {
      for (ie = 0; ie < nElements; ie++)
        for (side = 0; side < 2; side++)
          if (correctionNeeded[2 * ie + side]) {
            if (side == 0)
              deltaNegative[ie] = -DBL_MAX;
            else
              deltaPositive[ie] = DBL_MAX;
            candidateTarget[0] = ie;
            for (idelta = side ? ideltaCutover : 0;
                 idelta < (side ? nDelta : ideltaCutover); idelta++) {
              candidateDelta[0] = idelta < ideltaCutover ?
                delta_negative_limit + idelta * deltaStep :
                delta_positive_start + (idelta - ideltaCutover) * deltaStep;
              trackMomentumGridCandidatesOnCpu(
                run, control, beamline, startingCoord, &prepared,
                preparedCentral, candidateDelta, candidateTarget, 1,
                candidateSurvived);
              if (candidateSurvived[0])
                continue;
              if (side == 0) {
                if (candidateDelta[0] > deltaNegative[ie])
                  deltaNegative[ie] = candidateDelta[0];
              } else if (candidateDelta[0] < deltaPositive[ie])
                deltaPositive[ie] = candidateDelta[0];
            }
          }
    }
    fprintf(stderr,
            "elegant CUDA: output_mode=2 CPU boundary verification: "
            "%ld probes, %ld corrected direction%s.\n",
            verificationParticles, correctedDirections,
            correctedDirections == 1 ? "" : "s");
    free(candidateDelta);
    free(candidateTarget);
    free(candidateSide);
    free(candidateExpected);
    free(candidateSurvived);
    free(correctionNeeded);
    candidateDelta = NULL;
    candidateTarget = NULL;
  }

  momentumReferenceRestore(&entry, beamline);
  momentumReferenceFree(&entry);
  momentumReferenceFree(&prepared);
  beamline->fiducial_flag = fiducialFlagSave;
  if (gpu->requiredMode && !usedCuda)
    bombElegant("ELEGANT_GPU_MODE=required, but output_mode=2 did not execute any CUDA elements",
                NULL);
  for (ie = 0; ie < nElements; ie++) {
    deltaNegative[ie] += deltaStep;
    deltaPositive[ie] -= deltaStep;
  }

  if (!SDDS_StartPage(&SDDSma, nElements) ||
      !SDDS_SetParameters(&SDDSma, SDDS_SET_BY_NAME | SDDS_PASS_BY_VALUE,
                          "Step", control->i_step, NULL) ||
      !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementName, nElements,
                      "ElementName") ||
      !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sStart, nElements, "s") ||
      !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementType, nElements,
                      "ElementType") ||
      !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementOccurence, nElements,
                      "ElementOccurence") ||
      !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaPositive, nElements,
                      "deltaPositive") ||
      !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaNegative, nElements,
                      "deltaNegative") ||
      !SDDS_WritePage(&SDDSma)) {
    SDDS_SetError("Problem writing output_mode=2 momentum aperture data");
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
  }
  if (!inhibitFileSync)
    SDDS_DoFSync(&SDDSma);
  fprintf(stderr, "elegant CUDA: output_mode=2 summary: batches=%ld, "
          "execution=%s%s.\n", batches,
          usedCuda ? "CUDA" : "CPU/OpenMP",
          usedCuda && usedCpuFallback ?
            "+CPU/OpenMP fallback" : "");
  free(sStart);
  free(deltaPositive);
  free(deltaNegative);
  free(ElementName);
  free(ElementType);
  free(ElementOccurence);
  free(elementArray);
  elementArray = NULL;
  nElements = 0;
  return 1;
}
#endif

void setupMomentumApertureSearch(
  NAMELIST_TEXT *nltext,
  RUN *run,
  VARY *control) {
  char description[200];

  /* process namelist input */
  set_namelist_processing_flags(STICKY_NAMELIST_DEFAULTS);
  set_print_namelist_flags(0);
  if (processNamelist(&momentum_aperture, nltext) == NAMELIST_ERROR)
    bombElegant(NULL, NULL);
  if (echoNamelists)
    print_namelist(stdout, &momentum_aperture);

  if (run->concat_order != 0)
    bombElegant("at present, momentum_aperture is incompatible with concatenation", NULL);

  /* check for data errors */
  if (!output)
    bombElegant("no output filename specified", NULL);
  if (delta_negative_limit >= 0)
    bombElegant("delta_negative_limit >= 0", NULL);
  if (delta_positive_limit <= 0)
    bombElegant("delta_positive_limit <= 0", NULL);
  if (delta_negative_start > 0)
    bombElegant("delta_negative_start > 0", NULL);
  if (delta_positive_start < 0)
    bombElegant("delta_positive_start < 0", NULL);
  if (delta_step_size <= 0)
    bombElegant("delta_step_size <= 0", NULL);
  if (fabs(delta_negative_limit - delta_negative_start) <= delta_step_size / 2)
    bombElegant("|delta_negative_limit-delta_negative_start| <= delta_step_size/2", NULL);
  if (delta_positive_limit - delta_positive_start <= delta_step_size / 2)
    bombElegant("delta_positive_limit-delta_positive_start <= delta_step_size/2", NULL);
  if (splits < 0)
    bombElegant("splits < 0", NULL);
  if (s_start >= s_end)
    bombElegant("s_start >= s_end", NULL);
  if (include_name_pattern && has_wildcards(include_name_pattern) && strchr(include_name_pattern, '-'))
    include_name_pattern = expand_ranges(include_name_pattern);
  if (include_type_pattern && has_wildcards(include_type_pattern) && strchr(include_type_pattern, '-'))
    include_type_pattern = expand_ranges(include_type_pattern);
  if (skip_elements < 0)
    bombElegant("skip_elements < 0", NULL);
  if (process_elements <= 0)
    bombElegant("process_elements <= 0", NULL);

  nElements = 0;
  if (output_mode == 2) {
    /* Massively parallel algorithm using acceptance feature */
    if (include_name_pattern && has_wildcards(include_name_pattern))
      bombElegant("Can't have wildcards in name pattern for output_mode=2", NULL);
    if (include_type_pattern)
      bombElegant("Can't used include_type_pattern for output_mode=2", NULL);
  }

  output = compose_filename(output, run->rootname);
  sprintf(description, "Momentum aperture search");
#if SDDS_MPI_IO
  if (output_mode != 2) {
    SDDS_MPI_Setup(&SDDSma, 1, n_processors, myid, MPI_COMM_WORLD, 1);
    if (!SDDS_Parallel_InitializeOutputElegant(&SDDSma, description, "momentum aperture", output)) {
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
      exitElegant(1);
    }
  } else if (myid == 0) {
    /* master only writes */
    if (!SDDS_InitializeOutputElegant(&SDDSma, SDDS_BINARY, 1, description, "momentum aperture", output)) {
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
      exitElegant(1);
    }
  }
#else
  if (!SDDS_InitializeOutputElegant(&SDDSma, SDDS_BINARY, 1, description, "momentum aperture", output)) {
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
    exitElegant(1);
  }
#endif

  switch (output_mode) {
  case 1:
    if (SDDS_DefineColumn(&SDDSma, "ElementName", NULL, NULL, NULL, NULL, SDDS_STRING, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "s", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "ElementType", NULL, NULL, NULL, NULL, SDDS_STRING, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "ElementOccurence", NULL, NULL, NULL, NULL, SDDS_LONG, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "direction", NULL, NULL, NULL, NULL, SDDS_SHORT, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaFound", NULL, NULL, NULL, NULL, SDDS_SHORT, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "delta", "$gd$R$blimit$n", NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "lostOnPass", NULL, NULL, NULL, NULL, SDDS_LONG, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "sLost", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "xLost", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "yLost", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaLost", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "nuxLost", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "nuyLost", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineParameter(&SDDSma, "Step", NULL, NULL, NULL, NULL, SDDS_LONG, NULL) < 0 ||
        SDDS_DefineParameter(&SDDSma, "SVNVersion", NULL, NULL, "SVN version number", NULL, SDDS_STRING, SVN_VERSION) < 0) {
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
      exitElegant(1);
    }
    break;
  case 2:
#if USE_MPI || defined(HAVE_GPU)
    /*
    if (skip_elements>0)
      bombElegant("skip_elements can't be non-zero for output_mode=2.", NULL);
    if (s_start>0)
      bombElegant("s_start can't be non-zero for output_mode=2.", NULL);
 */
#  if USE_MPI
    if (myid == 0) {
#  endif
      if (SDDS_DefineColumn(&SDDSma, "ElementName", NULL, NULL, NULL, NULL, SDDS_STRING, 0) < 0 ||
          SDDS_DefineColumn(&SDDSma, "s", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
          SDDS_DefineColumn(&SDDSma, "ElementType", NULL, NULL, NULL, NULL, SDDS_STRING, 0) < 0 ||
          SDDS_DefineColumn(&SDDSma, "ElementOccurence", NULL, NULL, NULL, NULL, SDDS_LONG, 0) < 0 ||
          SDDS_DefineColumn(&SDDSma, "deltaPositive", "$gd$R$bpos$n", NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
          SDDS_DefineColumn(&SDDSma, "deltaNegative", "$gd$R$bneg$n", NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
          SDDS_DefineParameter(&SDDSma, "Step", NULL, NULL, NULL, NULL, SDDS_LONG, NULL) < 0 ||
          SDDS_DefineParameter(&SDDSma, "SVNVersion", NULL, NULL, "SVN version number", NULL, SDDS_STRING, SVN_VERSION) < 0) {
        SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
        exitElegant(1);
      }
#  if USE_MPI
    }
#  endif
#else
    bombElegant("output_mode=2 not available in serial elegant.", NULL);
#endif
    break;
  default:
    if (SDDS_DefineColumn(&SDDSma, "ElementName", NULL, NULL, NULL, NULL, SDDS_STRING, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "s", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "ElementType", NULL, NULL, NULL, NULL, SDDS_STRING, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "ElementOccurence", NULL, NULL, NULL, NULL, SDDS_LONG, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaPositiveFound", NULL, NULL, NULL, NULL, SDDS_SHORT, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaPositive", "$gd$R$bpos$n", NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "lostOnPassPositive", NULL, NULL, NULL, NULL, SDDS_LONG, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "sLostPositive", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "xLostPositive", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "yLostPositive", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaLostPositive", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "nuxLostPositive", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "nuyLostPositive", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaNegativeFound", NULL, NULL, NULL, NULL, SDDS_SHORT, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaNegative", "$gd$R$bneg$n", NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "lostOnPassNegative", NULL, NULL, NULL, NULL, SDDS_LONG, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "sLostNegative", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "xLostNegative", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "yLostNegative", NULL, "m", NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "deltaLostNegative", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "nuxLostNegative", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineColumn(&SDDSma, "nuyLostNegative", NULL, NULL, NULL, NULL, SDDS_DOUBLE, 0) < 0 ||
        SDDS_DefineParameter(&SDDSma, "Step", NULL, NULL, NULL, NULL, SDDS_LONG, NULL) < 0 ||
        SDDS_DefineParameter(&SDDSma, "SVNVersion", NULL, NULL, "SVN version number", NULL, SDDS_STRING, SVN_VERSION) < 0) {
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
      exitElegant(1);
    }
    break;
  }

#if !SDDS_MPI_IO
  /* In the version with parallel IO, the layout will be written later */
  if (!SDDS_SaveLayout(&SDDSma) || !SDDS_WriteLayout(&SDDSma)) {
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
    exitElegant(1);
  }
#else
  if (output_mode == 2 && myid == 0) {
    /* In output_mode==2, the master does the IO */
    if (!SDDS_SaveLayout(&SDDSma) || !SDDS_WriteLayout(&SDDSma)) {
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors);
      exitElegant(1);
    }
  }
#endif
}

void finishMomentumApertureSearch() {
  if (SDDS_IsActive(&SDDSma) && !SDDS_Terminate(&SDDSma)) {
    SDDS_SetError("Problem terminating SDDS output (finishMomentumApertureSearch)");
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
  }
}

long doMomentumApertureSearch(
  RUN *run,
  VARY *control,
  ERRORVAL *errcon,
  LINE_LIST *beamline,
  double *startingCoord) {
  double **coord;
  long nElem;
  /* long iElem; */
  double deltaInterval, pCentral, deltaStart;
  ELEMENT_LIST *elem, *elem0;
  long side;
  short **loserFound, *direction = NULL, **survivorFound;
  int32_t **lostOnPass, *ElementOccurence;
  double deltaLimit1[2], deltaLimit, **deltaWhenLost, delta;
  double deltaStart1[2];
  double **xLost, **yLost, **deltaSurvived, **sLost, deltaLost;
  double **xTuneSurvived, **yTuneSurvived;
  double *sStart;
  double nominalTune[2], tune[2];
  char **ElementName, **ElementType;
  long code, outputRow;
  long processElements, skipElements, deltaSign, split, slot;
  char s[1000];
  char warningBuffer[1024];
  unsigned long fiducial_flag_save;
#if defined(DEBUG)
  static FILE *fpdeb = NULL;
#endif
#if USE_MPI
  long jobCounter;
  distributedBeam = 0;
#endif

  /* determine how many elements will be tracked */
  elem = beamline->elem;
  elem0 = NULL;
  nElem = 0;
  elementArray = NULL;
  skipElements = skip_elements;
  while (elem && nElem < process_elements && elem->end_pos < s_end) {
    if (elem->end_pos >= s_start && elem->end_pos <= s_end &&
        (!include_name_pattern || wild_match(elem->name, include_name_pattern)) &&
        (!include_type_pattern || wild_match(entity_name[elem->type], include_type_pattern))) {
      if (skipElements > 0) {
        skipElements--;
        elem = elem->succ;
        continue;
      }
      if (!elem0)
        elem0 = elem;
      nElem++;
      elementArray = SDDS_Realloc(elementArray, sizeof(*elementArray) * (nElem + 10));
      elementArray[nElem - 1] = elem;
    }
    elem = elem->succ;
  }
  nElements = nElem;

#if !USE_MPI
  if (nElem == 0)
    SDDS_Bomb("no elements found between s_start and s_end for momentum aperture computation");
#else
  switch (output_mode) {
  case 1:
    if ((2 * nElem) % n_processors != 0 && (myid == 0)) {
      snprintf(warningBuffer, 1024, "Parallel efficiency may be poor. The number of tasks (twice the number of elements) is %ld. The number of processors is %d.",
               2 * nElem, n_processors);
      printWarning("momentum_aperture: The number of tasks divided by the number of processors should be an integer or slightly below an integer.", warningBuffer);
    }
    break;
  case 2:
    break;
  default:
    if (nElem % n_processors != 0 && (myid == 0)) {
      snprintf(warningBuffer, 1024, "Parallel efficiency may be poor. The number of tasks is %ld. The number of processors is %d.",
               nElem, n_processors);
      printWarning("momentum_aperture: The number of elements divided by the number of processors should be an integer or slightly below an integer.", warningBuffer);
    }
    break;
  }

  if (verbosity) {
    verbosity = 0;
    if (myid == 0)
      printf("In parallel version, limited intermediate information will be provided\n");
    fflush(stdout);
  }
#endif

  if (output_mode == 2) {
    printf("Branching multiple particle mode\n");
    fflush(stdout);
#if defined(HAVE_GPU) && !USE_MPI
    doMomentumApertureGridSearch(run, control, beamline, startingCoord);
#else
    multiparticleLocalMomentumAcceptance(run, control, errcon, beamline, startingCoord);
#endif
    printf("Returning from LMA search main routine.\n");
    fflush(stdout);
    return 1;
  }
  printf("Running in search mode\n");
  fflush(stdout);

  /* allocate arrays for tracking */
  coord = (double **)czarray_2d(sizeof(**coord), 1, totalPropertiesPerParticle);

  /* allocate arrays for storing data for negative and positive momentum limits for each element */
  lostOnPass = (int32_t **)czarray_2d(sizeof(**lostOnPass), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  loserFound = (short **)czarray_2d(sizeof(**loserFound), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  survivorFound = (short **)czarray_2d(sizeof(**survivorFound), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  deltaSurvived = (double **)czarray_2d(sizeof(**deltaSurvived), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  xTuneSurvived = (double **)czarray_2d(sizeof(**xTuneSurvived), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  yTuneSurvived = (double **)czarray_2d(sizeof(**yTuneSurvived), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  xLost = (double **)czarray_2d(sizeof(**xLost), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  yLost = (double **)czarray_2d(sizeof(**yLost), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  deltaWhenLost = (double **)czarray_2d(sizeof(**deltaWhenLost), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  sLost = (double **)czarray_2d(sizeof(**sLost), (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  sStart = (double *)tmalloc(sizeof(*sStart) * (output_mode ? 2 : 1) * nElem);
  ElementName = (char **)tmalloc(sizeof(*ElementName) * (output_mode ? 2 : 1) * nElem);
  ElementType = (char **)tmalloc(sizeof(*ElementType) * (output_mode ? 2 : 1) * nElem);
  ElementOccurence = (int32_t *)tmalloc(sizeof(*ElementOccurence) * (output_mode ? 2 : 1) * nElem);
  if (output_mode)
    direction = (short *)tmalloc(sizeof(*direction) * 2 * nElem);
  deltaLimit1[0] = delta_negative_limit;
  deltaLimit1[1] = delta_positive_limit;
  deltaStart1[0] = delta_negative_start;
  deltaStart1[1] = delta_positive_start;

  if (control->n_passes == 1)
    fireOnPass = 0;
  else
    fireOnPass = 1;
  turnByTurnCoord = (double **)czarray_2d(sizeof(double), 5, control->n_passes);

  elem = elem0;
  /* iElem = 0; */
  processElements = process_elements;
  skipElements = skip_elements;

  /* Prevent do_tracking() from recognizing these flags. Instead, we'll control behavior directly */
  fiducial_flag_save = beamline->fiducial_flag;

  beamline->fiducial_flag = 0;

  if (fiducialize || forbid_resonance_crossing) {
    long i;
    if (startingCoord)
      memcpy(coord[0], startingCoord, sizeof(double) * 6);
    else
      memset(coord[0], 0, sizeof(**coord) * 6);
    coord[0][6] = 1;
    pCentral = run->p_central;
    if (verbosity > 1) {
      printf("Tracking fiducial particle\n");
      fflush(stdout);
    }
    delete_phase_references();
    reset_special_elements(beamline, RESET_INCLUDE_ALL & ~RESET_INCLUDE_RANDOM);
    code = do_tracking(NULL, coord, 1, NULL, beamline, &pCentral,
                       NULL, NULL, NULL, NULL, run, control->i_step,
                       FIRST_BEAM_IS_FIDUCIAL + (verbosity > 1 ? 0 : SILENT_RUNNING) + INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS, 1, 0, NULL, NULL, NULL, NULL, NULL);
    if (!code) {
      printf("Fiducial particle lost. Don't know what to do.\n");
      fflush(stdout);
      bombElegant(NULL, NULL);
    }
    printf("Fiducialization completed\n");
    fflush(stdout);
    if (verbosity > 2) {
      for (i = 0; i < 6; i++)
        printf("%le%s", coord[0][i], i == 5 ? "\n" : ", ");
      fflush(stdout);
    }
  }

  outputRow = -1;
#if USE_MPI
  jobCounter = -1;
#endif

#if USE_MPI
  verbosity = 0;
#endif

#if defined(HAVE_GPU)
  {
    long nMine = nElem;
#  if USE_MPI
    ELEMENT_LIST **allElements = elementArray, **myElements = NULL;
    unsigned char *mySides = NULL;
    /* each rank's jobs, as the loop below deals them out */
    nMine = momentumJobsOfThisRank(elem0, &myElements, &mySides);
    elementArray = myElements;
    momentumJobSides = mySides;
#  endif
    momentumAllSides = 2 * nElem;
    outputRow = doMomentumApertureSearchIndependent(
      run, control, beamline, startingCoord, elem0, nMine,
      lostOnPass, loserFound, survivorFound, deltaSurvived,
      xTuneSurvived, yTuneSurvived, xLost, yLost, deltaWhenLost, sLost,
      sStart, ElementName, ElementType, ElementOccurence, direction);
    if (outputRow < 0)
      outputRow = doMomentumApertureSearchBatched(
        run, control, beamline, startingCoord, elem0, nMine,
        lostOnPass, loserFound, survivorFound, deltaSurvived,
        xTuneSurvived, yTuneSurvived, xLost, yLost, deltaWhenLost, sLost,
        sStart, ElementName, ElementType, ElementOccurence, direction);
#  if USE_MPI
    elementArray = allElements;
    momentumJobSides = NULL;
    free(myElements);
    free(mySides);
#  endif
    if (outputRow >= 0)
      goto momentumSearchComplete;
    outputRow = -1;
  }
#endif

  while (elem && processElements > 0) {
#ifdef DEBUG
    printf("checking element %s#%ld\n", elem->name, elem->occurence);
    fflush(stdout);
    fflush(stdout);
#endif
    if ((!include_name_pattern || wild_match(elem->name, include_name_pattern)) &&
        (!include_type_pattern || wild_match(entity_name[elem->type], include_type_pattern))) {
      if (elem->end_pos > s_end)
        break;
#ifdef DEBUG
      printf("including element %s#%ld\n", elem->name, elem->occurence);
      fflush(stdout);
      fflush(stdout);
#endif
      if (output_mode == 0) {
#if USE_MPI
        jobCounter++;
        if (myid != jobCounter % n_processors) {
          elem = elem->succ;
          continue;
        }
#endif
        outputRow++;
      }
#if !USE_MPI
      if (verbosity > 0) {
        printf("Searching for energy aperture for %s #%ld at s=%em\n", elem->name, elem->occurence, elem->end_pos);
        fflush(stdout);
      }
#endif
      for (side = 0; side < 2; side++) {
        if (output_mode == 1) {
#if USE_MPI
          jobCounter++;
          if (myid != jobCounter % n_processors)
            continue;
#endif
          outputRow++;
          slot = 0;
          direction[outputRow] = (side == 0 ? -1 : 1);
        } else
          slot = side;

#if USE_MPI
        if (myid == 0) {
          if (output_mode == 1) {
            sprintf(s, "About %.3g%% done: ", (jobCounter * 50.0) / nElem);
            report_stats(stdout, s);
            fflush(stdout);
          } else if (side == 0) {
            sprintf(s, "About %.3g%% done: ", (jobCounter * 100.0) / nElem);
            report_stats(stdout, s);
            fflush(stdout);
          }
        }
#else
        if (output_mode == 1) {
          sprintf(s, "About %.3g%% done: ", (outputRow * 50.0) / nElem);
          report_stats(stdout, s);
          fflush(stdout);
        } else if (side == 0) {
          sprintf(s, "About %.3g%% done: ", (outputRow * 100.0) / nElem);
          report_stats(stdout, s);
          fflush(stdout);
        }

#endif

        ElementName[outputRow] = elem->name;
        ElementType[outputRow] = entity_name[elem->type];
        ElementOccurence[outputRow] = elem->occurence;
        sStart[outputRow] = elem->end_pos;
        deltaStart = deltaStart1[side];
        deltaSign = side == 0 ? -1 : 1;
        lostOnPass[slot][outputRow] = -1;
        loserFound[slot][outputRow] = survivorFound[slot][outputRow] = 0;
        xLost[slot][outputRow] = yLost[slot][outputRow] =
          deltaWhenLost[slot][outputRow] = sLost[slot][outputRow] =
            deltaSurvived[slot][outputRow] = xTuneSurvived[slot][outputRow] =
              yTuneSurvived[slot][outputRow] = 0;
        deltaLost = deltaSign * DBL_MAX / 2;
        deltaInterval = delta_step_size * deltaSign;

        if (verbosity > 1) {
          printf(" Searching for %s side from %e toward %e with interval %e\n", side == 0 ? "negative" : "positive",
                 deltaStart, deltaLimit1[side], delta_step_size);
          fflush(stdout);
        }

        if (forbid_resonance_crossing) {
          momentumOffsetValue = 0;
          setTrackingWedgeFunction(momentumOffsetFunction,
                                   elem->succ ? elem->succ : elem0);
          if (startingCoord)
            memcpy(coord[0], startingCoord, sizeof(double) * 6);
          else
            memset(coord[0], 0, sizeof(**coord) * 6);
          coord[0][6] = 1;
          pCentral = run->p_central;
          code = do_tracking(NULL, coord, 1, NULL, beamline, &pCentral,
                             NULL, NULL, NULL, NULL, run, control->i_step,
                             (fiducialize ? FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL : 0) + (verbosity > 4 ? 0 : SILENT_RUNNING) + INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS,
                             control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
          if (!code || !determineTunesFromTrackingData(nominalTune, turnByTurnCoord, turnsStored, 0.0)) {
            printf("Fiducial particle tune is undefined.\n");
            fflush(stdout);
            bombElegant(NULL, NULL);
          }
          if (verbosity > 3) {
            printf("  Nominal tunes: %e, %e\n", nominalTune[0], nominalTune[1]);
            fflush(stdout);
          }
        }

        deltaLimit = deltaLimit1[side];
        for (split = 0; split <= splits; split++) {
          delta = deltaStart;

          while (fabs(delta) <= fabs(deltaLimit)) {
            setTrackingWedgeFunction(momentumOffsetFunction,
                                     elem->succ ? elem->succ : elem0);
            momentumOffsetValue = delta;
            if (startingCoord)
              memcpy(coord[0], startingCoord, sizeof(double) * 6);
            else
              memset(coord[0], 0, sizeof(**coord) * 6);
            coord[0][6] = 1;
            pCentral = run->p_central;
            if (verbosity > 3) {
              printf("  Tracking with delta0 = %e (%e, %e, %e, %e, %e, %e), pCentral=%e\n",
                     delta, coord[0][0], coord[0][1], coord[0][2], coord[0][3], coord[0][4], coord[0][5],
                     pCentral);
              fflush(stdout);
            }
            if (!fiducialize) {
              delete_phase_references();
              reset_special_elements(beamline, RESET_INCLUDE_ALL & ~RESET_INCLUDE_RANDOM);
            }
            code = do_tracking(NULL, coord, 1, NULL, beamline, &pCentral,
                               NULL, NULL, NULL, NULL, run, control->i_step,
                               (fiducialize ? FIDUCIAL_BEAM_SEEN : 0) + FIRST_BEAM_IS_FIDUCIAL + (verbosity > 4 ? 0 : SILENT_RUNNING) + (allow_watch_file_output ? 0 : INHIBIT_FILE_OUTPUT) + MOMENTUM_APERTURE_TRACKING_FLAGS,
                               control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
            if (code && turnsStored > 2) {
              if (!determineTunesFromTrackingData(tune, turnByTurnCoord, turnsStored, delta)) {
                if (forbid_resonance_crossing) {
                  if (verbosity > 3)
                    printf("   Resonance crossing detected (no tunes).  Particle lost\n");
                  code = 0; /* lost */
                }
              } else {
                if (verbosity > 3) {
                  printf("   Tunes: %e, %e\n", tune[0], tune[1]);
                  fflush(stdout);
                }
                if (forbid_resonance_crossing &&
                    ((((long)(2 * tune[0])) - ((long)(2 * nominalTune[0]))) != 0 ||
                     (((long)(2 * tune[1])) - ((long)(2 * nominalTune[1]))) != 0)) {
                  /* crossed integer or half integer */
                  if (verbosity > 3) {
                    printf("   Resonance crossing detected (%e, %e -> %e, %e).  Particle lost\n",
                           nominalTune[0], nominalTune[1], tune[0], tune[1]);
                    fflush(stdout);
                  }
                  code = 0;
                }
              }
            } else
              tune[0] = tune[1] = -1;
            if (!code) {
              /* particle lost */
              if (verbosity > 3) {
                long i;
                printf("  Particle lost with delta0 = %e at s = %e\n", delta, coord[0][4]);
                if (verbosity > 4)
                  for (i = 0; i < 6; i++)
                    printf("   coord[%ld] = %e\n", i, coord[0][i]);
                fflush(stdout);
              }
              lostOnPass[slot][outputRow] = coord[0][lossPassIndex];
              xLost[slot][outputRow] = coord[0][0];
              yLost[slot][outputRow] = coord[0][2];
              sLost[slot][outputRow] = coord[0][4];
              deltaLost = delta;
              deltaWhenLost[slot][outputRow] = (coord[0][5] - pCentral) / pCentral;
              loserFound[slot][outputRow] = 1;
              break;
            } else {
              if (verbosity > 2) {
                printf("  Particle survived with delta0 = %e\n", delta);
                fflush(stdout);
              }
              if (verbosity > 3) {
                printf("     Final coordinates: %le, %le, %le, %le, %le, %le\n",
                       coord[0][0], coord[0][1], coord[0][2], coord[0][3], coord[0][4], coord[0][5]);
                fflush(stdout);
              }
              deltaSurvived[slot][outputRow] = delta;
              survivorFound[slot][outputRow] = 1;
              xTuneSurvived[slot][outputRow] = tune[0];
              yTuneSurvived[slot][outputRow] = tune[1];
            }
            delta += deltaInterval;
          } /* delta search */
          if (split == 0) {
            if (!survivorFound[slot][outputRow]) {
              if (!soft_failure) {
                printf("Error: No survivor found for initial scan for  %s #%ld at s=%em\n", elem->name, elem->occurence, elem->end_pos);
                exit(1);
              }
              snprintf(warningBuffer, 1024, "Element %s#%ld at s=%em.",
                       elem->name, elem->occurence, elem->end_pos);
              printWarning("momentum_aperture: No survivor found for initial scan.", warningBuffer);
              deltaSurvived[slot][outputRow] = 0;
              survivorFound[slot][outputRow] = 1;
              split = splits;
            }
            if (!loserFound[slot][outputRow]) {
              if (!soft_failure) {
                printf("Error: No loss found for initial scan for  %s #%ld at s=%em\n", elem->name, elem->occurence, elem->end_pos);
                bombElegant(NULL, NULL);
              }
              loserFound[slot][outputRow] = 1;
              split = splits;
            }
          }
          deltaStart = deltaSurvived[slot][outputRow] - steps_back * deltaInterval;
          deltaInterval /= split_step_divisor;
          deltaStart += deltaInterval;
          deltaLimit = deltaLost;
          if ((deltaStart < 0 && deltaSign == 1) || (deltaStart > 0 && deltaSign == -1))
            deltaStart = 0;
        } /* split loop */
        if (verbosity > 0) {
          printf("Energy aperture for %s #%ld at s=%em is %e\n", elem->name, elem->occurence, elem->end_pos,
                 deltaSurvived[slot][outputRow]);
          fflush(stdout);
        }
      } /* side loop */

      processElements--;
    } /* element loop */
    elem = elem->succ;
  }

#if defined(HAVE_GPU)
momentumSearchComplete:
#endif
  outputRow++;

#if USE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif

#if SDDS_MPI_IO
  /* Open file here for parallel IO */
  if (!SDDS_LayoutWritten(&SDDSma)) {
    if (!SDDS_MPI_File_Open(SDDSma.MPI_dataset, SDDSma.layout.filename, SDDS_MPI_WRITE_ONLY))
      SDDS_MPI_BOMB("SDDS_MPI_File_Open failed.", &SDDSma.MPI_dataset->MPI_file);
    if (!SDDS_MPI_WriteLayout(&SDDSma))
      SDDS_MPI_BOMB("SDDS_MPI_WriteLayout failed.", &SDDSma.MPI_dataset->MPI_file);
  }
#endif
  if (!SDDS_StartPage(&SDDSma, outputRow) ||
      !SDDS_SetParameters(&SDDSma, SDDS_SET_BY_NAME | SDDS_PASS_BY_VALUE, "Step",
                          control->i_step, NULL)) {
    SDDS_SetError("Problem writing SDDS table (doMomentumApertureSearch)");
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
  }

  if ((output_mode == 0 &&
       (!SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementName, outputRow, "ElementName") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sStart, outputRow, "s") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementType, outputRow, "ElementType") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementOccurence, outputRow, "ElementOccurence") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, loserFound[1], outputRow, "deltaPositiveFound") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaSurvived[1], outputRow, "deltaPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, lostOnPass[1], outputRow, "lostOnPassPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sLost[1], outputRow, "sLostPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, xLost[1], outputRow, "xLostPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, yLost[1], outputRow, "yLostPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaWhenLost[1], outputRow, "deltaLostPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, loserFound[0], outputRow, "deltaNegativeFound") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaSurvived[0], outputRow, "deltaNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, lostOnPass[0], outputRow, "lostOnPassNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sLost[0], outputRow, "sLostNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, xLost[0], outputRow, "xLostNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, yLost[0], outputRow, "yLostNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaWhenLost[0], outputRow, "deltaLostNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, xTuneSurvived[0], outputRow, "nuxLostNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, xTuneSurvived[1], outputRow, "nuxLostPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, yTuneSurvived[0], outputRow, "nuyLostNegative") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, yTuneSurvived[1], outputRow, "nuyLostPositive"))) ||
      (output_mode == 1 &&
       (!SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementName, outputRow, "ElementName") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sStart, outputRow, "s") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementType, outputRow, "ElementType") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementOccurence, outputRow, "ElementOccurence") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, direction, outputRow, "direction") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, loserFound[0], outputRow, "deltaFound") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaSurvived[0], outputRow, "delta") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, lostOnPass[0], outputRow, "lostOnPass") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sLost[0], outputRow, "sLost") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, xLost[0], outputRow, "xLost") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, yLost[0], outputRow, "yLost") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaWhenLost[0], outputRow, "deltaLost") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, xTuneSurvived[0], outputRow, "nuxLost") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, yTuneSurvived[0], outputRow, "nuyLost")))) {
    SDDS_SetError("Problem writing SDDS table (doMomentumApertureSearch)");
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
  }

#if !SDDS_MPI_IO
  if (!SDDS_WritePage(&SDDSma)) {
#else
  if (!SDDS_MPI_WritePage(&SDDSma)) {
#endif
    SDDS_SetError("Problem writing SDDS table (doMomentumApertureSearch)");
    SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
  }
  if (!inhibitFileSync)
    SDDS_DoFSync(&SDDSma);

  free_czarray_2d((void **)coord, 1, totalPropertiesPerParticle);
  free_czarray_2d((void **)lostOnPass, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)loserFound, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)survivorFound, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)deltaSurvived, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)xLost, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)yLost, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)deltaWhenLost, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)sLost, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)xTuneSurvived, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)yTuneSurvived, (output_mode ? 1 : 2), (output_mode ? 2 : 1) * nElem);
  free_czarray_2d((void **)turnByTurnCoord, 5, control->n_passes);
  turnByTurnCoord = NULL;

  free(sStart);
  free(ElementName);
  free(ElementType);
  free(ElementOccurence);

  beamline->fiducial_flag = fiducial_flag_save;
  if (fiducialize) {
    delete_phase_references();
    reset_special_elements(beamline, RESET_INCLUDE_ALL & ~RESET_INCLUDE_RANDOM);
  }

  return 1;
}

#if USE_MPI
static double deltaStep;
static long nDelta;

#  ifdef DEBUG
FILE *fpoffset = NULL;
#  endif

static void momentumOffsetFunctionOmni(double **coord, int64_t np, long pass, long i_elem, long n_elem, ELEMENT_LIST *eptr, double *pCentral) {
  long id, ie, particleID;
  int64_t ip;
  MALIGN mal;
#  ifdef DEBUG
  if (fpoffset == NULL) {
    char s[1024];
    snprintf(s, 1024, "offset%04d.sdds", myid);
    fpoffset = fopen(s, "w");
    fprintf(fpoffset, "SDDS1\n");
    fprintf(fpoffset, "&column name=particleID type=long &end\n");
    fprintf(fpoffset, "&column name=ElementName type=string &end\n");
    fprintf(fpoffset, "&column name=ElementOccurence type=long &end\n");
    fprintf(fpoffset, "&column name=s type=double units=m &end\n");
    fprintf(fpoffset, "&column name=iElement type=long &end\n");
    fprintf(fpoffset, "&column name=iDelta type=long &end\n");
    fprintf(fpoffset, "&column name=deltaChange type=double &end\n");
    fprintf(fpoffset, "&data mode=ascii no_row_counts=1 &end\n");
    fflush(fpoffset);
  }
#  endif
  if (pass == fireOnPass) {
    for (ie = 0; ie < nElements; ie++) {
      if (eptr == elementArray[ie])
        break;
    }
    if (ie == nElements)
      return;
    elementArray[ie] = eptr;
    memset(&mal, 0, sizeof(mal));
    mal.dx = x_initial;
    mal.dy = y_initial;
    mal.startPID = mal.endPID = -1;
    for (ip = 0; ip < np; ip++) {
      if ((particleID = coord[ip][6]) < 0) {
        continue;
      }
      id = particleID % nDelta;
      if ((particleID - id) / nDelta != ie) {
        continue;
      }
      if (id > nDelta)
        bombElegant("invalid id value (>nDelta)", NULL);
      if (id < ideltaCutover) {
        mal.dp = delta_negative_limit + id * deltaStep;
      } else {
        mal.dp = delta_positive_start + (id - ideltaCutover) * deltaStep;
      }
#  ifdef DEBUG
      fprintf(fpoffset, "%ld %s %ld %le %ld %ld %le\n",
              particleID, eptr->name ? eptr->name : "?",
              eptr->occurence, eptr->end_pos, ie, id, mal.dp);
      fflush(fpoffset);
#  endif
      offset_beam(coord + ip, 1, &mal, *pCentral);
    }
  }
}
#endif

long multiparticleLocalMomentumAcceptance(
  RUN *run,
  VARY *control,
  ERRORVAL *errcon,
  LINE_LIST *beamline,
  double *startingCoord) {
#if USE_MPI
  double **coord;
  long ip, ie, idelta, nElem, code;
  int64_t nTotal, nLeft, nLost, nEachProcessor;
  double pCentral, delta;
  double *sStart, **deltaSurvived, **deltaLost;
  char **ElementName, **ElementType;
  int32_t *ElementOccurence;
  short **loserFound;
  long n_working_processors = n_processors - 1;
  double **lostParticles;
  char warningBuffer[1024];

  if (myid == 0) {
    printf("Started multi-particle  LMA algorithm\n");
    fflush(stdout);
  }

  nElem = nElements;
  nDelta = ((delta_positive_limit - delta_positive_start) + (delta_negative_start - delta_negative_limit)) / delta_step_size + 1;
  deltaStep = ((delta_positive_limit - delta_positive_start) + (delta_negative_start - delta_negative_limit)) / (nDelta - 1);
  ideltaCutover = (delta_negative_start - delta_negative_limit) / deltaStep + 0.5;
  nTotal = nElem * nDelta;
  if (nTotal % n_working_processors != 0) {
    snprintf(warningBuffer, 1024, "Parallel efficiency may be poor. %ld working processors, nDelta = %ld, nElem = %ld.",
             n_working_processors, nDelta, nElem);
    printWarning("momentum_aperture: The number of working processors does not evenly divide into the number of particles.",
                 warningBuffer);
    nEachProcessor = (nTotal / n_working_processors) + 1;
  } else {
    nEachProcessor = nTotal / n_working_processors;
  }

  if (myid == 0) {
    printf("nTotal = %" PRId64 ", n_working_processors = %ld, nDelta = %ld, deltaStep = %le, nElements = %ld, nEachProcessor = %" PRId64 "\n",
           nTotal, n_working_processors, nDelta, deltaStep, nElements, nEachProcessor);
    fflush(stdout);
  }

  /* allocate and initialize array for tracking */
  lostParticles = NULL;
  if (myid == 0)
    /* Master will need to retrieve all the particle data eventually */
    coord = (double **)czarray_2d(sizeof(**coord), nEachProcessor * n_working_processors, totalPropertiesPerParticle);
  else
    coord = (double **)czarray_2d(sizeof(**coord), nEachProcessor, totalPropertiesPerParticle);

  if (control->n_passes == 1)
    fireOnPass = 0;
  else
    fireOnPass = 1;

  setTrackingOmniWedgeFunction(NULL);
  if (startingCoord)
    memcpy(coord[0], startingCoord, sizeof(double) * 6);
  else
    memset(coord[0], 0, sizeof(**coord) * 6);
  coord[0][6] = 1;
  pCentral = run->p_central;
  if (verbosity > 1) {
    printf("Tracking fiducial particle\n");
    fflush(stdout);
  }
  delete_phase_references();
  reset_special_elements(beamline, RESET_INCLUDE_ALL & ~RESET_INCLUDE_RANDOM);
  code = do_tracking(NULL, coord, 1, NULL, beamline, &pCentral,
                     NULL, NULL, NULL, NULL, run, control->i_step,
                     FIRST_BEAM_IS_FIDUCIAL + (verbosity > 4 ? 0 : SILENT_RUNNING) + INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS, 1, 0, NULL, NULL, NULL, NULL, NULL);
  if (!code) {
    if (myid == 0)
      printf("Fiducial particle lost. Don't know what to do.\n");
    bombElegant(NULL, NULL);
  }
  if (myid == 0) {
    printf("Fiducial particle tracked.\n");
    fflush(stdout);
  }

  MPI_Barrier(MPI_COMM_WORLD);
  printf("Fiducalization completed (2).\n");
  fflush(stdout);

  if (myid != 0) {
    for (ip = 0; ip < nEachProcessor; ip++)
      coord[ip][6] = -2;
    for (ip = 0; ip < nEachProcessor; ip++) {
      if (startingCoord)
        memcpy(coord[ip], startingCoord, sizeof(**coord) * 6);
      else
        memset(coord[ip], 0, sizeof(**coord) * 6);
      coord[ip][6] = myid - 1 + ip * n_working_processors;
      /* coord[ip][6] = (myid-1)*nEachProcessor + ip; */
      if (coord[ip][6] >= nTotal) {
        /* Don't track more buffer particles than needed */
        coord[ip][6] = -1;
        nEachProcessor = ip + 1;
      }
    }
    setTrackingOmniWedgeFunction(momentumOffsetFunctionOmni);
    printf("Tracking\n");
    fflush(stdout);
    nLeft = do_tracking(NULL, coord, nEachProcessor, NULL, beamline, &pCentral,
                        NULL, NULL, NULL, NULL, run, control->i_step,
                        FIDUCIAL_BEAM_SEEN + FIRST_BEAM_IS_FIDUCIAL + SILENT_RUNNING + INHIBIT_FILE_OUTPUT + MOMENTUM_APERTURE_TRACKING_FLAGS,
                        control->n_passes, 0, NULL, NULL, NULL, NULL, NULL);
    nLost = nEachProcessor - nLeft;
    setTrackingOmniWedgeFunction(NULL);
#  if MPI_DEBUG
    printf("Done tracking nLeft = %" PRId64 ", nLost = %" PRId64 "\n", nLeft, nLost);
    fflush(stdout);
#  endif
  } else
    nLeft = 0;

  printf("Waiting for tracking to complete\n");
  fflush(stdout);

#  ifdef DEBUG
  if (myid != 0) {
    FILE *fpdeb;
    long ip;
    char s[1024];
    snprintf(s, 1024, "mmapDebug%04d.sdds", myid);
    fpdeb = fopen(s, "w");
    fprintf(fpdeb, "SDDS1\n");
    fprintf(fpdeb, "&column name=x type=double units=m &end\n");
    fprintf(fpdeb, "&column name=xp type=double &end\n");
    fprintf(fpdeb, "&column name=y type=double units=m &end\n");
    fprintf(fpdeb, "&column name=yp type=double &end\n");
    fprintf(fpdeb, "&column name=s type=double units=m &end\n");
    fprintf(fpdeb, "&column name=delta type=double &end\n");
    fprintf(fpdeb, "&column name=particleID type=long &end\n");
    fprintf(fpdeb, "&column name=isLost type=short &end\n");
    fprintf(fpdeb, "&data mode=ascii &end\n");
    fprintf(fpdeb, "%" PRId64 "\n", nEachProcessor);
    for (ip = 0; ip < nEachProcessor; ip++) {
      fprintf(fpdeb, "%e %e %e %e %e %e %ld %d\n",
              coord[ip][0], coord[ip][1], coord[ip][2], coord[ip][3],
              coord[ip][4], coord[ip][5], (long)coord[ip][6],
              ip >= nLeft ? 1 : 0);
    }
    fclose(fpdeb);
    fpdeb = NULL;
    fclose(fpoffset);
    fpoffset = NULL;
  }
#  endif

  MPI_Barrier(MPI_COMM_WORLD);

  /* gather lost particle data to master */
  gatherLostParticles(&lostParticles, &nLost, coord, nLeft, n_processors, myid);
  printf("Lost-particle gather done\n");
  fflush(stdout);

#  ifdef DEBUG
  if (myid == 0) {
    FILE *fpdeb;
    long ip;
    char s[1024];
    snprintf(s, 1024, "mmapDebug%04d.sdds", myid);
    fpdeb = fopen(s, "w");
    fprintf(fpdeb, "SDDS1\n");
    fprintf(fpdeb, "&column name=x type=double units=m &end\n");
    fprintf(fpdeb, "&column name=xp type=double &end\n");
    fprintf(fpdeb, "&column name=y type=double units=m &end\n");
    fprintf(fpdeb, "&column name=yp type=double &end\n");
    fprintf(fpdeb, "&column name=s type=double units=m &end\n");
    fprintf(fpdeb, "&column name=p type=double &end\n");
    fprintf(fpdeb, "&column name=particleID type=long &end\n");
    fprintf(fpdeb, "&data mode=ascii &end\n");
    fprintf(fpdeb, "%" PRId64 "\n", nLost);
    for (ip = 0; ip < nLost; ip++) {
      fprintf(fpdeb, "%e %e %e %e %e %e %ld\n",
              lostParticles[ip][0], lostParticles[ip][1], lostParticles[ip][2], lostParticles[ip][3],
              lostParticles[ip][4], lostParticles[ip][5], (long)lostParticles[ip][6]);
    }
    fclose(fpdeb);
    fpdeb = NULL;
  }
#  endif

  if (myid == 0) {
    long slot;
    if (!SDDS_StartPage(&SDDSma, nElem) ||
        !SDDS_SetParameters(&SDDSma, SDDS_SET_BY_NAME | SDDS_PASS_BY_VALUE, "Step",
                            control->i_step, NULL)) {
      SDDS_SetError("Problem writing SDDS table (doMomentumApertureSearch)");
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
    }

    /* allocate arrays for storing data for negative and positive momentum limits for each element */
    deltaLost = (double **)czarray_2d(sizeof(**deltaLost), 2, nElem);
    deltaSurvived = (double **)czarray_2d(sizeof(**deltaSurvived), 2, nElem);
    sStart = (double *)tmalloc(sizeof(*sStart) * nElem);
    ElementName = (char **)tmalloc(sizeof(*ElementName) * nElem);
    ElementType = (char **)tmalloc(sizeof(*ElementType) * nElem);
    ElementOccurence = (int32_t *)tmalloc(sizeof(*ElementOccurence) * nElem);
    loserFound = (short **)czarray_2d(sizeof(**loserFound), 2, nElem);
    for (ie = 0; ie < nElem; ie++) {
      deltaLost[0][ie] = -DBL_MAX; /* will store negative-side limit */
      deltaLost[1][ie] = DBL_MAX;  /* will store positive-side limit */
      loserFound[0][ie] = loserFound[1][ie] = 0;
    }

    for (ip = 0; ip < nLost; ip++) {
      if (lostParticles[ip][6] < 0) {
        if (lostParticles[ip][6] == -2) {
          bombElegant("problem with lost particle accounting!", NULL);
        }
        /* buffer particle, ignore */
        continue;
      }
      idelta = ((long)lostParticles[ip][6]) % nDelta;
      ie = (lostParticles[ip][6] - idelta) / nDelta;
      if (ie < 0 || ie >= nElem)
        bombElegantVA("Lost-particle accounting error: element index is %ld, out of range [0, %ld]\n",
                      ie, nElem - 1);
      if (idelta < ideltaCutover) {
        delta = delta_negative_limit + idelta * deltaStep;
      } else {
        delta = delta_positive_start + (idelta - ideltaCutover) * deltaStep;
      }
      if (delta >= 0) {
        slot = 1;
        if (!loserFound[slot][ie] || delta < deltaLost[slot][ie]) {
          loserFound[slot][ie] = 1;
          deltaLost[slot][ie] = delta;
        }
      } else {
        slot = 0;
        if (!loserFound[slot][ie] || delta > deltaLost[slot][ie]) {
          loserFound[slot][ie] = 1;
          deltaLost[slot][ie] = delta;
        }
      }
      sStart[ie] = elementArray[ie]->end_pos;
      ElementName[ie] = elementArray[ie]->name;
      ElementType[ie] = entity_name[elementArray[ie]->type];
      ElementOccurence[ie] = elementArray[ie]->occurence;
    }
    for (ie = 0; ie < nElem; ie++) {
      deltaSurvived[0][ie] = deltaLost[0][ie] + deltaStep;
      deltaSurvived[1][ie] = deltaLost[1][ie] - deltaStep;
    }
    if (!SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementName, nElem, "ElementName") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, sStart, nElem, "s") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementType, nElem, "ElementType") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, ElementOccurence, nElem, "ElementOccurence") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaSurvived[1], nElem, "deltaPositive") ||
        !SDDS_SetColumn(&SDDSma, SDDS_SET_BY_NAME, deltaSurvived[0], nElem, "deltaNegative")) {
      SDDS_SetError("Problem writing SDDS table (doMomentumApertureSearch)");
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
    }
    if (!SDDS_WritePage(&SDDSma)) {
      SDDS_SetError("Problem writing SDDS table (doMomentumApertureSearch)");
      SDDS_PrintErrors(stderr, SDDS_VERBOSE_PrintErrors | SDDS_EXIT_PrintErrors);
    }
    if (!inhibitFileSync)
      SDDS_DoFSync(&SDDSma);

    free(ElementType);
    free(ElementName);
    free(ElementOccurence);
    free(elementArray);
    free(sStart);
    free_czarray_2d((void **)deltaLost, 2, nElem);
    free_czarray_2d((void **)deltaSurvived, 2, nElem);
    /* free_czarray_2d((void**)coord, nEachProcessor*n_working_processors, 7); */
  } else {
    free_czarray_2d((void **)coord, nEachProcessor, totalPropertiesPerParticle);
  }

  MPI_Barrier(MPI_COMM_WORLD);
#else
  bombElegant("This LMA method is only available in Pelegant.", NULL);
#endif
  return 1;
}

long determineTunesFromTrackingData(double *tune, double **turnByTurnCoord, long turns, double delta) {
  double amplitude[4], frequency[4], phase[4], dummy;

  if (PerformNAFF(&frequency[0], &amplitude[0], &phase[0],
                  &dummy, 0.0, 1.0, turnByTurnCoord[0], turns,
                  NAFF_MAX_FREQUENCIES | NAFF_FREQ_CYCLE_LIMIT | NAFF_FREQ_ACCURACY_LIMIT,
                  0.0, 1, 200, 1e-12, 0, 0) != 1) {
    printWarning("NAFF failed for tune analysis from tracking (x).", NULL);
    return 0;
  }

  if (PerformNAFF(&frequency[1], &amplitude[1], &phase[1],
                  &dummy, 0.0, 1.0, turnByTurnCoord[1], turns,
                  NAFF_MAX_FREQUENCIES | NAFF_FREQ_CYCLE_LIMIT | NAFF_FREQ_ACCURACY_LIMIT,
                  0.0, 1, 200, 1e-12, 0, 0) != 1) {
    printWarning("NAFF failed for tune analysis from tracking (xp).", NULL);
    return 0;
  }

  if (PerformNAFF(&frequency[2], &amplitude[2], &phase[2],
                  &dummy, 0.0, 1.0, turnByTurnCoord[2], turns,
                  NAFF_MAX_FREQUENCIES | NAFF_FREQ_CYCLE_LIMIT | NAFF_FREQ_ACCURACY_LIMIT,
                  0.0, 1, 200, 1e-12, 0, 0) != 1) {
    printWarning("NAFF failed for tune analysis from tracking (y).", NULL);
    return 0;
  }

  if (PerformNAFF(&frequency[3], &amplitude[3], &phase[3],
                  &dummy, 0.0, 1.0, turnByTurnCoord[3], turns,
                  NAFF_MAX_FREQUENCIES | NAFF_FREQ_CYCLE_LIMIT | NAFF_FREQ_ACCURACY_LIMIT,
                  0.0, 1, 200, 1e-12, 0, 0) != 1) {
    printWarning("NAFF failed for tune analysis from tracking (yp).", NULL);
    return 0;
  }

  tune[0] = adjustTuneHalfPlane(frequency[0], phase[0], phase[1]);
  tune[1] = adjustTuneHalfPlane(frequency[2], phase[2], phase[3]);
  return 1;
}

#if USE_MPI
void gatherLostParticles(double ***lostParticle, int64_t *nLost, double **coord, int64_t nSurvived, long n_processors, int myid)
/* gather lost particle data to the non-tracking master
   * For the master, we'll allocate a 2-D particle array and return it in *lostParticle. The size of the
   * array is (*nLost, totalPropertiesPerParticle).
   * For workers, coord is the 2-D particle tracking buffer, which has the lost particles 
   * sorted to the end, i.e,. from coord[nSurvived] on.
   */
{
  long work_processors = n_processors - 1;
  int root = 0, i, nItems, displs;
  int64_t my_nLost, *nLostCounts, nLost_total;

  MPI_Status status;
  nLostCounts = malloc(sizeof(*nLostCounts) * n_processors);

  if (myid == 0)
    my_nLost = 0;
  else
    my_nLost = *nLost;

  MPI_Gather(&my_nLost, 1, MPI_INT64_T, nLostCounts, 1, MPI_INT64_T, root, MPI_COMM_WORLD);
  MPI_Reduce(&my_nLost, &nLost_total, 1, MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
  if (myid == 0) {
    /* set up the displacement array and the number of elements that are received from each processor */
    nLostCounts[0] = 0;
    displs = 0;
    *lostParticle = (double **)czarray_2d(sizeof(double), nLost_total, totalPropertiesPerParticle);
    for (i = 1; i <= work_processors; i++) {
      /* gather information for lost particles */
      displs = displs + nLostCounts[i - 1];
      nItems = nLostCounts[i] * totalPropertiesPerParticle;
      if (nItems) {
        MPI_Recv(&(*lostParticle)[displs][0], nItems, MPI_DOUBLE, i, 102, MPI_COMM_WORLD, &status);
      }
    }
  } else {
    /* send information for lost particles */
    if (my_nLost)
      MPI_Send(&coord[nSurvived][0], my_nLost * totalPropertiesPerParticle, MPI_DOUBLE, root, 102, MPI_COMM_WORLD);
  }

  if (myid == 0)
    *nLost = nLost_total;
  free(nLostCounts);
}
#endif
