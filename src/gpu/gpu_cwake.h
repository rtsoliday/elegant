#ifndef GPU_CWAKE_H
#define GPU_CWAKE_H

#include "gpu_base.h"

#ifdef __cplusplus
extern "C" {
#endif

void gpu_track_through_cwake(long np, void *cwakeData, double *PoInput,
                             void *run, long iPass, void *charge);
long gpu_cwake_bunched_mode_action(long np, void *cwakeData, void *charge);
#if USE_MPI
void gpu_track_through_cwake_mpi(long np, void *cwakeData, double *PoInput, void *run, long i_pass, void *charge);
#endif
long gpu_mpi_one_bunch_on_device(long elementType, long bunchedBeamMode, long nParticles,
                                 double **part, long *idSlotsPerBunch);

#ifdef __cplusplus
}
#endif

#endif
