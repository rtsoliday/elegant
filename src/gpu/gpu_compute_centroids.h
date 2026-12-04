#ifndef GPU_COMPUTE_CENTROIDS_H
#define GPU_COMPUTE_CENTROIDS_H

#include "gpu_base.h"

#ifdef __cplusplus
extern "C" {
#endif

void gpu_compute_centroids(double *centroid, long n_part);
void gpu_accumulate_beam_sums(void *sums, long n_part, double p_central, double mp_charge,
                              double *timeValue, double tMin, double tMax,
                              int64_t startPID, int64_t endPID, unsigned long flags);
long gpu_reductions_enabled(long nParticles);
long gpu_beam_sums_enabled(long nParticles, unsigned long flags);
long gpu_distributed_beam_sums_enabled(void *sums, long n_part, double *timeValue,
                                       double tMin, double tMax, int64_t startPID,
                                       int64_t endPID, unsigned long flags);
void gpu_distributed_beam_sums_first(long n_part, double p_central, double *centroidSum,
                                     long *count, double *spinCentroidSum, double *minValue,
                                     double *maxValue, double *maxAbs);
void gpu_distributed_beam_sums_centered(long n_part, double p_central, const double *centroid,
                                        unsigned long flags, double *Sij);
void gpu_verify_distributed_beam_sums(const char *label, const double *cpu, const double *gpu,
                                      long n, double scale, const double *absScale);

#ifdef __cplusplus
}
#endif

#endif
