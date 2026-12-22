/* file: fast_orbit_feedback.nl
 * purpose: namelist definition for fast orbit feedback (FOFB) simulation
 *
 * The command models fast orbit feedback combined with realistic beam
 * dynamics.  Each FOFB iteration tracks the beam for passes_between_updates
 * turns (accumulating each BPM's turn-by-turn position through a digital IIR
 * filter to form a "tick" readout), computes steering-corrector setpoint
 * changes from a response (inverse) matrix through a per-actuator-class PID
 * controller, and lets the physically applied kick evolve turn-by-turn toward
 * the new setpoint through a per-actuator z-transform step response.
 * run_control->n_passes is NO LONGER used by FOFB: the fast update cadence is
 * passes_between_updates (required), and the slow RF-frequency loop updates
 * every frequency_update_multiplier fast iterations.  The number of FOFB iterations is
 * run_control->n_steps.
 *
 * The forward steering response matrix is built analytically by default (or by
 * tweaking correctors against computed closed orbits when
 * use_response_from_computed_orbits is set).  It may instead be LOADED from an
 * SDDS file with response[0] (horizontal) and/or response[1] (vertical), in the
 * layout &correction_matrix_output writes (a BPMName string column plus one
 * double column per corrector, matched BY NAME; see fofbLoadResponseMatrix).  A
 * loaded matrix is inverted internally, so no inverse-matrix loading is
 * provided.  response_output[0]/[1] write the forward matrix FOFB computes (same
 * layout) so it can be inspected or reloaded.  Loading applies to the steering
 * correctors only; the RF-frequency and RF-phase actuators remain analytic.
 *
 * See fast_orbit_feedback.c for the implementation.
 */
#include "namelist.h"

#namelist fast_orbit_feedback static
    STRING response[4] = {NULL, NULL, NULL, NULL};
    STRING response_output[4] = {NULL, NULL, NULL, NULL};
    STRING svd_value_output[2] = {NULL, NULL};
    STRING svd_mode_output[2] = {NULL, NULL};
    long fixed_length_matrix = 0;
    long use_response_from_computed_orbits = 0;
    double closed_orbit_accuracy = 1e-12;
    double closed_orbit_accuracy_requirement = 1e-7;
    long closed_orbit_iterations = 40;
    double closed_orbit_iteration_fraction = 0.9;
    double closed_orbit_fraction_multiplier = 1.05;
    double closed_orbit_multiplier_interval = 5;
    long closed_orbit_tracking_turns = 0;
    long keep_largest_SVs = 0;
    long remove_smallest_SVs = 0;
    double minimum_SV_ratio = 0;
    double Tikhonov_relative_alpha = 0;
    long Tikhonov_n = -1;
    double steering_Kp = 0;
    double steering_Ki = 1;
    double steering_Kd = 0;
    double frequency_Kp = 0;
    double frequency_Ki = 0;
    double frequency_Kd = 0;
    double corrector_limit = 0;
    double frequency_limit = 0;
    double frequency_response_scale = 0;
    long anti_windup = 1;
    long reset_filters_each_step = 0;
    double bpm_noise = 0;
    double bpm_noise_cutoff = 0;
    STRING bpm_noise_distribution = "gaussian";
    long include_rf_frequency = 0;          /* 0 off, 1 separate slow loop, 2 column of the fast matrix */
    long include_rf_phase = 0;
    double rf_phase_Kp = 0;
    double rf_phase_Ki = 0;
    double rf_phase_Kd = 0;
    double rf_phase_limit = 0;
    long clamp_filter_at_limit = 0;        /* 1: clamp actuator-filter output at the actuator limit */
    double corrector_resolution = 0;        /* rad; fallback for correctors with no steering_element resolution */
    double frequency_resolution = 0;        /* Hz */
    double rf_phase_resolution = 0;         /* deg */
    double rf_phase_response_scale = 0;
    long passes_between_updates = 0;
    long frequency_update_multiplier = 1;
    long subtract_dispersion = 0;
    STRING bpm_filter_file = NULL;
    STRING steering_filter_file = NULL;
    STRING rf_phase_filter_file = NULL;
    STRING frequency_filter_file = NULL;
    STRING frequency_bpm_filter_file = NULL;
    STRING output = NULL;
    long flush_interval = 100;
    long center_on_orbit = 0;
    long center_momentum_also = 1;
    long offset_by_orbit = 0;
    long offset_momentum_also = 1;
    long verbosity = 1;
#end
