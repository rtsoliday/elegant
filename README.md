# elegant

**elegant (ELEctron Generation ANd Tracking)** is a tool for simulating particle accelerators, particularly useful at facilities like the Advanced Photon Source (APS). It helps model beam dynamics, track particles in 6D, and optimize accelerator parameters, making it vital for research and operations.

## Introduction to elegant

**elegant**, standing for ELEctron Generation ANd Tracking, is a 6-D accelerator simulation code developed by the Accelerator Operations and Physics Group at the Advanced Photon Source (APS), a facility under Argonne National Laboratory. It is designed to model and simulate particle accelerators, particularly synchrotron light sources, with capabilities extending to tracking particles in 6-dimensional phase space (x, x', y, y', s, δ), using matrices up to third order, canonical kick elements, and numerically integrated elements. The software is not standalone, relying on the SDDS (Self-Describing Data Sets) Toolkit for post-processing and data analysis, and supports multi-stage simulations, making it suitable for complex projects like start-to-end jitter analysis and top-up tracking.
The program’s philosophy emphasizes flexibility, encouraging users to leverage UNIX shell scripts and languages like Tcl/Tk for tailored outputs. It supports concurrent computing on multiple workstations, with complete backward compatibility to ensure existing input files remain functional. This makes **elegant** an essential tool for the design, operation, and upgrade of particle accelerators, particularly in research environments.

## Documentation

For comprehensive details and examples, please refer to the **[elegant User’s Manual](https://ops.aps.anl.gov/manuals/elegant_latest/elegant.pdf)**.
An [online forum](https://www3.aps.anl.gov/forums/elegant/) is available for support.

## Installation

Clone the repository and build the project:

```bash
git clone https://github.com/rtsoliday/SDDS.git
git clone https://github.com/rtsoliday/elegant.git
cd elegant
make -j
```

The top-level build automatically builds `Pelegant` when MPI compiler wrappers are found.  It also automatically builds the CUDA executables when a usable CUDA Toolkit is found, while keeping the ordinary CPU binaries available.  On a CUDA-capable build host, `make` installs:

```text
bin/Linux-x86_64/elegant
bin/Linux-x86_64/Pelegant
bin/Linux-x86_64-gpu/gpu-elegant
bin/Linux-x86_64-gpu/gpu-Pelegant
```

Use `make CUDA_AUTO=0 -j` for a CPU-only build, or force a specific CUDA compiler with `make HAVE_CUDA=1 NVCC=/usr/local/cuda-12.4/bin/nvcc -j`.  The CUDA executables target `CUDA_ARCH`, which defaults to `sm_86` (`sm_80` on Swing); set it to match the GPU, for example `make HAVE_CUDA=1 CUDA_ARCH=sm_120 -j`.  The optional `make gpu-elegant-all-sm -j` target builds one `gpu-elegant` for each architecture in `CUDA_ARCH_LIST` (default `sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120`) and installs them as `bin/Linux-x86_64-gpu/gpu-elegant-<sm>`, for example `gpu-elegant-sm_120`; it is not part of the default build.  `make gpu-Pelegant-all-sm -j` does the same for gpu-Pelegant (it needs MPI), installing `bin/Linux-x86_64-gpu/gpu-Pelegant-<sm>`; a single one is built with, for example, `make gpu-Pelegant-sm_90`.  A binary run on a card it has no code for falls back to the CPU in the default `auto` mode and stops in `required` mode.  gpu-Pelegant gives each worker rank the next GPU of its own node, so run one worker per GPU on each node (rank 0, the master, tracks no particles); `ELEGANT_GPU_DEVICE=<n>` puts every rank on device `n` instead, and `CUDA_VISIBLE_DEVICES` limits the GPUs the ranks see.  CUDA runtime controls and verification workflows are documented in [doc/CUDA_GPU_SUPPORT.md](doc/CUDA_GPU_SUPPORT.md).

On Linux, bundled GSL headers are found in `SDDS/gsl`. If the normal library
search does not find GSL, the build also checks `SDDS/lib/Linux-<architecture>`
and, for an SDDS checkout under EPICS `extensions/src`,
`extensions/lib/linux-<architecture>`. Explicit `GSL_LIB`, `GSLCBLAS_LIB`, and
GSL include overrides remain supported. Run `python3 -m unittest discover -s
tests -p test_gsl_build.py` to check discovery for the serial, MPI, and CUDA
Makefiles; fixtures and logs are retained in `tests/artifacts`.

## Usage

Run **elegant** with an appropriate input file:

```bash
./elegant your_input_file.ele
```

Output files are generated in SDDS format and can be post-processed with the SDDS Toolkit.

## Regression baselines

`src/gpu/scripts/elegant_test_regression.py` creates a durable set of outputs from the
serial tests in an `elegantTestSet` SVN working copy. It exports each test to a
disposable directory, so the SVN checkout and its `reference` directories are
never modified. The working copy must be clean, and candidate comparisons must
use the same SVN URL and revision as the baseline.

Create a baseline with a known-good build:

```bash
python3 src/gpu/scripts/elegant_test_regression.py baseline \
  --test-set /path/to/elegantTestSet \
  --elegant ./bin/Linux-x86_64/elegant \
  --output /path/to/elegant-baseline-2026.3.0 \
  --jobs 8
```

Run the same tests with a future build and compare the results:

```bash
python3 src/gpu/scripts/elegant_test_regression.py compare \
  --test-set /path/to/elegantTestSet \
  --baseline /path/to/elegant-baseline-2026.3.0 \
  --elegant /path/to/future/elegant \
  --output /path/to/elegant-candidate-2027.1.0 \
  --jobs 8
```

For the graphical launcher, run:

```bash
python3 src/gpu/scripts/elegant_test_regression.py gui
```

The GUI opens on **Benchmark cycle**, with the original launcher on the
**Manual launcher** tab. Benchmark cycle uses `src/gpu/test-set` by default and
runs selected cases against a built CPU executable and a built candidate GPU
executable. A prior GPU executable or completed artifact is optional. Complete
CPU artifacts can also be reused. Each cycle uses a new directory under
`benchmark-results`; `workflow.json` records its inputs, commands, overrides,
and stage status, while `workflow.log` saves console output. The **Stop safely**
button stops the active test process and keeps completed artifacts and partial
logs.

**Quick Check** runs each case once without a warm-up and checks candidate GPU
activity and output significance against CPU output and, when supplied, prior
GPU output. Its times are informational. **Timed Guard** runs one warm-up and
five measurements per case with serial jobs, including the suite's extra
samples for noisy cases. A prior GPU run enables the existing 5% per-case and
2% suite slowdown guards. Without a prior run, timing remains informational.
Speedup targets are optional; select them explicitly to apply the suite's
speedup requirement to those cases. Advanced controls can override those
performance limits and the GPU significance screen for a cycle. The raw
SDDS comparison remains exact, and the suite defaults are unchanged. Reused
artifacts must match the suite and cases; timed reuse also requires matching
sampling settings and hardware identity.

`src/gpu/feature-set` holds 305 small parity cases, one GPU feature or fallback
each, with no timing role; see its `README.md`. Add `--include-extra-decks
--correctness-only` to a `baseline` of `src/gpu/test-set` to also run the extra
fallback and variant decks in its case folders.

The comparison exits with status 0 only when every test runs successfully and
the output file sets and contents match. SDDS data and schema are compared
exactly by default; volatile run metadata (`SVNVersion`, CPU and elapsed time,
and memory usage) is ignored. Added, missing, and changed files are reported in
`comparison.txt`, with full manifests, logs, and candidate outputs retained for
review. Use `--absolute-tolerance` or `--relative-tolerance` only when a
numerical change has been explicitly accepted. Pass test directory names after
the `baseline` options to make a smaller focused baseline first. The runner
uses up to eight concurrent tests by default. Every individual test has a hard
15-minute limit; timed-out processes are terminated and listed in
`timed_out_tests.txt`, the JSON manifest, and the individual test log.

## Contributing

Contributions, bug reports, and suggestions are welcome. Please open an issue or submit a pull request with your improvements.

## Citation

If you use **elegant** in your research, please cite:

> M. Borland, “elegant: A Flexible SDDS-Compliant Code for Accelerator Simulation,” Advanced Photon Source LS-287, September 2000.

## Authors
- Michael Borland
- Bob Soliday
- Yusong Wang
- Aimin Xiao
- Hairong Shang
- Nikita Kuklev
- Joe Calvey
- Yipeng Sun
- Louis Emery
- Xuesong Jiao
- Vadim Sajaev

## Acknowledgments
This project is developed and maintained by **[Accelerator Operations & Physics](https://www.aps.anl.gov/Accelerator-Operations-Physics)** at the **Advanced Photon Source** at **Argonne National Laboratory**.

For more details, visit the official **[SDDS documentation](https://www.aps.anl.gov/Accelerator-Operations-Physics/Documentation)**.
