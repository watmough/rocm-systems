/*
 * Startup time benchmark for ROCm/HIP initialization.
 *
 * Measures the wall-clock time cost of linking to and initializing
 * the ROCr runtime, comparing:
 *   - Normal mode: GPU topology discovery runs during hsa_init()
 *   - Deferred mode (HSA_DEFER_INIT=1): GPU topology runs on first
 *     GPU-dependent operation
 *
 * Usage:
 *   startup_benchmark [--iterations N] [--deferred]
 *
 * Without --deferred, runs hsa_init() normally and measures the full
 * startup time including GPU topology discovery.
 *
 * With --deferred, sets HSA_DEFER_INIT=1 before loading the runtime,
 * so hsa_init() returns early and GPU topology is deferred.
 */

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <hsa/hsa.h>

static double measure_init(bool deferred) {
  // Set env var before loading the runtime
  if (deferred) {
    setenv("HSA_DEFER_INIT", "1", 1);
  } else {
    unsetenv("HSA_DEFER_INIT");
  }

  auto start = std::chrono::steady_clock::now();

  hsa_status_t status = hsa_init();

  auto end = std::chrono::steady_clock::now();
  double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

  if (status != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "hsa_init() returned %d\n", (int)status);
  }

  // hsa_shut down to avoid leaking resources across iterations
  hsa_shut_down();

  return elapsed_ms;
}

int main(int argc, char** argv) {
  bool deferred = false;
  int iterations = 10;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--deferred") == 0) {
      deferred = true;
    } else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
      iterations = atoi(argv[++i]);
    }
  }

  printf("=== ROCm/HIP Startup Time Benchmark ===\n");
  printf("Iterations: %d\n", iterations);
  printf("Mode: %s\n", deferred ? "Deferred (HSA_DEFER_INIT=1)" : "Normal (GPU topology during hsa_init())");
  printf("\n");

  // Warm-up: first hsa_init() can be slow due to dlopen of libhsakmt
  // so we do a warm-up iteration
  measure_init(deferred);

  // Measure iterations
  std::vector<double> times;
  times.reserve(iterations);
  for (int i = 0; i < iterations; i++) {
    double ms = measure_init(deferred);
    times.push_back(ms);
  }

  // Compute stats
  double sum = 0.0, min_val = times[0], max_val = times[0];
  for (double t : times) {
    sum += t;
    if (t < min_val) min_val = t;
    if (t > max_val) max_val = t;
  }
  double avg = sum / iterations;

  printf("Results (%.3f ms average):\n", avg);
  printf("  min: %.3f ms\n", min_val);
  printf("  max: %.3f ms\n", max_val);
  printf("  avg: %.3f ms\n", avg);

  // If running normal mode, also try deferred and compare
  if (!deferred) {
    printf("\n");

    // Warm-up deferred mode
    measure_init(true);

    std::vector<double> deferred_times;
    deferred_times.reserve(iterations);
    for (int i = 0; i < iterations; i++) {
      double ms = measure_init(true);
      deferred_times.push_back(ms);
    }

    double d_sum = 0.0, d_min = deferred_times[0], d_max = deferred_times[0];
    for (double t : deferred_times) {
      d_sum += t;
      if (t < d_min) d_min = t;
      if (t > d_max) d_max = t;
    }
    double d_avg = d_sum / iterations;

    printf("Comparison (with HSA_DEFER_INIT=1):\n");
    printf("  min: %.3f ms\n", d_min);
    printf("  max: %.3f ms\n", d_max);
    printf("  avg: %.3f ms\n", d_avg);

    double saved = avg - d_avg;
    double pct = (saved / avg) * 100.0;
    printf("\n");
    printf("GPU topology cost: %.3f ms (%.1f%% of normal mode)\n", saved, pct);
  }

  return 0;
}
