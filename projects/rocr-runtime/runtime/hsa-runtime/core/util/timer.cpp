////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2020, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/util/timer.h"

#include <atomic>
#include <mutex>

namespace rocr {
namespace timer {

accurate_clock::init::init() {
  freq = os::AccurateClockFrequency();
  accurate_clock::period_ns = 1e9 / double(freq);
}

namespace {

// One correlated reading of the accurate clock and the fast clock.
struct ClockSample {
  double seconds;              // accurate clock, in seconds
  fast_clock::raw_rep raw;     // fast clock, in raw ticks
  double uncertainty;          // width of the bracket around the raw reading, in seconds
};

// Reads the fast clock bracketed by two accurate clock readings and keeps the
// tightest of a few attempts. This protects against a thread switch landing
// between the readings.
ClockSample TakeSample() {
  const double accurate_period = 1.0 / double(os::AccurateClockFrequency());
  ClockSample best = {0.0, 0, 1e30};
  for (int i = 0; i < 5; i++) {
    const uint64_t t0 = os::ReadAccurateClock();
    std::atomic_signal_fence(std::memory_order_acq_rel);
    const fast_clock::raw_rep r = fast_clock::raw_now();
    std::atomic_signal_fence(std::memory_order_acq_rel);
    const uint64_t t1 = os::ReadAccurateClock();
    const double width = double(t1 - t0) * accurate_period;
    if (width < best.uncertainty) {
      best.seconds = (double(t0) + double(t1 - t0) * 0.5) * accurate_period;
      best.raw = r;
      best.uncertainty = width;
    }
  }
  return best;
}

// The reading taken when the library was loaded. Calibration measures the fast
// clock against the accurate clock over the time elapsed since this anchor.
ClockSample anchor = {0.0, 0, 0.0};
bool anchor_valid = false;

std::mutex& CalibrationLock() {
  static std::mutex lock;
  return lock;
}

// Shortest interval the fast clock is measured over. The readings at each end
// are good to well under a microsecond, so this bounds the frequency error to
// the order of 1e-4, the same as the fixed one millisecond windows used before.
const double kMinBaselineSeconds = 1e-3;

}  // namespace

// Records the anchor reading. This used to calibrate the fast clock by spinning
// on the accurate clock for ten one-millisecond windows, which every process
// that loads the runtime paid before reaching main(), whether or not it ever
// waited on a signal. The elapsed time needed for calibration is now simply the
// time between loading the library and first using the clock.
fast_clock::init::init() {
  std::lock_guard<std::mutex> guard(CalibrationLock());
  if (!anchor_valid) {
    anchor = TakeSample();
    anchor_valid = true;
  }
}

// Calibrates the fast clock using the accurate clock. Called on first use.
double fast_clock::calibrate() {
  std::lock_guard<std::mutex> guard(CalibrationLock());
  double period = period_ps.load(std::memory_order_relaxed);
  if (period != 0.0) return period;

  // Reached before this file's static initializers ran: start the baseline now.
  if (!anchor_valid) {
    anchor = TakeSample();
    anchor_valid = true;
  }

  // In the usual case the runtime has been initializing for milliseconds and
  // this loop takes a single reading. Otherwise spin out the rest of the
  // baseline, as the old load-time calibration always did.
  ClockSample end;
  do {
    end = TakeSample();
  } while ((end.seconds - anchor.seconds < kMinBaselineSeconds) || (end.raw <= anchor.raw));

  fast_clock::freq = double(end.raw - anchor.raw) / (end.seconds - anchor.seconds);
  period = 1e12 / fast_clock::freq;
  period_ps.store(period, std::memory_order_relaxed);
  return period;
}

double accurate_clock::period_ns;
accurate_clock::raw_frequency accurate_clock::freq;
accurate_clock::init accurate_clock::accurate_clock_init;

std::atomic<double> fast_clock::period_ps(0.0);
fast_clock::raw_frequency fast_clock::freq;
fast_clock::init fast_clock::fast_clock_init;
}   //  namespace timer
}   //  namespace rocr
