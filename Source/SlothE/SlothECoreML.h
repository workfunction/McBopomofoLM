// Core ML backends for McBopomofoLM v2: both SlothE models run ONLY with
// Core ML on the Apple Neural Engine (compute units CPU_AND_NE). There is no
// CPU fallback: a model that is missing, fails to load, or is not placed on
// the ANE counts as "no model" and the input method behaves like stock
// McBopomofo (encoder) or encoder-only (decoder).
//
// Core ML falls back to the CPU silently when an ANE compile fails, so
// placement is verified after load, per function:
//   * MLComputePlan: the share of each function's estimated cost that is on
//     the Neural Engine must be >= 99% (encoder; measures 100%) or >= 80%
//     (decoder; measures 85.6-94.9%, the rest is the token-id gather);
//   * a latency probe (median of 5 warm predictions of the smallest function)
//     must be under the model's limit (encoder 10 ms, decoder 15 ms; ANE
//     measures ~1 and ~3 ms, a decoder CPU fallback 18+ ms).
// The ANE compile cache follows the model files (path plus file identity), not
// the executable, so the first load of a new model copy compiles (encoder
// ~30 s, decoder ~40 s); see the model store in SlothEEngine.h.

#ifndef SOURCE_SLOTHE_SLOTHECOREML_H_
#define SOURCE_SLOTHE_SLOTHECOREML_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "SlothEDecoder.h"
#include "SlothEEngine.h"

namespace McBopomofoSlothE {

// kCPUOnly: tests only. kCPUAndGPU: a next-token function whose Neural Engine compile failed (macOS 26, below).
enum class ComputeUnits { kCPUAndNeuralEngine, kCPUOnly, kCPUAndGPU };

struct CoreMLLoadInfo {
  bool ok = false;           // loaded AND on the ANE
  std::string reason;        // fixed token: ok, macos, missing, load_error, not_on_ane, probe_slow, ...
  std::string detail;        // error text (file names only, never typed text)
  double loadMs = 0;         // all functions (includes the ANE compile when the cache is cold)
  std::vector<std::pair<std::string, double>> functionLoadMs;
  double aneCostPercent = -1;  // lowest over the functions; -1 = MLComputePlan unavailable
  std::vector<std::pair<std::string, double>> functionANEPercent;  // per function, as measured
  double planMs = 0;
  double probeMs = -1;
  bool planChecked = false;
  std::string unit;        // where it runs when ok: "" = the Neural Engine, "gpu" = the GPU fallback (v3.4r)
  // v3.4r: the Neural Engine attempt when the GPU fallback was tried: its reason (load_error), how long Core ML took
  // to refuse it, and Core ML's error text. loadMs then covers both attempts.
  std::string aneFailure;
  double aneFailureMs = 0;
  std::string aneFailureDetail;
  // v3.4r (§27.6): no Neural Engine attempt was made: Core ML refused this function there before, on this OS build and
  // model set (CoreMLLoadOptions::nextANEKnownRefusal), so it went to the GPU at once. R line: ane=skipped(known_refusal).
  bool aneSkippedKnownRefusal = false;
  // v3.4r, install (every function): the next-token functions not on the Neural Engine, one ASCII entry each, e.g.
  // "n32:gpu(ane=load_error:812;probe=4.44)" (the GPU fallback) or "n64:none(probe_slow)" (not used); the R line
  // appends them to fn_ane_pct.
  std::vector<std::string> nextNotOnANE;
};

struct CoreMLLoadOptions {
  ComputeUnits units = ComputeUnits::kCPUAndNeuralEngine;
  // Placement gate (v2.1): share of each function's estimated cost that
  // MLComputePlan puts on the Neural Engine. Measured: encoder 100% (every
  // function), decoder 85.6-94.9% (the rest is the token-id gather). Below
  // the gate = the model is not used.
  double minEncoderANECostPercent = 99.0;
  double minDecoderANECostPercent = 80.0;
  double encoderProbeLimitMs = 10.0;
  double decoderProbeLimitMs = 15.0;
  std::function<void(const std::string&)> progress;  // human-readable lines (install)
  // v2.1 decoder: functions (sequence lengths) loaded up front; empty = all
  // (install). Others load lazily on first need through runLater (the
  // runtime's background load queue) and report through onLazyLoad.
  std::vector<size_t> decoderLengthsAtLoad;
  std::function<void(std::function<void()>)> runLater;
  std::function<void(size_t, const CoreMLLoadInfo&)> onLazyLoad;
  // v3.1b next-token functions n{T}: lazy only (install: all); reported here.
  std::function<void(size_t, const CoreMLLoadInfo&)> onLazyNextLoad;
  ComputeUnits lazyUnits = ComputeUnits::kCPUAndNeuralEngine;  // tests: kCPUOnly
  // v3.4r (reports/ane26.md): on macOS 26 the Neural Engine compiler fails n32 / n64 / n96 (batch 1 with the chunked
  // GDN recurrence) and Core ML refuses the load (load_error). Such a next-token function is then loaded with
  // CPU_AND_GPU, without the placement gate, and used if its latency probe is under this limit (measured 4.4-6.5 ms;
  // the correction window waits 50 ms). Only Core ML refusing the Neural Engine load itself falls back (Sol r56): a
  // model that loaded but whose inputs or probe prediction failed, a silent CPU fallback, a placement or a slow probe
  // on the Neural Engine is reported as before. The t functions never fall back.
  bool nextGPUFallback = true;
  double nextGPUProbeLimitMs = 25.0;
  // v3.4r (§27.6): Core ML can take from seconds to minutes to refuse (macOS 26: 55 s, 105 s, once 27 min), at every
  // start. The runtime remembers a refusal per (OS build, model set, function) across restarts:
  //   nextANEKnownRefusal(T) true = skip the Neural Engine attempt of n{T} and load it on the GPU at once;
  //   onNextANERefusal(T, ms, detail) = Core ML returned no model for n{T} on the Neural Engine (a lazy load, or the
  //   eager pass's precompile). Only that: a probe or input failure, a placement or a slow probe is never reported.
  std::function<bool(size_t)> nextANEKnownRefusal;
  std::function<void(size_t, double, const std::string&)> onNextANERefusal;
  // v3.4r (§27.6): where the lazy loads of the next-token functions run (the runtime's own serial queue, so an n{T}
  // Neural Engine attempt never holds up a t{T} load on runLater's queue). Empty = runLater.
  std::function<void(std::function<void()>)> runLaterNext;
  // v2.1.1: re-checks the decoder files (size + sha256) right before every
  // lazy load; false = the function is marked failed (reason "integrity") and
  // Core ML never sees the files.
  std::function<bool(std::string*)> verifyBeforeLazyLoad;
};

// enc25m.mlmodelc (functions L8/L16/L32/L64/L256) + enc25m_embed_f16.bin.
std::unique_ptr<EncoderBackend> LoadCoreMLEncoder(const std::string& resourceDir,
                                                  const CoreMLLoadOptions& options,
                                                  CoreMLLoadInfo* info);
// dec60m.mlmodelc (functions t16/t32/t64/t96, batch 3): loads
// options.decoderLengthsAtLoad (empty = all); the others lazily, see above.
std::unique_ptr<DecoderBackend> LoadCoreMLDecoder(const std::string& resourceDir,
                                                  const CoreMLLoadOptions& options,
                                                  CoreMLLoadInfo* info);
// dec_tokenizer.json -> tokenizer, <bos>, <pad>.
std::shared_ptr<BpeTokenizer> LoadDecoderTokenizer(const std::string& resourceDir,
                                                   int32_t* bos, int32_t* pad,
                                                   std::string* error);

// Monotonic nanoseconds of the most recent prediction of either model (0 = never).
uint64_t LastModelUseNanoseconds();
uint64_t MonotonicNanoseconds();
// Test hook (v3.4n): the next `count` placement checks (MLComputePlan) fail as if Core ML had failed them.
void SetPlanFailuresForTesting(int count);
#if DEBUG
// Test hooks (v3.4r; Debug builds only, Sol r56): the next `count` loads of a next-token function on `units` fail at
// `fault`: kModelLoad = Core ML refuses the load, as the macOS 26 compiler does for n32 / n64 / n96 (exercises the GPU
// fallback on any OS); kInputs = the input arrays cannot be made; kProbe = the latency probe's predictions fail.
// One pending fault per compute unit.
enum class NextLoadFault { kModelLoad, kInputs, kProbe };
void SetNextLoadFaultsForTesting(ComputeUnits units, NextLoadFault fault, int count);
// = SetNextLoadFaultsForTesting(kCPUAndNeuralEngine, kModelLoad, count)
void SetNextANELoadFailuresForTesting(int count);
// v3.4r (§27.6): the count still pending for `units` (0 = none); a test proves a load made no attempt on `units`.
// A kModelLoad fault on the Neural Engine is also taken by the eager pass's precompile of a next-token function.
int PendingNextLoadFaultsForTesting(ComputeUnits units);
// v3.4r (§27.6): the next `count` loads of a next-token function on `units` sleep `seconds` first (inside the load's
// own timing), as a slow Neural Engine refusal does. PendingNextLoadDelaysForTesting: how many are left.
// The n delay also applies to the eager pass's precompile of a next-token function (a test sees the attempt start).
void SetNextLoadDelayForTesting(ComputeUnits units, double seconds, int count);
int PendingNextLoadDelaysForTesting(ComputeUnits units);
// Sol r58: the next `count` eager precompiles of a t function fail (as a Core ML refusal); the next `count` lazy t loads
// sleep `seconds` before loading (PendingNextTLoadDelaysForTesting: how many are left).
void SetNextTPrecompileFailuresForTesting(int count);
void SetNextTLoadDelayForTesting(double seconds, int count);
int PendingNextTLoadDelaysForTesting();
#endif

}  // namespace McBopomofoSlothE

#endif  // SOURCE_SLOTHE_SLOTHECOREML_H_
