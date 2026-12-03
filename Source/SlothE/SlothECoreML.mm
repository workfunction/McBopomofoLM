// Core ML backends for McBopomofoLM v2 (ANE only). See SlothECoreML.h.

#import "SlothECoreML.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

namespace McBopomofoSlothE {

namespace {

std::atomic<uint64_t> gLastUse{0};
// Test hook (v3.4n): the next N placement checks (MLComputePlan) fail as if Core ML had failed them.
std::atomic<int> gPlanFailuresToInject{0};

// v3.4r test hook (Debug builds only, Sol r56): a pending fault per compute unit for the next next-token loads. In a
// Release build TakeNextFault is the constant kNoNextFault: no state, no setter, nothing to consume.
enum NextFault : int { kNoNextFault = -1, kFaultModelLoad, kFaultInputs, kFaultProbe };
#if DEBUG
static_assert(kFaultModelLoad == static_cast<int>(NextLoadFault::kModelLoad) &&
                  kFaultInputs == static_cast<int>(NextLoadFault::kInputs) && kFaultProbe == static_cast<int>(NextLoadFault::kProbe),
              "NextFault mirrors NextLoadFault");
std::mutex gNextFaultMutex;
std::map<int, std::pair<int, int>> gNextFaults;  // units -> (NextLoadFault, count)

int TakeNextFault(ComputeUnits units) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  auto it = gNextFaults.find(static_cast<int>(units));
  if (it == gNextFaults.end() || it->second.second <= 0) {
    return kNoNextFault;
  }
  --it->second.second;
  return it->second.first;
}

// §27.6: the eager pass's precompile takes only a pending kModelLoad fault (a probe or input fault waits for a load).
bool TakeNextModelLoadFault(ComputeUnits units) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  auto it = gNextFaults.find(static_cast<int>(units));
  if (it == gNextFaults.end() || it->second.second <= 0 || it->second.first != kFaultModelLoad) {
    return false;
  }
  --it->second.second;
  return true;
}

std::map<int, std::pair<double, int>> gNextDelays;  // units -> (seconds, count), under gNextFaultMutex

double TakeNextDelay(ComputeUnits units) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  auto it = gNextDelays.find(static_cast<int>(units));
  if (it == gNextDelays.end() || it->second.second <= 0) {
    return 0;
  }
  --it->second.second;
  return it->second.first;
}

// Sol r58: the eager pass's precompile of a t function fails; a lazy t load sleeps first.
int gTPrecompileFailures = 0;                // under gNextFaultMutex
std::pair<double, int> gTLoadDelay {0, 0};  // (seconds, count), under gNextFaultMutex

bool TakeTPrecompileFailure() {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  if (gTPrecompileFailures <= 0) {
    return false;
  }
  --gTPrecompileFailures;
  return true;
}

double TakeTLoadDelay() {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  if (gTLoadDelay.second <= 0) {
    return 0;
  }
  --gTLoadDelay.second;
  return gTLoadDelay.first;
}
#else
inline int TakeNextFault(ComputeUnits) { return kNoNextFault; }
inline bool TakeNextModelLoadFault(ComputeUnits) { return false; }
inline double TakeNextDelay(ComputeUnits) { return 0; }
inline bool TakeTPrecompileFailure() { return false; }
inline double TakeTLoadDelay() { return 0; }
#endif

void NoteUse() { gLastUse.store(MonotonicNanoseconds()); }

double MsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

NSString *Path(const std::string &dir, const char *name) {
  return [@(dir.c_str()) stringByAppendingPathComponent:@(name)];
}

MLModelConfiguration *Config(const CoreMLLoadOptions &options, NSString *function) API_AVAILABLE(macos(15.0)) {
  MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
  cfg.computeUnits = options.units == ComputeUnits::kCPUOnly    ? MLComputeUnitsCPUOnly
                     : options.units == ComputeUnits::kCPUAndGPU ? MLComputeUnitsCPUAndGPU
                                                                 : MLComputeUnitsCPUAndNeuralEngine;
  cfg.functionName = function;
  return cfg;
}

void Progress(const CoreMLLoadOptions &options, NSString *line) {
  if (options.progress) {
    options.progress(std::string(line.UTF8String));
  }
}

template <typename Probe>
void CheckLatency(const CoreMLLoadOptions &options, double probeLimitMs, Probe probe, CoreMLLoadInfo *info);

// Share (percent) of the function's estimated cost placed on the Neural Engine,
// from MLComputePlan. Returns false when the plan cannot be made.
bool PlanANEPercent(NSURL *url, MLModelConfiguration *cfg, NSString *function, double *percent,
                    std::string *error) API_AVAILABLE(macos(15.0)) {
  if (gPlanFailuresToInject.load() > 0 && gPlanFailuresToInject.fetch_sub(1) > 0) {
    *error = "simulated plan failure";
    return false;
  }
  __block MLComputePlan *plan = nil;
  __block NSError *planError = nil;
  dispatch_semaphore_t done = dispatch_semaphore_create(0);
  [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan *p, NSError *e) {
    plan = p;
    planError = e;
    dispatch_semaphore_signal(done);
  }];
  if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 300 * NSEC_PER_SEC)) != 0) {
    *error = "MLComputePlan timed out";
    return false;
  }
  if (plan == nil) {
    *error = planError != nil ? std::string(planError.localizedDescription.UTF8String) : "MLComputePlan failed";
    return false;
  }
  MLModelStructureProgram *program = plan.modelStructure.program;
  MLModelStructureProgramFunction *fn = program.functions[function];
  if (fn == nil) {
    *error = "function missing from the plan";
    return false;
  }
  double total = 0;
  double ane = 0;
  for (MLModelStructureProgramOperation *op in fn.block.operations) {
    if ([op.operatorName isEqualToString:@"const"]) {
      continue;
    }
    double w = [plan estimatedCostOfMLProgramOperation:op].weight;
    total += w;
    id<MLComputeDeviceProtocol> dev = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
    if ([(id)dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
      ane += w;
    }
  }
  *percent = total > 0 ? 100.0 * ane / total : 0;
  return true;
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? -1 : v[v.size() / 2];
}

// ------------------------------------------------------------------ encoder

constexpr int32_t kEncSyllables = 1539;
constexpr int32_t kEncChars = 8342;
constexpr size_t kEncDim = 352;
constexpr size_t kEncLengths[] = {8, 16, 32, 64, 256};

class CoreMLEncoderBackend : public EncoderBackend {
 public:
  struct Fn {
    size_t length = 0;
    MLModel *model = nil;
    MLMultiArray *ids = nil;
    MLMultiArray *mask = nil;
    id<MLFeatureProvider> input = nil;
  };
  std::vector<Fn> fns;
  std::vector<uint16_t> embed;  // fp16 bits [syllables][dim]

  int32_t charCount() const override { return kEncChars; }
  int32_t syllableCount() const override { return kEncSyllables; }
  size_t maxLength() const override { return fns.empty() ? 0 : fns.back().length; }

  bool logits(const std::vector<int32_t> &ids, std::vector<float> *out) override {
    size_t T = ids.size();
    auto it = std::find_if(fns.begin(), fns.end(), [T](const Fn &f) { return f.length >= T; });
    if (T == 0 || it == fns.end()) {
      return false;
    }
    Fn &f = *it;
    @autoreleasepool {
      auto *x = static_cast<uint16_t *>(f.ids.dataPointer);
      auto *m = static_cast<uint16_t *>(f.mask.dataPointer);
      for (size_t t = 0; t < f.length; ++t) {
        if (t < T) {
          int32_t s = ids[t];
          if (s < 0 || s >= kEncSyllables) {
            return false;
          }
          std::memcpy(x + t * kEncDim, embed.data() + static_cast<size_t>(s) * kEncDim, kEncDim * sizeof(uint16_t));
          m[t] = 0x3C00;  // 1.0 in fp16
        } else {
          std::memset(x + t * kEncDim, 0, kEncDim * sizeof(uint16_t));
          m[t] = 0;
        }
      }
      NSError *error = nil;
      id<MLFeatureProvider> result = [f.model predictionFromFeatures:f.input error:&error];
      NoteUse();
      MLMultiArray *lg = [result featureValueForName:@"logits"].multiArrayValue;
      if (lg == nil || lg.dataType != MLMultiArrayDataTypeFloat16 || lg.shape.count != 3) {
        return false;
      }
      NSInteger s1 = lg.strides[1].integerValue;
      NSInteger s2 = lg.strides[2].integerValue;
      out->resize(T * static_cast<size_t>(kEncChars));
      __block bool ok = true;
      [lg getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const auto *p = static_cast<const _Float16 *>(bytes);
        if (static_cast<NSInteger>((T - 1) * s1 + (kEncChars - 1) * s2 + 1) * 2 > size) {
          ok = false;
          return;
        }
        for (size_t t = 0; t < T; ++t) {
          float *row = out->data() + t * kEncChars;
          const _Float16 *src = p + t * s1;
          for (int32_t c = 0; c < kEncChars; ++c) {
            row[c] = static_cast<float>(src[c * s2]);
          }
        }
      }];
      return ok;
    }
  }
};

// ------------------------------------------------------------------ decoder

constexpr size_t kDecLengths[] = {16, 32, 64, 96};

// Probe limit for a decoder function of length T: 15 ms at t16 (ANE ~3 ms,
// CPU fallback 18+ ms), scaled with T (ANE t96 ~8 ms).
double DecoderProbeLimit(const CoreMLLoadOptions &options, size_t T) {
  return options.decoderProbeLimitMs + (static_cast<double>(T) - 16.0) * 0.3125;
}

// v2.1: only the functions in options.decoderLengthsAtLoad are loaded up
// front (t16 at start-up; all of them at install). A request for another
// length is refused (no decoder decision for that node) and queues a
// background load of that function via options.runLater; the function is
// used once it has loaded AND passed its own placement check. A function
// that fails is kept unloaded for the life of the process (no retry storm).
class CoreMLDecoderBackend : public DecoderBackend {
 public:
  struct Fn {
    size_t length = 0;
    MLModel *model = nil;
    MLMultiArray *ids = nil;
    id<MLFeatureProvider> input = nil;
  };
  NSURL *url = nil;
  CoreMLLoadOptions options;
  std::vector<size_t> lens;
  mutable std::mutex mu;
  std::map<size_t, Fn> fns;  // loaded and on the ANE
  std::set<size_t> pending;
  std::set<size_t> failed;
  // v3.1b next-token functions n{T} (B=1): lazy only, same rules as above,
  // except that one failed MLComputePlan is retried before giving up (one
  // false 0 % plan in 32 checks, reports/ane-dec.md).
  struct NFn {
    size_t length = 0;
    MLModel *model = nil;
    MLMultiArray *ids = nil;
    MLMultiArray *last = nil;
    id<MLFeatureProvider> input = nil;
  };
  std::vector<size_t> nlens;
  std::map<size_t, NFn> nfns;
  std::set<size_t> npending;
  std::set<size_t> nfailed;

  const std::vector<size_t> &lengths() const override { return lens; }
  const std::vector<size_t> &nextLengths() const override { return nlens; }

  bool isNextLoaded(size_t length) const override {
    std::lock_guard<std::mutex> lock(mu);
    return nfns.count(length) > 0;
  }

  void requestNextLoad(size_t length) override {
    // §27.6: on their own queue when the runtime gives one, so a slow Neural Engine refusal never delays a t{T} load
    const auto &run = options.runLaterNext ? options.runLaterNext : options.runLater;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (nfns.count(length) || npending.count(length) || nfailed.count(length) || !run) {
        return;
      }
      npending.insert(length);
    }
    run([this, length] {
      CoreMLLoadInfo info;
      std::string error;
      if (options.verifyBeforeLazyLoad && !options.verifyBeforeLazyLoad(&error)) {
        info.reason = "integrity";
        info.detail = error;
      } else if (@available(macOS 15.0, *)) {
        loadNextFunctionRetrying(length, options.lazyUnits, &info);
      }
      {
        std::lock_guard<std::mutex> lock(mu);
        npending.erase(length);
        if (!info.ok) nfailed.insert(length);
      }
      if (options.onLazyNextLoad) options.onLazyNextLoad(length, info);
    });
  }

  bool loadNextFunctionRetrying(size_t T, ComputeUnits units, CoreMLLoadInfo *info) API_AVAILABLE(macos(15.0)) {
    const bool fallback = units == ComputeUnits::kCPUAndNeuralEngine && options.nextGPUFallback;
    if (fallback && options.nextANEKnownRefusal && options.nextANEKnownRefusal(T)) {
      // §27.6: refused here before on this OS build and model set: no Neural Engine attempt (it can take minutes)
      *info = CoreMLLoadInfo();
      bool ok = loadNextFunction(T, ComputeUnits::kCPUAndGPU, info, nullptr);
      info->aneSkippedKnownRefusal = true;
      Progress(options, [NSString stringWithFormat:@"  decoder n%zu: the Neural Engine refused it before on this macOS build and model set: %@", T,
                                                   ok ? [NSString stringWithFormat:@"on the GPU, %.2f ms per call", info->probeMs] : @"the GPU did not work either"]);
      return ok;
    }
    bool modelRefused = false;
    bool ok = loadNextFunction(T, units, info, &modelRefused);
    if (!ok && info->reason == "plan_failed") {
      *info = CoreMLLoadInfo();
      ok = loadNextFunction(T, units, info, &modelRefused);
    }
    // Sol r56: only Core ML refusing the load itself (the macOS 26 compile failure) falls back; a model that loaded
    // but whose inputs or probe prediction failed keeps load_error and stays failed, as before v3.4r.
    if (ok || !fallback || !modelRefused) {
      return ok;
    }
    if (options.onNextANERefusal) {
      options.onNextANERefusal(T, info->loadMs, info->detail);  // §27.6: remembered for the next start
    }
    // v3.4r: the Neural Engine compile failed (macOS 26, reports/ane26.md): the same function on the GPU
    CoreMLLoadInfo ane = *info;
    *info = CoreMLLoadInfo();
    ok = loadNextFunction(T, ComputeUnits::kCPUAndGPU, info, nullptr);
    info->aneFailure = ane.reason;
    info->aneFailureMs = ane.loadMs;
    info->aneFailureDetail = ane.detail;
    info->loadMs += ane.loadMs;  // Sol r56: load_ms covers the failed compile too
    if (!ok && info->detail.empty()) {
      info->detail = ane.detail;
    }
    Progress(options, [NSString stringWithFormat:@"  decoder n%zu: the Neural Engine compile failed after %.1f s (%s: %s); %@", T, ane.loadMs / 1000.0,
                                                 ane.reason.c_str(), ane.detail.c_str(),
                                                 ok ? [NSString stringWithFormat:@"on the GPU, %.2f ms per call", info->probeMs] : @"the GPU did not work either"]);
    return ok;
  }

  // *modelRefused (may be null) = Core ML returned no model: the only failure the GPU fallback answers.
  bool loadNextFunction(size_t T, ComputeUnits units, CoreMLLoadInfo *info, bool *modelRefused) API_AVAILABLE(macos(15.0)) {
    CoreMLLoadOptions o = options;
    o.units = units;
    NSString *name = [NSString stringWithFormat:@"n%zu", T];
    if (modelRefused != nullptr) {
      *modelRefused = false;
    }
    int fault = TakeNextFault(units);
    auto f0 = std::chrono::steady_clock::now();
    if (double delay = TakeNextDelay(units); delay > 0) {
      [NSThread sleepForTimeInterval:delay];  // Debug test hook (§27.6): a slow Core ML load, inside this load's time
    }
    NSError *error = nil;
    bool injected = fault == kFaultModelLoad;
    MLModel *model = injected ? nil : [MLModel modelWithContentsOfURL:url configuration:Config(o, name) error:&error];
    double ms = MsSince(f0);
    if (model == nil) {
      info->reason = "load_error";
      info->detail = injected ? "simulated load failure (test hook)" : error != nil ? std::string(error.localizedDescription.UTF8String) : "load failed";
      info->loadMs += ms;
      if (modelRefused != nullptr) {
        *modelRefused = true;
      }
      return false;
    }
    info->functionLoadMs.emplace_back(name.UTF8String, ms);
    info->loadMs += ms;
    Progress(o, [NSString stringWithFormat:@"  decoder %@ ready in %.1f s", name, ms / 1000.0]);
    NFn f;
    f.length = T;
    f.model = model;
    f.ids = [[MLMultiArray alloc] initWithShape:@[ @1, @(T) ] dataType:MLMultiArrayDataTypeInt32 error:&error];
    f.last = [[MLMultiArray alloc] initWithShape:@[ @1 ] dataType:MLMultiArrayDataTypeInt32 error:&error];
    if (f.ids == nil || f.last == nil || fault == kFaultInputs) {
      info->reason = "load_error";
      info->detail = "cannot allocate the inputs";
      return false;
    }
    f.input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"ids" : f.ids, @"last" : f.last} error:&error];
    std::vector<float> scratch;
    std::vector<int32_t> probe {1, 366, 367};
    bool probeFails = fault == kFaultProbe;
    auto predict = [this, &f, &probe, &scratch, probeFails] { return !probeFails && nextPredict(f, probe, &scratch); };
    if (units == ComputeUnits::kCPUAndGPU) {
      info->unit = "gpu";  // no placement gate: only the latency probe
      CheckLatency(o, o.nextGPUProbeLimitMs, predict, info);
    } else {
      CheckPlacement(url, std::vector<NSString *> {name}, o, o.minDecoderANECostPercent, DecoderProbeLimit(o, T), predict, info);
    }
    if (!info->ok) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mu);
    nfns[T] = f;
    return true;
  }

  bool nextLogProbs(const std::vector<int32_t> &ids, size_t length, std::vector<float> *lp) override {
    NFn f;
    {
      std::lock_guard<std::mutex> lock(mu);
      auto it = nfns.find(length);
      if (it == nfns.end()) {
        return false;
      }
      f = it->second;
    }
    return nextPredict(f, ids, lp);
  }

  bool nextPredict(const NFn &f, const std::vector<int32_t> &ids, std::vector<float> *lp) {
    if (ids.empty() || ids.size() > f.length) {
      return false;
    }
    @autoreleasepool {
      auto *x = static_cast<int32_t *>(f.ids.dataPointer);
      NSInteger c0 = f.ids.strides[1].integerValue;
      for (size_t t = 0; t < f.length; ++t) {
        x[t * c0] = t < ids.size() ? ids[t] : 0;  // right-padded: the causal model never sees past `last`
      }
      static_cast<int32_t *>(f.last.dataPointer)[0] = static_cast<int32_t>(ids.size() - 1);
      NSError *error = nil;
      id<MLFeatureProvider> result = [f.model predictionFromFeatures:f.input error:&error];
      NoteUse();
      MLMultiArray *out = [result featureValueForName:@"lp"].multiArrayValue;
      if (out == nil || out.dataType != MLMultiArrayDataTypeFloat32 || out.shape.count != 2) {
        return false;
      }
      NSInteger n = out.shape[1].integerValue;
      NSInteger s1 = out.strides[1].integerValue;
      lp->assign(static_cast<size_t>(n), 0.0f);
      __block bool ok = true;
      [out getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const auto *p = static_cast<const float *>(bytes);
        if (((n - 1) * s1 + 1) * 4 > size) {
          ok = false;
          return;
        }
        for (NSInteger k = 0; k < n; ++k) {
          (*lp)[static_cast<size_t>(k)] = p[k * s1];
        }
      }];
      return ok;
    }
  }

  bool isLoaded(size_t length) const override {
    std::lock_guard<std::mutex> lock(mu);
    return fns.count(length) > 0;
  }

  std::vector<size_t> loadedLengths() const override {
    std::lock_guard<std::mutex> lock(mu);
    std::vector<size_t> out;
    for (const auto &kv : fns) out.push_back(kv.first);
    return out;
  }

  void requestLoad(size_t length) override {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (fns.count(length) || pending.count(length) || failed.count(length) || !options.runLater) {
        return;
      }
      pending.insert(length);
    }
    options.runLater([this, length] {
      CoreMLLoadInfo info;
      bool ok = false;
      std::string error;
      if (double delay = TakeTLoadDelay(); delay > 0) {
        [NSThread sleepForTimeInterval:delay];  // Debug test hook (Sol r58): a slow lazy t load
      }
      if (options.verifyBeforeLazyLoad && !options.verifyBeforeLazyLoad(&error)) {
        info.reason = "integrity";  // changed since start-up: never hand the files to Core ML
        info.detail = error;
      } else if (@available(macOS 15.0, *)) {
        ok = loadFunctionRetrying(length, options.lazyUnits, &info);
      }
      {
        std::lock_guard<std::mutex> lock(mu);
        pending.erase(length);
        if (!ok) failed.insert(length);
      }
      if (options.onLazyLoad) options.onLazyLoad(length, info);
    });
  }

  // v3.4n: the t* functions get the same one retry of a failed MLComputePlan as the n* functions (one false 0 %
  // plan in 32 checks, reports/ane-dec.md). The runtime hears of a failure (and may ask the next start-up to clear
  // the compile cache) only when the retry failed too.
  bool loadFunctionRetrying(size_t T, ComputeUnits units, CoreMLLoadInfo *info) API_AVAILABLE(macos(15.0)) {
    if (loadFunction(T, units, info) || info->reason != "plan_failed") {
      return info->ok;
    }
    *info = CoreMLLoadInfo();
    return loadFunction(T, units, info);
  }

  // v3.4n eager pass: compile t{T} / n{T} into the Neural Engine cache and release it at once. Nothing stays
  // resident, no placement check is made, and a failure here never marks the function failed: the lazy path
  // (requestLoad / requestNextLoad) stays exactly as it was and loads the function, from the cache, when it is needed.
  bool precompileFunction(bool nextToken, size_t T, std::string *detail) override {
    if (options.verifyBeforeLazyLoad && !options.verifyBeforeLazyLoad(detail)) {
      return false;
    }
    if (@available(macOS 15.0, *)) {
      @autoreleasepool {
        CoreMLLoadOptions o = options;
        o.units = options.lazyUnits;
        NSString *name = [NSString stringWithFormat:nextToken ? @"n%zu" : @"t%zu", T];
        NSError *error = nil;
        const bool nextOnANE = nextToken && o.units == ComputeUnits::kCPUAndNeuralEngine;
        // Debug test hooks only: a refused n function, a failed t precompile (Sol r58), a slow n attempt
        const bool injected = nextOnANE ? TakeNextModelLoadFault(o.units) : !nextToken && TakeTPrecompileFailure();
        auto f0 = std::chrono::steady_clock::now();
        if (double delay = nextToken ? TakeNextDelay(o.units) : 0; delay > 0) {
          [NSThread sleepForTimeInterval:delay];
        }
        MLModel *model = injected ? nil : [MLModel modelWithContentsOfURL:url configuration:Config(o, name) error:&error];
        if (model == nil) {
          *detail = injected ? "simulated load failure (test hook)" : error != nil ? std::string(error.localizedDescription.UTF8String) : "load failed";
          if (nextOnANE && options.nextGPUFallback && options.onNextANERefusal) {
            options.onNextANERefusal(T, MsSince(f0), *detail);  // §27.6: the same refusal a lazy load would meet
          }
          return false;
        }
        model = nil;  // released: the compile is in the cache, the memory is not held
        return true;
      }
    }
    *detail = "needs macOS 15";
    return false;
  }

  // Loads one function and checks its placement (MLComputePlan + probe).
  bool loadFunction(size_t T, ComputeUnits units, CoreMLLoadInfo *info) API_AVAILABLE(macos(15.0)) {
    CoreMLLoadOptions o = options;
    o.units = units;
    NSString *name = [NSString stringWithFormat:@"t%zu", T];
    auto f0 = std::chrono::steady_clock::now();
    NSError *error = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:Config(o, name) error:&error];
    double ms = MsSince(f0);
    if (model == nil) {
      info->reason = "load_error";
      info->detail = error != nil ? std::string(error.localizedDescription.UTF8String) : "load failed";
      return false;
    }
    info->functionLoadMs.emplace_back(name.UTF8String, ms);
    info->loadMs += ms;
    Progress(o, [NSString stringWithFormat:@"  decoder %@ ready in %.1f s", name, ms / 1000.0]);
    Fn f;
    f.length = T;
    f.model = model;
    f.ids = [[MLMultiArray alloc] initWithShape:@[ @(Decoder::kBatch), @(T) ] dataType:MLMultiArrayDataTypeInt32 error:&error];
    if (f.ids == nil) {
      info->reason = "load_error";
      info->detail = "cannot allocate the inputs";
      return false;
    }
    f.input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"ids" : f.ids} error:&error];
    std::vector<std::vector<float>> scratch;
    std::vector<std::vector<int32_t>> rows(Decoder::kBatch, std::vector<int32_t>(T, 0));
    for (size_t r = 0; r < rows.size(); ++r) {
      rows[r][0] = 1;
      rows[r][1] = static_cast<int32_t>(366 + r);
    }
    CheckPlacement(url, std::vector<NSString *> {name}, o, o.minDecoderANECostPercent, DecoderProbeLimit(o, T),
                   [this, &f, &rows, &scratch] { return predict(f, rows, &scratch); }, info);
    if (!info->ok) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mu);
    fns[T] = f;
    return true;
  }

  bool logProbs(const std::vector<std::vector<int32_t>> &rows, size_t length,
                std::vector<std::vector<float>> *lp) override {
    Fn f;
    {
      std::lock_guard<std::mutex> lock(mu);
      auto it = fns.find(length);
      if (it == fns.end()) {
        return false;
      }
      f = it->second;
    }
    return predict(f, rows, lp);
  }

  bool predict(const Fn &f, const std::vector<std::vector<int32_t>> &rows,
               std::vector<std::vector<float>> *lp) {
    size_t length = f.length;
    if (rows.size() > Decoder::kBatch) {
      return false;
    }
    @autoreleasepool {
      auto *x = static_cast<int32_t *>(f.ids.dataPointer);
      NSInteger r0 = f.ids.strides[0].integerValue;
      NSInteger c0 = f.ids.strides[1].integerValue;
      for (size_t r = 0; r < Decoder::kBatch; ++r) {
        for (size_t t = 0; t < length; ++t) {
          x[r * r0 + t * c0] = r < rows.size() && t < rows[r].size() ? rows[r][t] : 0;
        }
      }
      NSError *error = nil;
      id<MLFeatureProvider> result = [f.model predictionFromFeatures:f.input error:&error];
      NoteUse();
      MLMultiArray *out = [result featureValueForName:@"lp"].multiArrayValue;
      if (out == nil || out.dataType != MLMultiArrayDataTypeFloat32 || out.shape.count != 2) {
        return false;
      }
      NSInteger s0 = out.strides[0].integerValue;
      NSInteger s1 = out.strides[1].integerValue;
      lp->assign(rows.size(), std::vector<float>(length - 1));
      __block bool ok = true;
      [out getBytesWithHandler:^(const void *bytes, NSInteger size) {
        const auto *p = static_cast<const float *>(bytes);
        if (static_cast<NSInteger>(((rows.size() - 1) * s0 + (length - 2) * s1 + 1) * 4) > size) {
          ok = false;
          return;
        }
        for (size_t r = 0; r < rows.size(); ++r) {
          for (size_t t = 0; t + 1 < length; ++t) {
            (*lp)[r][t] = p[r * s0 + t * s1];
          }
        }
      }];
      return ok;
    }
  }

  template <typename Probe>
  static void CheckPlacement(NSURL *url, const std::vector<NSString *> &functions, const CoreMLLoadOptions &options,
                             double minPercent, double probeLimitMs, Probe probe, CoreMLLoadInfo *info) API_AVAILABLE(macos(15.0));
};

// Placement for every function of a loaded model + the latency probe.
template <typename Probe>
void CheckPlacement(NSURL *url, const std::vector<NSString *> &functions, const CoreMLLoadOptions &options,
                    double minPercent, double probeLimitMs, Probe probe, CoreMLLoadInfo *info) API_AVAILABLE(macos(15.0)) {
  auto t0 = std::chrono::steady_clock::now();
  double lowest = 101;
  NSMutableArray *parts = [NSMutableArray array];
  for (NSString *fn : functions) {
    double pct = 0;
    std::string err;
    if (!PlanANEPercent(url, Config(options, fn), fn, &pct, &err)) {
      info->reason = "plan_failed";
      info->detail = err;
      return;
    }
    lowest = std::min(lowest, pct);
    info->functionANEPercent.emplace_back(fn.UTF8String, pct);
    [parts addObject:[NSString stringWithFormat:@"%@ %.1f%%", fn, pct]];
  }
  info->planChecked = true;
  info->aneCostPercent = lowest;
  info->planMs = MsSince(t0);
  Progress(options, [NSString stringWithFormat:@"  placement (MLComputePlan), estimated cost on the Neural Engine: %@ (gate %.0f%%), %.1f s", [parts componentsJoinedByString:@", "], minPercent, info->planMs / 1000.0]);
  if (lowest < minPercent) {
    info->reason = "not_on_ane";
    info->detail = "MLComputePlan puts part of the model on the CPU/GPU above the gate";
    return;
  }
  CheckLatency(options, probeLimitMs, probe, info);
}

// The latency probe: median of 5 warm predictions under the limit.
template <typename Probe>
void CheckLatency(const CoreMLLoadOptions &options, double probeLimitMs, Probe probe, CoreMLLoadInfo *info) {
  probe();  // warm (wake) call
  std::vector<double> ts;
  for (int k = 0; k < 5; ++k) {
    auto p0 = std::chrono::steady_clock::now();
    if (!probe()) {
      info->reason = "load_error";
      info->detail = "probe prediction failed";
      return;
    }
    ts.push_back(MsSince(p0));
  }
  info->probeMs = Median(ts);
  Progress(options, [NSString stringWithFormat:@"  latency probe: %.2f ms per call (limit %.0f ms)", info->probeMs, probeLimitMs]);
  if (info->probeMs > probeLimitMs) {
    info->reason = "probe_slow";
    info->detail = "too slow for the Neural Engine (CPU fallback?)";
    return;
  }
  info->ok = true;
  info->reason = "ok";
}

template <typename Probe>
void CoreMLDecoderBackend::CheckPlacement(NSURL *url, const std::vector<NSString *> &functions, const CoreMLLoadOptions &options,
                                          double minPercent, double probeLimitMs, Probe probe, CoreMLLoadInfo *info) {
  McBopomofoSlothE::CheckPlacement(url, functions, options, minPercent, probeLimitMs, probe, info);
}

}  // namespace

uint64_t MonotonicNanoseconds() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

void SetPlanFailuresForTesting(int count) { gPlanFailuresToInject.store(count); }

#if DEBUG
void SetNextLoadFaultsForTesting(ComputeUnits units, NextLoadFault fault, int count) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  gNextFaults[static_cast<int>(units)] = {static_cast<int>(fault), count};
}

void SetNextANELoadFailuresForTesting(int count) {
  SetNextLoadFaultsForTesting(ComputeUnits::kCPUAndNeuralEngine, NextLoadFault::kModelLoad, count);
}

int PendingNextLoadFaultsForTesting(ComputeUnits units) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  auto it = gNextFaults.find(static_cast<int>(units));
  return it == gNextFaults.end() ? 0 : std::max(0, it->second.second);
}

void SetNextLoadDelayForTesting(ComputeUnits units, double seconds, int count) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  gNextDelays[static_cast<int>(units)] = {seconds, count};
}

int PendingNextLoadDelaysForTesting(ComputeUnits units) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  auto it = gNextDelays.find(static_cast<int>(units));
  return it == gNextDelays.end() ? 0 : std::max(0, it->second.second);
}

void SetNextTPrecompileFailuresForTesting(int count) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  gTPrecompileFailures = count;
}

void SetNextTLoadDelayForTesting(double seconds, int count) {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  gTLoadDelay = {seconds, count};
}

int PendingNextTLoadDelaysForTesting() {
  std::lock_guard<std::mutex> lock(gNextFaultMutex);
  return std::max(0, gTLoadDelay.second);
}
#endif

uint64_t LastModelUseNanoseconds() { return gLastUse.load(); }

std::unique_ptr<EncoderBackend> LoadCoreMLEncoder(const std::string &dir, const CoreMLLoadOptions &options,
                                                  CoreMLLoadInfo *info) {
  *info = CoreMLLoadInfo();
  if (@available(macOS 15.0, *)) {
    auto backend = std::make_unique<CoreMLEncoderBackend>();
    NSData *emb = [NSData dataWithContentsOfFile:Path(dir, kEncoderEmbeddingName)];
    if (emb.length != static_cast<NSUInteger>(kEncSyllables) * kEncDim * 2) {
      info->reason = "missing";
      info->detail = "embedding table missing or the wrong size";
      return nullptr;
    }
    backend->embed.resize(emb.length / 2);
    std::memcpy(backend->embed.data(), emb.bytes, emb.length);
    NSURL *url = [NSURL fileURLWithPath:Path(dir, kEncoderModelName)];
    auto t0 = std::chrono::steady_clock::now();
    std::vector<NSString *> names;
    for (size_t L : kEncLengths) {
      NSString *fn = [NSString stringWithFormat:@"L%zu", L];
      auto f0 = std::chrono::steady_clock::now();
      NSError *error = nil;
      MLModel *model = [MLModel modelWithContentsOfURL:url configuration:Config(options, fn) error:&error];
      double ms = MsSince(f0);
      if (model == nil) {
        info->reason = "load_error";
        info->detail = error != nil ? std::string(error.localizedDescription.UTF8String) : "load failed";
        return nullptr;
      }
      info->functionLoadMs.emplace_back(fn.UTF8String, ms);
      Progress(options, [NSString stringWithFormat:@"  encoder %@ ready in %.1f s", fn, ms / 1000.0]);
      CoreMLEncoderBackend::Fn f;
      f.length = L;
      f.model = model;
      f.ids = [[MLMultiArray alloc] initWithShape:@[ @1, @(L), @(kEncDim) ] dataType:MLMultiArrayDataTypeFloat16 error:&error];
      f.mask = [[MLMultiArray alloc] initWithShape:@[ @1, @(L) ] dataType:MLMultiArrayDataTypeFloat16 error:&error];
      if (f.ids == nil || f.mask == nil) {
        info->reason = "load_error";
        info->detail = "cannot allocate the inputs";
        return nullptr;
      }
      f.input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"ids" : f.ids, @"mask" : f.mask} error:&error];
      backend->fns.push_back(f);
      names.push_back(fn);
    }
    info->loadMs = MsSince(t0);
    CoreMLEncoderBackend *b = backend.get();
    std::vector<float> scratch;
    CheckPlacement(url, names, options, options.minEncoderANECostPercent, options.encoderProbeLimitMs,
                   [b, &scratch] { return b->logits(std::vector<int32_t> {1}, &scratch); }, info);
    if (!info->ok) {
      return nullptr;
    }
    return backend;
  }
  info->reason = "macos";
  info->detail = "needs macOS 15 (multifunction Core ML models)";
  return nullptr;
}

std::unique_ptr<DecoderBackend> LoadCoreMLDecoder(const std::string &dir, const CoreMLLoadOptions &options,
                                                  CoreMLLoadInfo *info) {
  *info = CoreMLLoadInfo();
  if (@available(macOS 15.0, *)) {
    auto backend = std::make_unique<CoreMLDecoderBackend>();
    backend->url = [NSURL fileURLWithPath:Path(dir, kDecoderModelName)];
    backend->options = options;
    backend->lens.assign(std::begin(kDecLengths), std::end(kDecLengths));
    backend->nlens.assign(std::begin(kDecLengths), std::end(kDecLengths));
    std::vector<size_t> atLoad = options.decoderLengthsAtLoad.empty() ? backend->lens : options.decoderLengthsAtLoad;
    auto t0 = std::chrono::steady_clock::now();
    double lowest = 101;
    double planMs = 0;
    double probeMs = -1;
    for (size_t T : atLoad) {
      CoreMLLoadInfo one;
      if (!backend->loadFunction(T, options.units, &one)) {
        *info = one;
        info->loadMs = MsSince(t0);
        return nullptr;
      }
      info->functionLoadMs.insert(info->functionLoadMs.end(), one.functionLoadMs.begin(), one.functionLoadMs.end());
      info->functionANEPercent.insert(info->functionANEPercent.end(), one.functionANEPercent.begin(), one.functionANEPercent.end());
      lowest = std::min(lowest, one.aneCostPercent);
      planMs += one.planMs;
      if (T == atLoad.front()) probeMs = one.probeMs;
    }
    if (options.decoderLengthsAtLoad.empty()) {  // install: also compile the v3.1b next-token functions
      for (size_t T : backend->nlens) {
        CoreMLLoadInfo one;
        bool ok = backend->loadNextFunctionRetrying(T, options.units, &one);
        if (ok) {
          info->functionLoadMs.insert(info->functionLoadMs.end(), one.functionLoadMs.begin(), one.functionLoadMs.end());
          info->functionANEPercent.insert(info->functionANEPercent.end(), one.functionANEPercent.begin(), one.functionANEPercent.end());
        } else {
          std::lock_guard<std::mutex> lock(backend->mu);
          backend->nfailed.insert(T);  // the t* scorers stay usable; the correction window uses the T1 rule
        }
        if (!ok || !one.unit.empty()) {  // v3.4r: what is not on the Neural Engine shows on the decoder's R line
          std::string fields;
          if (one.aneSkippedKnownRefusal) {
            fields = "ane=skipped(known_refusal);";  // §27.6
          } else if (!one.aneFailure.empty()) {
            fields = "ane=" + one.aneFailure + ":" + std::to_string(static_cast<long long>(std::llround(one.aneFailureMs))) + ";";
          }
          char probe[32];
          snprintf(probe, sizeof(probe), "probe=%.2f", one.probeMs);
          fields += ok ? std::string(probe) : one.reason;
          info->nextNotOnANE.push_back("n" + std::to_string(T) + ":" + (ok ? one.unit : std::string("none")) + "(" + fields + ")");
        }
      }
    }
    info->ok = true;
    info->reason = "ok";
    info->planChecked = true;
    info->aneCostPercent = lowest;
    info->planMs = planMs;
    info->probeMs = probeMs;
    info->loadMs = MsSince(t0);
    return backend;
  }
  info->reason = "macos";
  info->detail = "needs macOS 15 (multifunction Core ML models)";
  return nullptr;
}

std::shared_ptr<BpeTokenizer> LoadDecoderTokenizer(const std::string &dir, int32_t *bos, int32_t *pad,
                                                   std::string *error) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:Path(dir, kDecoderTokenizerName)];
    NSDictionary *json = data != nil ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    NSDictionary *model = [json isKindOfClass:[NSDictionary class]] ? json[@"model"] : nil;
    NSDictionary *vocab = [model isKindOfClass:[NSDictionary class]] ? model[@"vocab"] : nil;
    NSArray *merges = [model isKindOfClass:[NSDictionary class]] ? model[@"merges"] : nil;
    if (![vocab isKindOfClass:[NSDictionary class]] || ![merges isKindOfClass:[NSArray class]] ||
        ![model[@"type"] isEqual:@"BPE"]) {
      *error = "tokenizer missing or malformed";
      return nullptr;
    }
    std::unordered_map<std::string, int32_t> v;
    v.reserve(vocab.count);
    for (NSString *k in vocab) {
      v.emplace(k.UTF8String, [vocab[k] intValue]);
    }
    std::vector<std::pair<std::string, std::string>> m;
    m.reserve(merges.count);
    for (id item in merges) {
      if ([item isKindOfClass:[NSArray class]] && [item count] == 2) {
        m.emplace_back([item[0] UTF8String], [item[1] UTF8String]);
      } else if ([item isKindOfClass:[NSString class]]) {  // "a b" form
        NSRange sp = [item rangeOfString:@" "];
        if (sp.location == NSNotFound) {
          *error = "malformed merge";
          return nullptr;
        }
        m.emplace_back([[item substringToIndex:sp.location] UTF8String], [[item substringFromIndex:sp.location + 1] UTF8String]);
      } else {
        *error = "malformed merge";
        return nullptr;
      }
    }
    std::vector<std::pair<std::string, int32_t>> special;
    for (NSDictionary *a in json[@"added_tokens"]) {
      special.emplace_back([a[@"content"] UTF8String], [a[@"id"] intValue]);
    }
    auto tok = std::make_shared<BpeTokenizer>();
    int32_t unk = v.count("<unk>") ? v["<unk>"] : -1;
    tok->load(std::move(v), m, special, unk);
    *bos = tok->tokenId("<bos>");
    *pad = tok->tokenId("<pad>");
    if (*bos < 0 || *pad < 0) {
      *error = "tokenizer lacks <bos> / <pad>";
      return nullptr;
    }
    return tok;
  }
}

}  // namespace McBopomofoSlothE
