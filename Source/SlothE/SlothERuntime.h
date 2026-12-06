// SlothE-T runtime for the McBopomofoLM side-by-side test build: owns the
// model (loaded on a background queue) and the serial compute queue the key
// handler submits forward passes to, keeps event counters, and appends
// per-event timing to ~/Library/Application Support/McBopomofoLM/latency.log
// (lengths, timings and outcomes only, never typed text).

#import <Foundation/Foundation.h>

#import "SlothECorrectionLog.h"
#import "SlothELearnedPicks.h"

#ifdef __cplusplus
#include "SlothEDecoder.h"
#include "SlothEEngine.h"
#include "SlothEPipeline.h"
#include "SlothEWalk.h"
#endif

NS_ASSUME_NONNULL_BEGIN

/// Posted (main thread) when the SlothE-T or decoder switch is toggled; every
/// key handler drops model-derived state and re-walks at once.
FOUNDATION_EXPORT NSNotificationName const SlothEPreferencesDidChangeNotification NS_SWIFT_NAME(slothEPreferencesDidChange);
/// v3.3b: posted when the "write diagnostic log" preference changes. Application runtimes (see
/// `initForApplicationWithResourcePath:logPath:`) follow it: they open the log or close it at once.
FOUNDATION_EXPORT NSNotificationName const SlothEDiagnosticLogPreferenceDidChangeNotification NS_SWIFT_NAME(slothEDiagnosticLogPreferenceDidChange);

/// v3.4p: the outcome of making sure the model store holds an intact copy of the bundle's models
/// (`McBopomofoSlothE::EnsureModelStore`).
@interface SlothEModelStoreResult : NSObject
/// YES = `directory` holds an intact copy (created now, or reused).
@property (readonly, nonatomic) BOOL ok;
/// YES = this call copied the files in (first install, new models, a damaged copy replaced). NO with `ok` = an
/// existing intact copy was reused and not touched.
@property (readonly, nonatomic) BOOL created;
@property (readonly, nonatomic, nullable) NSString *setID;
@property (readonly, nonatomic, nullable) NSString *directory;
@property (readonly, nonatomic, nullable) NSString *error;
@end

/// v3.4r (§27.6): Neural Engine refusals of the decoder's next-token functions, remembered across restarts. On macOS 26
/// Core ML refuses n32 / n64 / n96 there (reports/ane26.md) and can take from seconds to minutes to say so, at every
/// start. A refusal is kept per (OS build, model set id, function); a later start loads that function on the GPU without
/// trying the Neural Engine. A new OS build or a new model set rechecks: the file only ever holds the entries of the key
/// that wrote it last, and entries of another key are not read. Sol r58: an entry also expires `lifetimeSeconds` (7 days)
/// after the refusal, so a transient refusal is not permanent; the runtime then tries the Neural Engine once more (on the
/// next-token queue, after every t function is ready) and a new refusal starts a new 7 days. Clearing the compile cache
/// (the markers, the self-repair) deletes the file. Only Core ML returning no model on the Neural Engine is recorded (the
/// runtime's `onNextANERefusal`), never a probe or input failure.
/// The file: JSON, ASCII, mode 0600, `~/Library/Caches/<bundle id>/slothe-ane-refusals.json` for the application (next to
/// the compile cache and its markers), replaced through a temporary file created exclusively without following links
/// and renamed over it. Read once, when the object is made, opened with O_NOFOLLOW | O_NONBLOCK and used only when fstat
/// says it is a regular file: a link, a FIFO or another non-regular entry is ignored, and the next write's rename replaces
/// that entry (a folder there stays). No path, or no OS build or set id = this object only (nothing read or written).
/// Thread-safe.
@interface SlothEANERefusals : NSObject
- (instancetype)initWithPath:(nullable NSString *)path osBuild:(nullable NSString *)osBuild setID:(nullable NSString *)setID NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;
@property (readonly, nonatomic, nullable) NSString *path;
@property (readonly, nonatomic, nullable) NSString *osBuild;
@property (readonly, nonatomic, nullable) NSString *setID;
/// "n32" etc.
- (BOOL)isRefused:(NSString *)function;
/// Records a refusal and, with a path and a full key, writes the file. YES when it was not known (or had expired).
- (BOOL)noteRefused:(NSString *)function milliseconds:(double)milliseconds;
/// The live (not expired) refusals, sorted.
@property (readonly, nonatomic) NSArray<NSString *> *refusedFunctions;
/// Forgets every refusal and deletes the file (the entry at the path; a folder stays).
- (void)forgetAll;
/// 7 days.
@property (class, readonly, nonatomic) NSTimeInterval lifetimeSeconds;
/// sysctl kern.osversion (e.g. 25G342); nil when unknown.
@property (class, readonly, nonatomic, nullable) NSString *currentOSBuild;
/// ~/Library/Caches/<bundle id>/slothe-ane-refusals.json; nil without a bundle id.
+ (nullable NSString *)defaultPathForBundleIdentifier:(nullable NSString *)bundleID;
@end

@interface SlothERuntime : NSObject

/// The process-wide runtime (bundle resources, real latency log). Under
/// XCTest it has no log path and is never loaded automatically.
@property (class, readonly, nonatomic) SlothERuntime *sharedRuntime NS_SWIFT_NAME(shared);
@property (class, readonly, nonatomic) BOOL runningUnderXCTest;
/// ~/Library/Application Support/McBopomofoLM/latency.log
@property (class, readonly, nonatomic) NSString *defaultLatencyLogPath;

- (instancetype)initWithResourcePath:(NSString *)resourcePath logPath:(nullable NSString *)logPath NS_DESIGNATED_INITIALIZER;
/// v3.3b: the runtime of the application. The log is written only while the user's "write diagnostic
/// log" preference (`SlothEDiagnosticLogEnabled`, default OFF) is on: with it off nothing is written and
/// no directory or file is created. It follows the preference at run time (the notification above).
- (instancetype)initForApplicationWithResourcePath:(NSString *)resourcePath logPath:(nullable NSString *)logPath;
/// The stored preference (NO when none is stored).
@property (class, readonly, nonatomic) BOOL diagnosticLogPreference;
/// v3.4q: the opt-in correction log (hidden preference SlothECorrectionLogEnabled, default NO; real text, so it is
/// separate from the latency log and has its own queue). Next to the latency log's folder in tests; the
/// application's follows its bundle id (McBopomofoLM, McBopomofoLM.dev). No path (and nothing written) when the
/// runtime has no log path.
@property (readonly, nonatomic) SlothECorrectionLog *correctionLog;
+ (NSString *)correctionLogPathForBundleIdentifier:(nullable NSString *)bundleID;
/// v3.4r: remembered candidate picks (learned-picks.json, hidden switch SlothELearnedPicksEnabled, default YES).
/// Next to the latency log's folder in tests; the application's follows its bundle id like the correction log.
/// No path (nothing learned, proposed or written) when the runtime has no log path.
@property (readonly, nonatomic) SlothELearnedPicks *learnedPicks;
/// v3.4s: auto-learned phrases (learned-phrases.json; hidden switches SlothELearnedPhrasesEnabled and
/// SlothEUserPhrasesProtectedEnabled, default YES). The application promotes into learned-phrases.txt in its user phrase
/// folder (never data.txt); a test host never, unless a test sets the path.
@property (readonly, nonatomic) SlothELearnedPhrases *learnedPhrases;
+ (NSString *)learnedPicksPathForBundleIdentifier:(nullable NSString *)bundleID;
/// v3.3b: YES while lines are written (needs a log path). Runtimes made with `initWithResourcePath:`
/// start ON when they have a path (tests); the application's starts as the preference says. Turning it
/// ON opens the log (creates the directory and file, header and build marker) at once; turning it OFF
/// drops everything still queued and closes the file. Never creates anything while OFF.
@property (assign, atomic) BOOL diagnosticLogEnabled;
/// v3.3h tests: the R records the runtime would write now for the models that already finished loading.
- (NSArray<NSString *> *)modelPlacementRecordsForTesting;
/// v3.3h tests: the serial queue the log is written on (to hold it, to prove the switch waits for it).
@property (readonly, nonatomic) dispatch_queue_t logQueueForTesting;
/// v3.3h tests: called between a record's guard and its enqueue, to make the "switched off right then" race
/// happen on purpose.
@property (copy, atomic, nullable) dispatch_block_t logEnqueueRaceHookForTesting;
- (instancetype)init NS_UNAVAILABLE;
/// Tests: a runtime with its own queues, counters and log that uses the
/// already-loaded models of `other` (one ANE load per test process).
- (instancetype)initSharingModelsOf:(SlothERuntime *)other logPath:(nullable NSString *)logPath;
/// Tests: the bundle's models, loaded once per process (no log).
@property (class, readonly, nonatomic) SlothERuntime *sharedLoadedRuntimeForTesting;

@property (readonly, nonatomic) NSString *resourcePath;
@property (readonly, nonatomic, nullable) NSString *logPath;
/// YES once the model finished loading successfully.
@property (readonly, nonatomic) BOOL loaded;
@property (readonly, nonatomic) BOOL loading;
@property (readonly, nonatomic) BOOL loadFailed;
@property (readonly, nonatomic, nullable) NSString *loadError;
@property (readonly, nonatomic) double loadMilliseconds;
/// Decoder (phase 3): loaded on the same background queue after the encoder.
@property (readonly, nonatomic) BOOL decoderLoaded;
@property (readonly, nonatomic) BOOL decoderLoadFailed;
@property (readonly, nonatomic, nullable) NSString *decoderLoadError;
@property (readonly, nonatomic) double decoderLoadMilliseconds;

/// Serial queue for SlothE-T forward passes (never the main queue).
@property (readonly, nonatomic) dispatch_queue_t computeQueue;
/// Test hook: extra sleep before every asynchronous forward pass.
@property (assign, atomic) double debugComputeDelayMilliseconds;
/// How long a commit (or opening the candidate window) waits for a pending
/// in-walk result before using the stock walk. Default 30 ms.
@property (assign, nonatomic) double commitWaitMilliseconds;

/// Coalescing submit to the compute queue: at most ONE job waits at any
/// time; a newer job replaces the waiting one, which is released without
/// running (with the grid snapshot it holds). The job that is already
/// running is not affected.
- (void)submitComputeJob:(dispatch_block_t)job;
@property (readonly) NSUInteger pendingComputeJobs;     // 0 or 1
@property (readonly) NSUInteger peakPendingComputeJobs; // highest pendingComputeJobs seen
@property (readonly) NSUInteger coalescedComputeJobs;   // waiting jobs replaced before they ran
@property (readonly) NSUInteger startedComputeJobs;
@property (readonly) NSUInteger submittedComputeJobs;
- (void)resetComputeJobStatistics;
/// Grid snapshots (decoder jobs' copies of the buffer) alive right now.
+ (int64_t)liveGridSnapshots;
/// This process's phys_footprint (task_vm_info), bytes.
+ (uint64_t)physFootprintBytes;

/// Prewarm (ANE wake-up): called on the first key of a new buffer. When the
/// models have not run for more than prewarmIdleSeconds (default 1 s), one
/// dummy prediction per model runs on the compute queue. Returns YES if fired.
- (BOOL)prewarmIfIdle;
@property (assign, nonatomic) double prewarmIdleSeconds;
@property (readonly, nonatomic) NSUInteger prewarmCount;      // fired (main thread)
@property (readonly, nonatomic) NSUInteger prewarmsCompleted; // finished on the compute queue

/// v2.1 lazy decoder functions: t16 loads at start-up; t32 / t64 / t96 load on
/// the background load queue the first time a request needs them (a request
/// for a function not loaded yet gets no decoder decision). Each lazily loaded
/// function gets its own placement check; one that fails stays unloaded and is
/// not retried in this process. `install` loads all of them.
@property (readonly, nonatomic) NSArray<NSNumber *> *decoderLoadedLengths;
@property (readonly, nonatomic) NSUInteger decoderUnavailableRequests;
@property (readonly, nonatomic) NSUInteger decoderLazyLoadsRequested;
@property (readonly, nonatomic) NSUInteger decoderLazyLoadsDone;
@property (readonly, nonatomic) NSUInteger decoderLazyLoadsFailed;
- (NSDictionary<NSString *, NSNumber *> *)lazyLoadSummaryForLength:(NSInteger)length;
/// Placement gate: minimum share (percent) of each function's estimated cost
/// that MLComputePlan puts on the Neural Engine. Encoder 99 (measures 100),
/// decoder 80 (measures 85.6-94.9; the rest is the token-id gather). Below it
/// the model is not used (reason not_on_ane; the R line has each function's %).
@property (assign, nonatomic) double minEncoderANECostPercent;
@property (assign, nonatomic) double minDecoderANECostPercent;
/// Test hook: lazily loaded decoder functions use Core ML CPU_ONLY (so their
/// placement check fails).
@property (assign, nonatomic) BOOL lazyCPUOnlyForTesting;

/// Why a model is not used ("ok" when it is): integrity, missing, load_error,
/// not_on_ane, probe_slow, plan_failed, macos, vocab, probe_failed, no_encoder.
@property (readonly, nonatomic, nullable) NSString *loadReason;
@property (readonly, nonatomic, nullable) NSString *decoderLoadReason;
/// Load / placement numbers of the last load (ms, ANE cost %, probe ms).
@property (readonly, nonatomic) NSDictionary<NSString *, NSNumber *> *placementSummary;
/// Test hook: load with Core ML CPU_ONLY instead of CPU_AND_NE; the placement
/// check must then reject both models ("not on the ANE" = no model).
@property (assign, nonatomic) BOOL computeUnitsCPUOnlyForTesting;
/// Test hook: the same for the decoder only (the encoder stays on the ANE).
@property (assign, nonatomic) BOOL decoderCPUOnlyForTesting;
/// `McBopomofoLM install --compile-now` (developers, the README's terminal path): load both models
/// synchronously from their final in-bundle paths (this compiles them for the ANE under this
/// executable), verify placement, and report progress lines. YES when both are on the ANE.
/// It first clears this app's Neural Engine compile cache (aneCachePath).
/// v3.4n: the plain `install` no longer does this; it only writes the clear-at-next-start marker
/// (`writeANECacheClearMarkerForInstall`) and verifies the model files, and the input method
/// compiles the models in the background at its first start.
- (BOOL)loadForInstallWithProgress:(nullable void (^)(NSString *line))progress;
/// v3.4n: what the plain `install` does for the models. Asks the NEXT start-up of the input method to
/// clear this app's compile cache (stale entries of the previous executable could fail a placement
/// check): it writes the INSTALL marker (`aneCacheInstallMarkerPath`, always honoured, no cap, written by
/// nothing else). Nothing is deleted now, and nothing is compiled. The start-up consumes it as one sequence under
/// flock(2) on `slothe-ane-cache.lock` next to the markers (claim by rename(2), clear, cap, delete the claims; an
/// abandoned claim left by a killed start-up counts as a pending request); this writer takes the same lock only
/// around the write and so waits for at most one consume. YES when the marker was written.
+ (BOOL)writeANECacheClearMarkerForInstall;
/// v3.4n: checks the model files (size + sha256, about 100 ms). YES when they are intact. `detail`
/// is the first problem found (file names only) when not; `milliseconds` the time taken.
- (BOOL)verifyModelFilesWithDetail:(NSString * _Nullable * _Nullable)detail milliseconds:(nullable double *)milliseconds;
/// ~/Library/Caches/<bundle id>/com.apple.e5rt.e5bundlecache (Core ML's ANE
/// compile cache for this app). Cleared at install, and once per process if
/// MLComputePlan fails or puts < 1% of a model on the ANE (a damaged or stale
/// cache); the load is then retried.
@property (class, readonly, nonatomic, nullable) NSString *aneCachePath;
/// The SELF-HEAL marker next to it (v3.4n: kept apart from the install marker, and written only by the runtime):
/// a lazily loaded decoder function failed with a failed plan or < 1% on the ANE even after one retry, so the next
/// start-up clears the cache, at most once per CFBundleVersion (a Mac that keeps flaking cannot loop through a
/// 3-minute recompile at every start). Older builds wrote their marker here too.
@property (class, readonly, nonatomic, nullable) NSString *aneCacheClearMarkerPath;
/// The INSTALL marker next to it (v3.4n): written only by `install`, always honoured, no cap.
@property (class, readonly, nonatomic, nullable) NSString *aneCacheInstallMarkerPath;
/// Has any runtime of this process started loading models? (A test that deletes the compile cache must not run after.)
@property (class, readonly, nonatomic) BOOL anyModelLoadStartedInThisProcess;
/// Test hooks: the bundle version the once-per-version cap compares (default CFBundleVersion); the marker file
/// this runtime reads (default `aneCacheClearMarkerPath`, in the real cache folder); and the marker consumption
/// alone (YES = the cache would be cleared now, `why` says why), without clearing anything.
@property (copy, nonatomic, nullable) NSString *bundleVersionForTesting;
@property (copy, nonatomic, nullable) NSString *aneCacheClearMarkerPathForTesting;
@property (copy, nonatomic, nullable) NSString *aneCacheInstallMarkerPathForTesting;
/// ---- the model store (v3.4p)
///
/// The Core ML / Neural Engine compile cache follows the model FILES (path plus file identity), not the executable or
/// the app bundle (reports/ane-cache-keying.md). So the application runtime keeps a copy of the bundle's runtime files
/// outside the app, `Application Support/McBopomofoLM[.dev]/Models/<set id>/`, never modifies it after it was created,
/// and loads its models from there: an app update with unchanged models finds the store, and with it the compile cache,
/// as it was. The app keeps its own copy too (it stays loadable for self-repair and for a manual install).
/// The store root of a bundle identifier: the production id uses `McBopomofoLM`, the dev id `McBopomofoLM.dev`, so a
/// dev host never creates, verifies or cleans the production store; under XCTest the default is a temp folder.
+ (NSString *)modelStoreRootForBundleIdentifier:(nullable NSString *)bundleID;
/// The root for the running app's bundle identifier.
@property (class, readonly, nonatomic) NSString *modelStoreRoot;
/// The store root this runtime uses; setting it turns the store ON for a runtime made with `initWithResourcePath:`
/// (tests). Application runtimes use the default root. nil = the default.
@property (copy, nonatomic, nullable) NSString *modelStoreRootForTesting;
/// Makes sure the store holds an intact copy of this runtime's bundle models (shared by `install` and the load).
/// `root` nil = this runtime's root. Under flock on `<root>/.lock`; deletes no other set (the runtime does that after
/// its first successful load, `install` never does).
- (SlothEModelStoreResult *)ensureModelStoreAtRoot:(nullable NSString *)root;
/// Where the models are loaded from: the store copy, or the bundle (store off, or it failed). nil before the first load.
@property (readonly, nonatomic, nullable) NSString *modelDirectory;
/// "off", "created", "reused" or "fallback" (the store failed: loaded from the bundle); nil before the first load.
@property (readonly, nonatomic, nullable) NSString *modelStoreStatus;
/// How many old sets / leftover temporary folders the runtime's own clean-up (after its first successful load) deleted,
/// and how many sets it kept because another runtime still holds their lease.
@property (readonly, nonatomic) NSUInteger modelStoreSetsCollected;
@property (readonly, nonatomic) NSUInteger modelStoreTemporariesCollected;
@property (readonly, nonatomic) NSUInteger modelStoreSetsKeptForLeases;
/// Tests: the store step of the first load alone (reads the manifest snapshot, makes the store, takes the lease, or falls
/// back), the clean-up alone, and the fallback marker alone.
- (void)prepareModelStoreForTesting;
- (void)collectModelStoreGarbageForTesting;
- (void)noteModelStoreFallbackForTesting;
/// Called inside the fallback transaction (under the cache lock), after the stamp says this version has not asked yet and
/// before the marker is published: a test makes two runtimes meet here.
@property (copy, nonatomic, nullable) dispatch_block_t fallbackPublishHookForTesting;

/// Called after a marker was claimed (renamed), while the cache lock is held and before the clear: a test
/// writes a new marker here (without the lock: a writer that takes it would wait for this very consume).
@property (copy, nonatomic, nullable) dispatch_block_t markerClaimedHookForTesting;
/// Replaces the actual clearing of the compile cache inside the locked consume: called with the reason, after the claim
/// and before the cap is written and the claims are deleted; NO = the clear did not complete (the claims then stay).
/// `consumeANECacheClearMarkerForTesting:` clears nothing when this is nil.
@property (copy, nonatomic, nullable) BOOL (^clearActionForTesting)(NSString *why);
/// Called at the start of every eager step, on the load queue, before its work.
@property (copy, nonatomic, nullable) dispatch_block_t eagerStepHookForTesting;
- (BOOL)consumeANECacheClearMarkerForTesting:(NSString * _Nullable * _Nullable)why;
+ (BOOL)writeANECacheClearMarkerForInstallAtPath:(NSString *)path;
/// Test hooks (v3.4n): the next `count` placement checks (MLComputePlan) of any load fail as if Core ML had failed
/// them (process-wide); queue the load of t{length} / n{length} as a request that needs it would.
+ (void)setPlanFailuresForTesting:(NSInteger)count;
- (void)requestDecoderFunctionForTesting:(NSInteger)length next:(BOOL)next;
/// Test hook: report a lazy decoder load failure as if Core ML had returned it.
- (void)noteLazyLoadFailureForTesting:(NSInteger)length reason:(NSString *)reason anePercent:(double)anePercent;
/// Test hook: install without clearing the cache (keeps the test suite fast).
@property (assign, nonatomic) BOOL keepANECacheForTesting;
/// Test hook: the first encoder placement check reports this reason
/// ("plan_failed", or "not_on_ane" with 0% on the ANE = a collapsed placement).
@property (copy, nonatomic, nullable) NSString *simulatePlacementFailureOnceForTesting;
/// v3.4n: a failed latency probe (probe_slow) of a start-up load is not final: the runtime stays "loading"
/// (not failed) and loads that model once more after `probeRetryDelaySeconds` (30 s: the probe may have
/// been slow because the user was typing during the compile), then fails as before. Test hooks: the first
/// encoder / decoder load reports probe_slow once; the delay is shortened.
@property (assign, nonatomic) BOOL simulateProbeSlowOnceForTesting;
@property (assign, nonatomic) BOOL simulateDecoderProbeSlowOnceForTesting;
@property (assign, nonatomic) NSTimeInterval probeRetryDelaySeconds;
/// How many probe retries were scheduled (encoder + decoder).
@property (readonly, nonatomic) NSUInteger probeRetryCount;
/// Test hooks (Sol r48): how many loads (encoder or decoder, start-up or retry) have started, and the serial load
/// queue (a test parks a block on it to line a resume block up behind a suspend).
@property (readonly, nonatomic) NSUInteger loadAttemptsForTesting;
@property (readonly, nonatomic) dispatch_queue_t loadQueueForTesting;
/// v3.4n eager pass: after a successful start-up load the remaining decoder functions are compiled into the
/// Neural Engine cache, one at a time, and released at once, so that the lazy loads that follow are cache hits and not
/// a compile in the middle of typing. A flake here never marks a function failed. On for `startLoading` (the input
/// method); tests set it before `loadSynchronously`. Off for the install's `--compile-now` (it loads every function).
/// v3.4r (§27.6): the order is every t function first, then the n functions (`eagerCompileOrder`). The t steps and the
/// lazy t loads run on the utility-QoS load queue; the n steps and the lazy n loads on their own serial queue
/// (`nextLoadQueueForTesting`), so a slow Neural Engine refusal of an n function never delays a t load. Sol r58: an n
/// load or n step starts only while the n gate is open: the eager pass's t steps are done (a t whose precompile failed
/// is then loaded at once, as a lazy load would, so it ends loaded or failed) and no lazy t load is queued or running.
/// So no n compile ever starts beside a t compile; a t load never waits for an n attempt (one already under way runs
/// on; by then every t function is compiled, loaded or failed, so the t load is no compile). An n function whose
/// refusal is remembered (`aneRefusals`) is not compiled (log entry `knownRefusal`).
@property (assign, nonatomic) BOOL eagerCompileAfterLoad;
/// t32, t64, t96, n16, n32, n64, n96.
@property (class, readonly, nonatomic) NSArray<NSString *> *eagerCompileOrder;
/// v3.4r (§27.6): where this runtime remembers Neural Engine refusals of next-token functions (`SlothEANERefusals`).
/// The application's default is `+[SlothEANERefusals defaultPathForBundleIdentifier:]`; nil (tests, unless set) = this
/// runtime only. Set before the first load.
@property (copy, nonatomic, nullable) NSString *aneRefusalsPath;
/// Test hooks: the key's OS build (default `SlothEANERefusals.currentOSBuild`) and model set id (default: the bundle
/// manifest's set id). Set before the first load.
@property (copy, nonatomic, nullable) NSString *aneRefusalsOSBuildForTesting;
@property (copy, nonatomic, nullable) NSString *aneRefusalsSetIDForTesting;
/// The refusals this runtime uses; nil until the decoder's first load began.
@property (readonly, atomic, nullable) SlothEANERefusals *aneRefusals;
/// The serial queue of the next-token loads and the eager pass's n steps (tests line blocks up on it).
@property (readonly, nonatomic) dispatch_queue_t nextLoadQueueForTesting;
/// The master switch (v3.4n): AI selection turned off suspends the background work that is left: the eager steps
/// and the delayed probe retry stop before doing any work; turned on again, `startLoading` (or
/// `resumeBackgroundWork`) goes on with the remaining steps or the pending retry.
- (void)suspendBackgroundWork;
- (void)resumeBackgroundWork;
@property (readonly, nonatomic) BOOL backgroundWorkSuspended;
/// Test hook: start the pass now, on an already loaded runtime (to measure it apart from the load).
- (void)startEagerCompilePassForTesting;
@property (readonly, nonatomic) BOOL eagerCompileDone;
@property (readonly, nonatomic) double eagerCompileMilliseconds;
/// One entry per function in the order tried: @{@"name": @"t32", @"ms": @(..), @"ok": @YES/@NO, @"skipped": @YES/@NO,
/// @"knownRefusal": @YES/@NO} (skipped = not compiled: a lazy load got there first, or, with knownRefusal, the Neural
/// Engine refused it before on this OS build and model set).
@property (readonly, nonatomic) NSArray<NSDictionary<NSString *, id> *> *eagerCompileLog;
@property (copy, nonatomic, nullable) void (^installProgress)(NSString *line);

/// Loads the model on a background queue. Idempotent.
- (void)startLoading;
/// Loads the model on the calling thread (tests). Returns loaded.
- (BOOL)loadSynchronously;

/// Event counters (main thread).
@property (readonly, nonatomic) NSUInteger appliedCount;     // async in-walk result refreshed the buffer
@property (readonly, nonatomic) NSUInteger unchangedCount;   // async result arrived, same text as shown
@property (readonly, nonatomic) NSUInteger staleCount;       // result for an outdated buffer, dropped
@property (readonly, nonatomic) NSUInteger skippedCount;     // queued pass skipped, buffer already changed
@property (readonly, nonatomic) NSUInteger deferredCount;    // arrived while not in the plain composing state
@property (readonly, nonatomic) NSUInteger consumedCount;    // already applied by a commit / settle
@property (readonly, nonatomic) NSUInteger commitWaitCount;  // commit/candidate-window waited and got the result
@property (readonly, nonatomic) NSUInteger commitTimeoutCount; // waited, timed out, used the stock walk
@property (readonly, nonatomic) NSUInteger commitPartialCount; // waited, got the encoder stage only
@property (readonly, nonatomic) NSUInteger decoderRunCount;    // passes whose decoder stage scored nodes
@property (readonly, nonatomic) NSUInteger decoderPinCount;    // decoder decisions applied
@property (readonly, nonatomic) NSUInteger decoderStaleCount;  // decoder stage abandoned: buffer changed
/// End-to-end milliseconds (key event -> final result applied on the main
/// thread) of the most recent passes, oldest first (at most 4096 kept).
@property (readonly, nonatomic) NSArray<NSNumber *> *recentEndToEndMilliseconds;

/// Key event bookkeeping (main thread). The key handler brackets each key
/// event with begin/end and notes what happened in between.
- (void)beginKeystroke;
- (void)noteStockWalkMilliseconds:(double)milliseconds;
- (void)noteInWalkMilliseconds:(double)milliseconds;
- (void)noteProvisionalMilliseconds:(double)milliseconds;
- (void)noteForwardQueued;
- (void)noteForwardFromCache;
- (void)noteRerankMilliseconds:(double)milliseconds;
/// kind: "ready" (no wait), "waited", "partial" (encoder only), "timeout".
- (void)noteSettle:(NSString *)kind milliseconds:(double)milliseconds;
/// state: "on" / "off" / "loading" / "failed" / "plain".
- (void)endKeystrokeWithBufferLength:(NSUInteger)bufferLength handlerMilliseconds:(double)milliseconds state:(NSString *)state;
/// One asynchronous pass outcome: "applied", "unchanged", "stale",
/// "skipped", "deferred", "consumed". decoder: "off", "none", "scored",
/// "stale", "failed". endToEndMs < 0: not measured.
/// v3.1a: one C line per new buffer (no text): carried chars, the reset since
/// the previous buffer (none / activate / deactivate / commit_composition /
/// key / idle / moved / no_selection / unverified_backspace), the selection check (ok / mismatch /
/// na / slow) and the client's bundle identifier. v3.2e: passThrough = how many
/// printable keys the input method left to the app in the Empty state since the
/// previous C line (a count, never the keys; v3.2f: counted always, carried into
/// the context only when the client's selection can confirm the app inserted them).
- (void)noteBufferStartWithContextLength:(NSUInteger)contextLength reset:(NSString *)reset selection:(NSString *)selection client:(nullable NSString *)client passThrough:(NSUInteger)passThrough;
/// v3.1b: one X line per correction window closed (no text): entries shown,
/// chosen rank (1-based) or "esc", ms from the illegal reading to its scores
/// ("" if not ready), source (dn = decoder next-token + encoder, t1 = a T1 rule).
- (void)noteTypoWindowWithCandidates:(NSUInteger)count chosen:(NSString *)chosen readyMilliseconds:(double)readyMilliseconds source:(NSString *)source;
/// v3.2a: one G line per typing-pause gate pass (no text): requests = nodes checked, calls / cached =
/// decoder calls made / answered from the score cache, noDecision = requests the decoder could not answer,
/// pins = decisions of the pass, changed = chars of the shown text that differ from before (applied only),
/// forwardMs / decoderMs = model time, totalMs = from the pause to the result applied (< 0: not applied),
/// result = applied / stale / skipped / deferred / failed.
- (void)notePauseGateWithBufferLength:(NSUInteger)bufferLength requests:(NSInteger)requests calls:(NSInteger)calls cached:(NSInteger)cached noDecision:(NSInteger)noDecision pins:(NSInteger)pins changedChars:(NSInteger)changedChars forwardMilliseconds:(double)forwardMilliseconds decoderMilliseconds:(double)decoderMilliseconds totalMilliseconds:(double)totalMilliseconds result:(NSString *)result;
/// v3.2b: one Y line per event of the legal-but-wrong correction entry (no text). event = offered (the
/// entry was in a candidate window that opened), chosen (it was picked) or not_ready (a window opened on a
/// syllable whose entry had not been computed yet, so it was left out). slot = its 1-based position in the
/// list (0 = none), candidates = the list's length, readyMilliseconds = trigger to scores (< 0: not ready),
/// trigger = pause / arrow / open.
- (void)noteLegalEntryEvent:(NSString *)event slot:(NSInteger)slot candidates:(NSUInteger)candidates readyMilliseconds:(double)readyMilliseconds trigger:(NSString *)trigger;
@property (readonly, nonatomic) NSUInteger legalEntryOfferedCount;
@property (readonly, nonatomic) NSUInteger legalEntryChosenCount;
@property (readonly, nonatomic) NSUInteger legalEntryNotReadyCount;
/// v3.2c: one M line per input mode change (no text): mode = zh / en (the mode now), source = tap (a single
/// Shift tap), tap_reading (a tap that turned a Zhuyin reading in progress into letters), reset (a switch was
/// turned off, or the input method was activated / deactivated with English mode on).
- (void)noteInputModeChange:(NSString *)mode source:(NSString *)source;
/// v3.4j: one H line per Shift-tap mode HUD (geometry only, no text): `geometry` is the tab-separated fields
/// `idx raw verdict place pointer frame visible hud` (see the H note in the log header), `client` the app's bundle id.
- (void)noteModeHUDGeometry:(NSString *)geometry client:(nullable NSString *)client;
/// Input mode changes to English (main thread).
@property (readonly, nonatomic) NSUInteger englishModeCount;
/// Pause-gate passes: finished (any outcome), applied to the buffer, applied and changed the shown text.
@property (readonly, nonatomic) NSUInteger pauseGateRunCount;
@property (readonly, nonatomic) NSUInteger pauseGateAppliedCount;
@property (readonly, nonatomic) NSUInteger pauseGateChangedCount;
/// v3.1b: runs `job` on the compute queue after what is queued, never coalesced
/// (the pipeline's own jobs replace each other; this one must run).
- (void)submitSideComputeJob:(dispatch_block_t)job;
/// Tests: loads the v3.1b next-token functions n16..n96 (lazily, as on the
/// first illegal reading) and waits for them; YES when all four answer.
- (BOOL)loadNextTokenFunctionsForTesting:(NSTimeInterval)timeout;
- (void)noteAsyncResult:(NSString *)result bufferLength:(NSUInteger)bufferLength queueMilliseconds:(double)queueMilliseconds forwardMilliseconds:(double)forwardMilliseconds decoderMilliseconds:(double)decoderMilliseconds decoderCalls:(NSInteger)decoderCalls pins:(NSInteger)pins decoder:(NSString *)decoder inWalkMilliseconds:(double)inWalkMilliseconds endToEndMilliseconds:(double)endToEndMilliseconds;
/// Blocks until pending log writes are on disk (tests).
- (void)flushLog;

#ifdef __cplusplus
/// Non-null only after a successful load.
- (nullable McBopomofoSlothE::Engine *)engine;
/// In-walk configuration, config A' (walk2/frozen_final2.json, 25M): beta 0.3, gamma 0,
/// illegal-char penalty -15, variant guard on.
- (McBopomofoSlothE::InWalkParams)inWalkParams;
/// Non-null only after the decoder loaded.
- (nullable McBopomofoSlothE::Decoder *)decoder;
/// Decoder gate, v3.4: whole-buffer scoring, lambda 1, tau 0.5, top-3, right text capped at 24 chars. The hidden
/// defaults key SlothEDecoderFullBuffer = NO gives the v3.0-v3.3 gate (DecoderParams::V2(), config A': lambda 2,
/// candidate span only); SlothEDecoderSuffixCapChars sets the cap.
- (McBopomofoSlothE::DecoderParams)decoderParams;
- (McBopomofoSlothE::DecoderScoreCache *)decoderScoreCache;
#endif

@end

NS_ASSUME_NONNULL_END
