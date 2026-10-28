// McBopomofoLM v3.4q: the opt-in correction log (corrections.jsonl).
//
// Unlike latency.log this file holds REAL TEXT (what the models showed and what the user changed it to), so it is
// OFF by default and has no menu item: only the hidden preference SlothECorrectionLogEnabled (Bool, default NO)
// turns it on. The preference is followed at run time (KVO on the defaults key, plus a re-read when a client is
// activated), so `defaults write ... -bool true` needs no restart.
// While it is off nothing is created, written or kept, and the cost of every hook is one cached Bool check.
//
// The file is JSON Lines (UTF-8, one object per event, "v":1 and "ts" in ISO 8601 with the local offset) in
//   ~/Library/Application Support/McBopomofoLM/corrections.jsonl      (the dev build: McBopomofoLM.dev)
// created with mode 0600 only when the first event is written. All formatting and IO happen on this object's own
// serial utility queue; callers hand over a block that builds the event dictionary there. Entries older than 30
// days are pruned (checked at most once a day, off the main thread, so an entry lives under 31 days), and the file
// never grows past 20 MB (the oldest entries are dropped). Turning the preference off closes the file and keeps it;
// it takes effect before the setter returns, and nothing is created, rewritten or appended after it. The file is
// made private (0600) whatever it was, never written through a symlink, and made again if it was deleted.

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// The hidden defaults key: SlothECorrectionLogEnabled (Bool, default NO).
FOUNDATION_EXPORT NSString *const SlothECorrectionLogEnabledDefaultsKey;

@interface SlothECorrectionLog : NSObject

/// path == nil: never writes. defaults: where the preference is read (tests pass a suite); the runtime passes nil
/// for the standard defaults.
- (instancetype)initWithPath:(nullable NSString *)path defaults:(nullable NSUserDefaults *)defaults NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/// Where the file goes (settable once the application knows its bundle id; tests).
@property (atomic, copy, nullable) NSString *path;

/// The cached preference (and a path to write to). One atomic load.
@property (readonly, nonatomic) BOOL enabled;
/// Re-reads the preference. Turning it off closes the file (on the queue) and keeps it.
- (void)refreshEnabled;

/// Ids, process wide: events in the order they were made (a pick_result names its pick), composing buffers in the
/// order they got their first event, and the id of this process run (its start time, seconds since 1970).
- (uint64_t)nextEventID;
- (uint64_t)nextBufferID;
@property (readonly, nonatomic) uint64_t runID;

/// Any thread. Nothing happens while the log is off. `builder` runs on the log queue and returns the event (without
/// "v", "ts" and "run", which are added); the line is written only if the log is still on then.
- (void)enqueueEvent:(NSDictionary<NSString *, id> * (^)(void))builder;
/// Waits until everything enqueued so far has been written (or dropped).
- (void)flush;

/// Limits (defaults: 20 MB, 30 days). Tests lower them.
@property (atomic, assign) unsigned long long maxBytes;
@property (atomic, assign) NSTimeInterval retentionSeconds;
/// Tests: the clock for "ts" and the pruning.
@property (atomic, copy, nullable) NSDate * (^clockForTesting)(void);
/// Tests: is the file open right now (queue-confined state, read on the queue)? / how many times was the file
/// rewritten (pruned or cut to the size limit)?
@property (readonly, nonatomic) BOOL isOpenForTesting;
@property (readonly, nonatomic) NSUInteger rewriteCountForTesting;
/// Tests: forget that the daily check ran, so the next write checks again.
- (void)resetMaintenanceForTesting;

@end

NS_ASSUME_NONNULL_END
