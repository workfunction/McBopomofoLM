// McBopomofoLM v3.4r: remembered candidate picks (learned-picks.json), kept across restarts.
//
// What is learned: a candidate-window pick that changed the text of a node. The key is the node's reading span
// (its syllables joined with "-", e.g. "ㄒㄧㄝˇ" or "ㄢˋ-ㄐㄧㄢˋ"), the value the word she picked. No left context:
// the replay of her correction log showed that the same correction comes back in new sentences
// (reports/v34r-learning-design.md).
//
// The rule, per key (her picks on exactly that span, newest last):
//   - proposal: the two newest picks are the same value, and the older of them is at most `lifeSeconds` (30 days)
//     older than the newer one. So the first pick teaches nothing yet, the second identical one does.
//   - abstain: the two newest picks differ (in both directions, 在 -> 再 then 再 -> 在, or to two other words):
//     no proposal. A later pick re-resolves it: two identical picks in a row make that value the proposal again.
//   - undo: when a node the learned value had set ends up committed with other text (a pick, Tab, a retype), the
//     caller reports that text as a pick on the key, so the two newest differ and the proposal is gone at once.
// The caller reports picks at commit only (KeyHandler): a pick in a buffer that is erased or cancelled teaches
// nothing. Each commit path is covered, and a pick counts when its span of text is in the committed text unchanged.
//   - expiry: a key is forgotten `lifeSeconds` after it was last touched: its newest pick, or the last time its
//     proposal was applied ("used").
//   - at most `capacity` (2000) keys; the least recently touched goes first.
// Applying a proposal is the caller's job (KeyHandler: like a user-override suggestion, so the decoder gate does not
// revise it, and a pick in the buffer still replaces it).
//
// Switch: the hidden preference SlothELearnedPicksEnabled (Bool, default YES), followed at run time (KVO). Off =
// nothing is learned, proposed or written; the file is kept as it is. `forgetAll` (the menu item 「清除記住的選字」)
// works whether it is on or off.
//
// Threads (Sol r53/r54): nothing here blocks a keystroke or the menu on disk. The file is loaded on the store's queue
// when the path is set; until then nothing is proposed. Lookups read an immutable snapshot (a shared pointer swapped
// under a lock that guards only the swap and the forget counters); every change and every write runs on the queue,
// and `forgetAll` does not wait for it (only, Sol r56, for a rename already under way). Turning the switch off and `forgetAll` post
// SlothELearnedPicksDidReleaseNotification on the main thread, so key handlers drop the overrides the store set in
// the buffer on screen (only nodes the store still owns: one she picked, even the same word, stays).
//
// The file: ~/Library/Application Support/McBopomofoLM/learned-picks.json (the dev build: McBopomofoLM.dev), JSON,
// mode 0600, written on this object's own serial queue through a temporary file (unlinked first, created
// exclusively without following links, 0600) renamed over it. It is read without following a symlink, and a path
// that is a symlink or not a regular file is neither read nor replaced. Local only: nothing is sent anywhere.

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// The hidden defaults key: SlothELearnedPicksEnabled (Bool, default YES when not set).
FOUNDATION_EXPORT NSString *const SlothELearnedPicksEnabledDefaultsKey;
/// Posted on the main thread (object: the store) when the switch goes off and after forgetAll.
FOUNDATION_EXPORT NSNotificationName const SlothELearnedPicksDidReleaseNotification;

@interface SlothELearnedPicks : NSObject

/// path == nil: never reads or writes (nothing is learned either). defaults: where the switch is read (tests pass
/// their own); nil = the standard defaults.
- (instancetype)initWithPath:(nullable NSString *)path defaults:(nullable NSUserDefaults *)defaults NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/// Where the file is (set once the application knows its bundle id). Setting it drops the in-memory state, which is
/// read again from the new file on first use.
@property (atomic, copy, nullable) NSString *path;

/// The switch and a path. One atomic load.
@property (readonly, nonatomic) BOOL enabled;
- (void)refreshEnabled;

/// A pick that changed the text of a node with this reading span to `value` (also a pick against a learned value).
- (void)notePickWithReading:(NSString *)reading value:(NSString *)value;
/// The learned value for a node with exactly this reading span, or nil.
- (nullable NSString *)proposalForReading:(NSString *)reading;
/// The proposal was applied to a node: extends the key's life.
- (void)noteAppliedReading:(NSString *)reading value:(NSString *)value;
/// Forgets everything: the in-memory state, the file and its temporary file. Returns at once (Sol r54): lookups see
/// an empty store immediately; the file is deleted and a pending write cancelled on the store's queue, and nothing
/// queued before the call brings the old data back. A write whose rename is under way finishes first (Sol r56: one
/// rename(2)); no write reaches the file after this returns.
- (void)forgetAll;
/// Waits until every change queued so far is applied, and writes the file now if it changed.
- (void)flush;
/// YES once the file was read (or found missing). Until then nothing is proposed.
@property (readonly, nonatomic) BOOL loaded;

/// Limits (defaults: 2000 keys, 30 days; a change of picks is written after 1 s, a change of "used" times at most
/// `usedSaveIntervalSeconds` (300) after the previous write). Tests lower them.
@property (atomic, assign) NSTimeInterval usedSaveIntervalSeconds;
@property (atomic, assign) NSUInteger capacity;
@property (atomic, assign) NSTimeInterval lifeSeconds;
/// Tests: the clock.
@property (atomic, copy, nullable) NSDate * (^clockForTesting)(void);
/// Tests: runs on the store's queue after the temporary file is written, before it replaces the file.
@property (atomic, copy, nullable) void (^beforeRenameHookForTesting)(void);
/// Tests (Sol r56): runs on the store's queue after the forget check passed, right before the rename, with the lock
/// that forgetAll waits for held (calling forgetAll on the queue from here would deadlock).
@property (atomic, copy, nullable) void (^renameLockedHookForTesting)(void);
/// Tests: wait for the queue; hold / release the queue (the load waits with it).
- (void)waitForTesting;
- (void)suspendQueueForTesting;
- (void)resumeQueueForTesting;
/// Tests: number of keys, one key's picks as [[value, seconds since 1970], ...] and its "used" time (0 = none).
@property (readonly, nonatomic) NSUInteger keyCountForTesting;
- (nullable NSArray<NSArray *> *)picksForReadingForTesting:(NSString *)reading;
- (NSTimeInterval)usedForReadingForTesting:(NSString *)reading;

@end

NS_ASSUME_NONNULL_END
