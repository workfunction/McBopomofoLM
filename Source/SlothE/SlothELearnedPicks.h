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


// v3.4s: auto-learned phrases (learned-phrases.json, next to learned-picks.json), kept across restarts.
//
// Her words that the lexicon lacks (e.g. 重置: data.txt has only 重製 for ㄔㄨㄥˊ-ㄓˋ). The caller (KeyHandler) reports,
// at commit and for committed text only, at most once per phrase and buffer (Sol r61), changes first:
//   - a change: a temporary phrase that was shown and committed with other text (if one buffer both keeps and changes
//     it, it is a change);
//   - a use: a temporary phrase that was shown and committed unchanged;
//   - a fix: a 2-4 syllable word made of single-char nodes, one of which she fixed (a window pick or an in-buffer
//     homophone retype), with closed-class chars trimmed from its ends, that no lexicon or user phrase has.
// The rule (lab/corrlog/phrases_rule.json; replay in reports/v34-app.md §28):
//   - the same reading -> word fixed in 2 commits at most `lifeSeconds` (30 days) apart becomes temporary;
//   - a temporary phrase is a user phrase in the language model (score 0) and its node is fixed like a remembered
//     pick, so the decoder gate leaves it; it lives `lifeSeconds` after its last use. Lookups check the time (Sol r61):
//     an expired phrase is gone at once, and `version` changes so the language model drops it; the list is pruned
//     on the queue afterwards;
//   - `usesToPromote` (3) uses while temporary make it permanent: it is added to `permanentPhrasesPath`
//     (learned-phrases.txt in her user phrase folder, user-phrase format, the file 「編輯自動加入的詞」 opens) under
//     one "# 自動加入 YYYY-MM-DD" line per date, and leaves this store;
//   - a change drops a temporary phrase at once. A permanent line she deletes is gone: nothing here remembers it,
//     so it comes back only if she fixes the word twice again.
//   - at most `capacity` (500) entries, the least recently touched first.
// The permanent file is never written in place (Sol r61): on the queue the file is read (no symlink, a regular file),
// the line is added to that text (her lines kept byte for byte), the whole text goes to a new temporary file next to
// it (O_EXCL|O_NOFOLLOW, the file's own mode, 0600 for a new file), and it is renamed over the file only if the file
// is still the one read (inode, mtime, size; absent stays absent) and the switch is still on. A changed file is tried
// once more; then the phrase stays temporary (the next use tries again). Her data.txt is never written. The last
// checks and the rename hold a lock that the switch and forgetAll take (Sol r62): off or forget either comes first
// (nothing is written) or waits for that one rename. A save of the file in an editor that still holds the old text
// can drop a promoted line; it is then gone, like a line she deletes (Sol r62, accepted).
// SlothELearnedPhrasesDidPromoteNotification (main thread) then asks the key handlers to reload the user phrases.
// Switches (hidden, default YES, followed at run time): SlothELearnedPhrasesEnabled (this store: off = nothing
// learned, applied or written; the file is kept) and SlothEUserPhrasesProtectedEnabled (her own user phrases, data.txt
// and learned-phrases.txt, are fixed like remembered picks, so the decoder gate leaves them). Turning either off, and
// `forgetAll` (「清除記住的選字」, the temporary list only), post SlothELearnedPhrasesDidReleaseNotification so key
// handlers release the nodes they fixed for it (Sol r61). Threads, the json file and forget: as SlothELearnedPicks.

/// The hidden defaults keys (Bool, default YES when not set).
FOUNDATION_EXPORT NSString *const SlothELearnedPhrasesEnabledDefaultsKey;
FOUNDATION_EXPORT NSString *const SlothEUserPhrasesProtectedDefaultsKey;
/// Posted on the main thread (object: the store) after a phrase was added to the permanent file.
FOUNDATION_EXPORT NSNotificationName const SlothELearnedPhrasesDidPromoteNotification;
/// Posted on the main thread (object: the store) when a switch goes off and after forgetAll. userInfo: the two keys
/// below (NSNumber Bool): release the nodes fixed for temporary phrases / for her own user phrases.
FOUNDATION_EXPORT NSNotificationName const SlothELearnedPhrasesDidReleaseNotification;
FOUNDATION_EXPORT NSString *const SlothELearnedPhrasesReleaseTemporaryKey;
FOUNDATION_EXPORT NSString *const SlothELearnedPhrasesReleaseUserPhrasesKey;

@interface SlothELearnedPhrases : NSObject

- (instancetype)initWithPath:(nullable NSString *)path defaults:(nullable NSUserDefaults *)defaults NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/// learned-phrases.json; nil = nothing is learned, read or written. Set: the file is read on the queue.
@property (atomic, copy, nullable) NSString *path;
/// The permanent file (learned-phrases.txt in her user phrase folder); nil = nothing is promoted (phrases stay
/// temporary). A test host never has one unless a test sets it.
@property (atomic, copy, nullable) NSString *permanentPhrasesPath;
/// The phrases switch and a path.
@property (readonly, nonatomic) BOOL enabled;
/// The protection switch for her own user phrases (independent of the path).
@property (readonly, nonatomic) BOOL protectsUserPhrases;
@property (readonly, nonatomic) BOOL loaded;

- (void)noteFixWithReading:(NSString *)reading word:(NSString *)word;
- (void)noteUseWithReading:(NSString *)reading word:(NSString *)word;
- (void)noteChangeWithReading:(NSString *)reading word:(NSString *)word;
/// Is reading -> word a temporary phrase now (switch on, not expired)?
- (BOOL)isTemporaryReading:(NSString *)reading word:(NSString *)word;
/// Changes whenever the temporary set changes, a switch changes, or a temporary phrase expires (checked here: the
/// language model's cheap change check).
@property (readonly, nonatomic) uint64_t version;
/// The temporary phrases now (not expired) as [[reading, word], ...] (empty when off).
- (NSArray<NSArray<NSString *> *> *)temporaryPhrases;
- (void)forgetAll;
- (void)flush;

@property (atomic, assign) NSUInteger capacity;
@property (atomic, assign) NSTimeInterval lifeSeconds;
@property (atomic, assign) NSUInteger usesToPromote;
@property (atomic, copy, nullable) NSDate * (^clockForTesting)(void);
/// Tests: runs on the queue after the permanent file's new text is in the temporary file, right before the checks
/// that precede the rename (the switch, then the file's identity).
@property (atomic, copy, nullable) void (^beforePermanentRenameHookForTesting)(void);
/// Tests (Sol r62): runs on the queue right before the permanent file's rename, after the checks passed, with the lock
/// held that the switch and forgetAll wait for (changing the switch or calling forgetAll on this thread deadlocks).
@property (atomic, copy, nullable) void (^permanentRenameLockedHookForTesting)(void);
/// Tests: the write of the permanent file's temporary file fails after this many bytes (-1 = never; default).
@property (atomic, assign) NSInteger permanentWriteLimitForTesting;
/// Tests: runs in temporaryPhrases after it took the snapshot, before it reads it.
@property (atomic, copy, nullable) void (^snapshotTakenHookForTesting)(void);
- (void)waitForTesting;
/// Tests: [fixes, temporary (0/1), uses, last] of one entry, or nil.
- (nullable NSArray<NSNumber *> *)entryForTestingReading:(NSString *)reading word:(NSString *)word;

@end

NS_ASSUME_NONNULL_END
