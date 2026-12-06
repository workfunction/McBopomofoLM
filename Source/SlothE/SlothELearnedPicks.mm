// McBopomofoLM v3.4r: remembered candidate picks (learned-picks.json). See SlothELearnedPicks.h.

#import "SlothELearnedPicks.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

NSString *const SlothELearnedPicksEnabledDefaultsKey = @"SlothELearnedPicksEnabled";
NSNotificationName const SlothELearnedPicksDidReleaseNotification = @"SlothELearnedPicksDidReleaseNotification";

static void *kLearnedEnabledObservationContext = &kLearnedEnabledObservationContext;
static const NSUInteger kDefaultCapacity = 2000;
static const NSTimeInterval kDefaultLifeSeconds = 30.0 * 24.0 * 3600.0;
static const size_t kPicksPerKey = 4;            // the rule looks at the newest two; a few more for the record
static const double kPickSaveDelaySeconds = 1.0;          // picks changed: written after this
static const double kDefaultUsedSaveIntervalSeconds = 300; // only "used" times changed: at most this after the last write
static const off_t kMaxFileBytes = 8 * 1024 * 1024;

namespace {
struct Pick {
    std::string value;
    double time = 0;
};
struct Entry {
    std::vector<Pick> picks;  // oldest first
    double used = 0;          // last time the proposal was applied (0 = never)
    double touched() const { return std::max(used, picks.empty() ? 0.0 : picks.back().time); }
};
using Map = std::unordered_map<std::string, Entry>;

// The rule (SlothELearnedPicks.h). nullptr: no proposal.
const std::string *ProposalOf(const Entry &entry, double now, double life)
{
    size_t n = entry.picks.size();
    if (n < 2 || now - entry.touched() > life) {
        return nullptr;
    }
    const Pick &newer = entry.picks[n - 1];
    const Pick &older = entry.picks[n - 2];
    if (newer.value != older.value || newer.time - older.time > life) {
        return nullptr;  // not yet learned, or she picked two different words last (abstain)
    }
    return &newer.value;
}

void Prune(Map *map, double now, double life, NSUInteger cap)
{
    for (auto it = map->begin(); it != map->end();) {
        it = now - it->second.touched() > life ? map->erase(it) : std::next(it);
    }
    while (map->size() > cap) {
        map->erase(std::min_element(map->begin(), map->end(), [](const auto &a, const auto &b) {
            return a.second.touched() < b.second.touched();
        }));
    }
}

void PostRelease(id object)
{
    void (^post)(void) = ^{
        [NSNotificationCenter.defaultCenter postNotificationName:SlothELearnedPicksDidReleaseNotification object:object];
    };
    if (NSThread.isMainThread) {
        post();
    } else {
        dispatch_async(dispatch_get_main_queue(), post);
    }
}
}  // namespace

@implementation SlothELearnedPicks {
    NSUserDefaults *_defaults;
    dispatch_queue_t _queue;
    std::atomic<bool> _enabled;
    std::atomic<bool> _hasPath;
    std::atomic<bool> _loaded;
    NSString *_path;  // @synchronized(self)

    // The snapshot lookups read; the mutex guards the pointer and the two forget counters.
    std::mutex _snapshotMutex;
    // Sol r56: held across a write's forget check and its rename, and by forgetAll while it counts itself (taken
    // before _snapshotMutex, never the other way round)
    std::mutex _renameMutex;
    std::shared_ptr<const Map> _snapshot;
    uint64_t _forgetsAsked;  // forgetAll calls (any thread)
    uint64_t _forgetsDone;   // forgets the queue carried out: while fewer, the queue publishes nothing (Sol r54)

    // queue only
    Map _master;
    bool _dirty;
    double _lastSave;
    double _saveAt;  // when the next scheduled write runs (0 = none)
}

@synthesize capacity = _capacity;
@synthesize lifeSeconds = _lifeSeconds;
@synthesize usedSaveIntervalSeconds = _usedSaveIntervalSeconds;
@synthesize clockForTesting = _clockForTesting;
@synthesize beforeRenameHookForTesting = _beforeRenameHookForTesting;
@synthesize renameLockedHookForTesting = _renameLockedHookForTesting;

- (instancetype)initWithPath:(NSString *)path defaults:(NSUserDefaults *)defaults
{
    self = [super init];
    if (self) {
        _defaults = defaults != nil ? defaults : NSUserDefaults.standardUserDefaults;
        _queue = dispatch_queue_create("org.openvanilla.McBopomofoLM.slothe.learnedpicks", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
        _capacity = kDefaultCapacity;
        _lifeSeconds = kDefaultLifeSeconds;
        _usedSaveIntervalSeconds = kDefaultUsedSaveIntervalSeconds;
        _dirty = false;
        _lastSave = 0;
        _saveAt = 0;
        _forgetsAsked = 0;
        _forgetsDone = 0;
        _loaded.store(false);
        _enabled.store([self _switchValue]);
        [_defaults addObserver:self forKeyPath:SlothELearnedPicksEnabledDefaultsKey options:0 context:kLearnedEnabledObservationContext];
        self.path = path;
    }
    return self;
}

- (void)dealloc
{
    [_defaults removeObserver:self forKeyPath:SlothELearnedPicksEnabledDefaultsKey context:kLearnedEnabledObservationContext];
}

- (void)observeValueForKeyPath:(NSString *)keyPath ofObject:(id)object change:(NSDictionary *)change context:(void *)context
{
    if (context == kLearnedEnabledObservationContext) {
        [self refreshEnabled];
    } else {
        [super observeValueForKeyPath:keyPath ofObject:object change:change context:context];
    }
}

- (BOOL)_switchValue
{
    id value = [_defaults objectForKey:SlothELearnedPicksEnabledDefaultsKey];
    return value == nil ? YES : [value boolValue];
}

/// Off: key handlers are told to drop the overrides this store set (Sol r53).
- (void)refreshEnabled
{
    bool on = [self _switchValue];
    bool was = _enabled.exchange(on, std::memory_order_acq_rel);
    if (was && !on) {
        PostRelease(self);
    }
}

- (BOOL)enabled
{
    return _enabled.load(std::memory_order_acquire) && _hasPath.load(std::memory_order_acquire);
}

- (BOOL)loaded
{
    return _loaded.load(std::memory_order_acquire);
}

- (NSString *)path
{
    @synchronized(self) {
        return _path;
    }
}

/// The new file is read on the queue; until then nothing is proposed.
- (void)setPath:(NSString *)path
{
    NSString *copy = [path copy];
    @synchronized(self) {
        _path = copy;
    }
    _hasPath.store(copy != nil);
    _loaded.store(false);
    [self _publish:nullptr];
    dispatch_async(_queue, ^{
        self->_master = copy != nil ? [self _readFile:copy now:[self _now]] : Map();
        self->_dirty = false;
        [self _publishFromQueue:std::make_shared<const Map>(self->_master)];
        self->_loaded.store(copy != nil, std::memory_order_release);
    });
}

- (double)_now
{
    NSDate * (^clock)(void) = self.clockForTesting;
    return (clock != nil ? clock() : [NSDate date]).timeIntervalSince1970;
}

- (std::shared_ptr<const Map>)_currentSnapshot
{
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    return _snapshot;
}

- (void)_publish:(std::shared_ptr<const Map>)snapshot
{
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    _snapshot = std::move(snapshot);
}

/// Queue: publishes, unless a forget was asked that the queue has not carried out (its data must not come back).
- (void)_publishFromQueue:(std::shared_ptr<const Map>)snapshot
{
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    if (_forgetsAsked == _forgetsDone) {
        _snapshot = std::move(snapshot);
    }
}

- (bool)_forgetPending
{
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    return _forgetsAsked != _forgetsDone;
}

#pragma mark - Public

- (NSString *)proposalForReading:(NSString *)reading
{
    if (!self.enabled || !self.loaded || reading.length == 0) {
        return nil;
    }
    std::shared_ptr<const Map> snapshot = [self _currentSnapshot];
    if (snapshot == nullptr) {
        return nil;
    }
    auto it = snapshot->find(std::string(reading.UTF8String));
    if (it == snapshot->end()) {
        return nil;
    }
    const std::string *value = ProposalOf(it->second, [self _now], self.lifeSeconds);
    return value != nullptr ? @(value->c_str()) : nil;
}

- (void)notePickWithReading:(NSString *)reading value:(NSString *)value
{
    if (!self.enabled || reading.length == 0 || value.length == 0) {
        return;
    }
    double now = [self _now];
    std::string r(reading.UTF8String), v(value.UTF8String);
    dispatch_async(_queue, ^{
        if (!self.enabled) {
            return;
        }
        Entry &entry = self->_master[r];
        entry.picks.push_back(Pick {v, now});
        if (entry.picks.size() > kPicksPerKey) {
            entry.picks.erase(entry.picks.begin(), entry.picks.end() - static_cast<std::ptrdiff_t>(kPicksPerKey));
        }
        Prune(&self->_master, now, self.lifeSeconds, self.capacity);
        [self _publishFromQueue:std::make_shared<const Map>(self->_master)];
        [self _scheduleSaveAt:now + kPickSaveDelaySeconds now:now];
    });
}

- (void)noteAppliedReading:(NSString *)reading value:(NSString *)value
{
    if (!self.enabled || reading.length == 0 || value.length == 0) {
        return;
    }
    double now = [self _now];
    std::string r(reading.UTF8String), v(value.UTF8String);
    dispatch_async(_queue, ^{
        auto it = self->_master.find(r);
        if (!self.enabled || it == self->_master.end()) {
            return;
        }
        const std::string *proposal = ProposalOf(it->second, now, self.lifeSeconds);
        if (proposal == nullptr || *proposal != v) {
            return;
        }
        it->second.used = now;
        // lookups read the snapshot: it gets the new time when its own copy is more than a day old (so a key in
        // daily use never expires there; a copy per key and day at most)
        std::shared_ptr<const Map> snapshot = [self _currentSnapshot];
        auto seen = snapshot != nullptr ? snapshot->find(r) : Map::const_iterator();
        if (snapshot == nullptr || seen == snapshot->end() || seen->second.touched() < now - 86400.0) {
            [self _publishFromQueue:std::make_shared<const Map>(self->_master)];
        }
        // Sol r53: throttled against the last write, so the time reaches the file within the interval
        [self _scheduleSaveAt:std::max(now, self->_lastSave + self.usedSaveIntervalSeconds) now:now];
    });
}

/// Sol r54: does not wait for the queue. Lookups see an empty store at once; the queue then drops what it holds,
/// cancels the pending write and deletes the file. A change or a write queued before this publishes and writes
/// nothing (`_forgetPending`), so the old data cannot come back.
/// Sol r56: it waits only for a rename already under way (one rename(2), never the queue), so no write can land in
/// the file after it returns.
- (void)forgetAll
{
    uint64_t ticket = 0;
    {
        std::lock_guard<std::mutex> renameLock(_renameMutex);
        std::lock_guard<std::mutex> lock(_snapshotMutex);
        ticket = ++_forgetsAsked;
        _snapshot = std::make_shared<const Map>();
    }
    NSString *path = self.path;  // the file of the moment of the call
    dispatch_async(_queue, ^{
        self->_master.clear();
        self->_dirty = false;
        self->_saveAt = 0;  // a timer still due finds nothing to write
        for (NSString *p in path != nil ? @[ path, [path stringByAppendingString:@".tmp"] ] : @[]) {
            struct stat st;
            if (lstat(p.fileSystemRepresentation, &st) == 0 && S_ISREG(st.st_mode)) {
                unlink(p.fileSystemRepresentation);
            }
        }
        std::lock_guard<std::mutex> lock(self->_snapshotMutex);
        self->_forgetsDone = ticket;
        if (self->_forgetsAsked == ticket) {
            self->_snapshot = std::make_shared<const Map>();
        }
    });
    PostRelease(self);
}

- (void)flush
{
    dispatch_sync(_queue, ^{
        [self _saveOnQueue];
    });
}

- (void)waitForTesting
{
    dispatch_sync(_queue, ^{});
}

- (void)suspendQueueForTesting
{
    dispatch_suspend(_queue);
}

- (void)resumeQueueForTesting
{
    dispatch_resume(_queue);
}

- (NSUInteger)keyCountForTesting
{
    __block NSUInteger n = 0;
    double now = [self _now];
    dispatch_sync(_queue, ^{
        Prune(&self->_master, now, self.lifeSeconds, self.capacity);
        n = self->_master.size();
    });
    return n;
}

- (NSArray<NSArray *> *)picksForReadingForTesting:(NSString *)reading
{
    __block NSMutableArray *out = nil;
    std::string r(reading.UTF8String);
    dispatch_sync(_queue, ^{
        auto it = self->_master.find(r);
        if (it != self->_master.end()) {
            out = [NSMutableArray array];
            for (const Pick &p : it->second.picks) {
                [out addObject:@[ @(p.value.c_str()), @(p.time) ]];
            }
        }
    });
    return out;
}

- (NSTimeInterval)usedForReadingForTesting:(NSString *)reading
{
    __block double used = 0;
    std::string r(reading.UTF8String);
    dispatch_sync(_queue, ^{
        auto it = self->_master.find(r);
        used = it != self->_master.end() ? it->second.used : 0;
    });
    return used;
}

#pragma mark - The file (queue)

/// A missing, unreadable or malformed file, a symlink or anything that is not a regular file gives an empty map.
- (Map)_readFile:(NSString *)path now:(double)now
{
    Map map;
    int fd = open(path.fileSystemRepresentation, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return map;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > kMaxFileBytes) {
        close(fd);
        return map;
    }
    NSMutableData *data = [NSMutableData dataWithLength:static_cast<NSUInteger>(st.st_size)];
    size_t got = 0;
    while (got < data.length) {
        ssize_t n = read(fd, static_cast<char *>(data.mutableBytes) + got, data.length - got);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        got += static_cast<size_t>(n);
    }
    close(fd);
    NSDictionary *root = got == data.length ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    NSArray *keys = [root isKindOfClass:[NSDictionary class]] ? root[@"keys"] : nil;
    if (![keys isKindOfClass:[NSArray class]]) {
        return map;
    }
    for (NSDictionary *k in keys) {
        if (![k isKindOfClass:[NSDictionary class]] || ![k[@"r"] isKindOfClass:[NSString class]] || ![k[@"p"] isKindOfClass:[NSArray class]]) {
            continue;
        }
        Entry entry;
        for (NSArray *p in k[@"p"]) {
            if ([p isKindOfClass:[NSArray class]] && p.count == 2 && [p[0] isKindOfClass:[NSString class]] && [p[1] isKindOfClass:[NSNumber class]]) {
                entry.picks.push_back(Pick {std::string([p[0] UTF8String]), [p[1] doubleValue]});
            }
        }
        if (entry.picks.empty()) {
            continue;
        }
        std::sort(entry.picks.begin(), entry.picks.end(), [](const Pick &a, const Pick &b) { return a.time < b.time; });
        if (entry.picks.size() > kPicksPerKey) {
            entry.picks.erase(entry.picks.begin(), entry.picks.end() - static_cast<std::ptrdiff_t>(kPicksPerKey));
        }
        entry.used = [k[@"u"] isKindOfClass:[NSNumber class]] ? [k[@"u"] doubleValue] : 0;
        map[std::string([k[@"r"] UTF8String])] = std::move(entry);
    }
    Prune(&map, now, self.lifeSeconds, self.capacity);
    return map;
}

/// Queue: a write at `at` (seconds since 1970); an earlier one already scheduled covers it.
- (void)_scheduleSaveAt:(double)at now:(double)now
{
    _dirty = true;
    if (_saveAt > 0 && _saveAt <= at) {
        return;
    }
    _saveAt = at;
    __weak SlothELearnedPicks *weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(std::max(0.0, at - now) * NSEC_PER_SEC)), _queue, ^{
        [weakSelf _saveOnQueue];
    });
}

/// Queue: writes the map if it changed and the switch is on (newest-touched key first), and publishes it.
- (void)_saveOnQueue
{
    _saveAt = 0;
    if (!_dirty) {
        return;
    }
    _dirty = false;
    NSString *path = self.path;
    if (path == nil || !self.enabled || [self _forgetPending]) {
        return;  // a pending forget deletes the file and clears what this would write
    }
    double now = [self _now];
    _lastSave = now;
    Prune(&_master, now, self.lifeSeconds, self.capacity);
    [self _publishFromQueue:std::make_shared<const Map>(_master)];
    std::vector<const Map::value_type *> order;
    for (const auto &e : _master) {
        order.push_back(&e);
    }
    std::sort(order.begin(), order.end(), [](const auto *a, const auto *b) { return a->second.touched() > b->second.touched(); });
    NSMutableArray *keys = [NSMutableArray arrayWithCapacity:order.size()];
    for (const auto *e : order) {
        NSMutableArray *picks = [NSMutableArray array];
        for (const Pick &p : e->second.picks) {
            [picks addObject:@[ @(p.value.c_str()), @(p.time) ]];
        }
        NSMutableDictionary *k = [@{ @"r" : @(e->first.c_str()), @"p" : picks } mutableCopy];
        if (e->second.used > 0) {
            k[@"u"] = @(e->second.used);
        }
        [keys addObject:k];
    }
    NSData *json = [NSJSONSerialization dataWithJSONObject:@{ @"v" : @1, @"keys" : keys } options:0 error:nil];
    if (json != nil) {
        [self _writeData:json toPath:path];
    }
}

/// Queue: replaces the file through a temporary file made here and nowhere else. A path that is a symlink or not a
/// regular file is left alone (nothing is written).
- (void)_writeData:(NSData *)data toPath:(NSString *)path
{
    NSString *dir = path.stringByDeletingLastPathComponent;
    if (![NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions : @(0700)} error:nil]) {
        return;
    }
    struct stat st;
    if (lstat(path.fileSystemRepresentation, &st) == 0 && !S_ISREG(st.st_mode)) {
        return;
    }
    NSString *temporary = [path stringByAppendingString:@".tmp"];
    unlink(temporary.fileSystemRepresentation);
    int fd = open(temporary.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        return;
    }
    BOOL ok = fchmod(fd, 0600) == 0;
    const char *bytes = static_cast<const char *>(data.bytes);
    size_t left = data.length;
    while (ok && left > 0) {
        ssize_t n = write(fd, bytes, left);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            ok = NO;
            break;
        }
        bytes += n;
        left -= static_cast<size_t>(n);
    }
    close(fd);
    void (^hook)(void) = self.beforeRenameHookForTesting;
    if (hook != nil) {
        hook();
    }
    // Sol r55: a forget that arrived while this was writing wins (its deletion is queued behind this block). Sol r56:
    // the check and the rename hold _renameMutex, which forgetAll takes to count itself, so a forget either comes
    // before the check (no rename) or waits for this one rename and then deletes the file: it cannot return between them.
    BOOL renamed = NO;
    if (ok) {
        std::lock_guard<std::mutex> lock(_renameMutex);
        if (self.enabled && ![self _forgetPending]) {
            void (^locked)(void) = self.renameLockedHookForTesting;
            if (locked != nil) {
                locked();
            }
            renamed = rename(temporary.fileSystemRepresentation, path.fileSystemRepresentation) == 0;
        }
    }
    if (!renamed) {
        unlink(temporary.fileSystemRepresentation);
    }
}

@end

#pragma mark - v3.4s auto-learned phrases

NSString *const SlothELearnedPhrasesEnabledDefaultsKey = @"SlothELearnedPhrasesEnabled";
NSString *const SlothEUserPhrasesProtectedDefaultsKey = @"SlothEUserPhrasesProtectedEnabled";
NSNotificationName const SlothELearnedPhrasesDidPromoteNotification = @"SlothELearnedPhrasesDidPromoteNotification";
NSNotificationName const SlothELearnedPhrasesDidReleaseNotification = @"SlothELearnedPhrasesDidReleaseNotification";
NSString *const SlothELearnedPhrasesReleaseTemporaryKey = @"temporary";
NSString *const SlothELearnedPhrasesReleaseUserPhrasesKey = @"userPhrases";

static void *kPhrasesObservationContext = &kPhrasesObservationContext;

namespace {
struct PhraseEntry {
    std::vector<double> fixes;  // times of her fixes while not temporary (newest last)
    bool temporary = false;
    double last = 0;            // temporary: made temporary or last used
    int uses = 0;
    double touched() const { return std::max(last, fixes.empty() ? 0.0 : fixes.back()); }
};
using PhraseKey = std::pair<std::string, std::string>;  // reading, word
using PhraseMap = std::map<PhraseKey, PhraseEntry>;

// What lookups read (Sol r61): each temporary phrase with its last use, so a lookup checks the time itself, and the
// earliest of those, so `version` sees at once that one expired.
struct PhraseSnapshot {
    std::map<PhraseKey, double> live;
    double earliest = std::numeric_limits<double>::infinity();
};

enum class PermanentResult { failed, written, alreadyThere };

bool DefaultsBool(NSUserDefaults *d, NSString *key)
{
    id v = [d objectForKey:key];
    return v == nil ? YES : [v boolValue];
}

void PostPhrasesRelease(id object, BOOL temporary, BOOL userPhrases)
{
    NSDictionary *info = @{SlothELearnedPhrasesReleaseTemporaryKey : @(temporary), SlothELearnedPhrasesReleaseUserPhrasesKey : @(userPhrases)};
    void (^post)(void) = ^{
        [NSNotificationCenter.defaultCenter postNotificationName:SlothELearnedPhrasesDidReleaseNotification object:object userInfo:info];
    };
    if (NSThread.isMainThread) {
        post();
    } else {
        dispatch_async(dispatch_get_main_queue(), post);
    }
}

/// The file read without following a link; a non-regular or oversized file gives nil.
NSData *ReadRegularFile(NSString *path)
{
    int fd = open(path.fileSystemRepresentation, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return nil;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > kMaxFileBytes) {
        close(fd);
        return nil;
    }
    NSMutableData *data = [NSMutableData dataWithLength:static_cast<NSUInteger>(st.st_size)];
    size_t got = 0;
    while (got < data.length) {
        ssize_t n = read(fd, static_cast<char *>(data.mutableBytes) + got, data.length - got);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        got += static_cast<size_t>(n);
    }
    close(fd);
    return got == data.length ? data : nil;
}

/// limit >= 0 (tests): the write fails after that many bytes, as on a full disk.
bool WriteAll(int fd, const char *bytes, size_t left, NSInteger limit = -1)
{
    size_t written = 0;
    while (left > 0) {
        size_t chunk = left;
        if (limit >= 0) {
            if (written >= static_cast<size_t>(limit)) {
                return false;
            }
            chunk = std::min(chunk, static_cast<size_t>(limit) - written);
        }
        ssize_t n = write(fd, bytes, chunk);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        bytes += n;
        written += static_cast<size_t>(n);
        left -= static_cast<size_t>(n);
    }
    return true;
}

/// Replaces `path` through `path.tmp` (unlinked, O_EXCL|O_NOFOLLOW, 0600) and rename; `stillOK` is asked right before
/// the rename, both under `lock` (Sol r62: the switch and forget take it too). A path that is a symlink or not a
/// regular file is left alone.
void WriteReplacing(NSData *data, NSString *path, BOOL (^stillOK)(void), std::mutex *lock)
{
    NSString *dir = path.stringByDeletingLastPathComponent;
    if (![NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions : @(0700)} error:nil]) {
        return;
    }
    struct stat st;
    if (lstat(path.fileSystemRepresentation, &st) == 0 && !S_ISREG(st.st_mode)) {
        return;
    }
    NSString *temporary = [path stringByAppendingString:@".tmp"];
    unlink(temporary.fileSystemRepresentation);
    int fd = open(temporary.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        return;
    }
    bool ok = fchmod(fd, 0600) == 0 && WriteAll(fd, static_cast<const char *>(data.bytes), data.length);
    close(fd);
    bool renamed = false;
    if (ok) {
        std::lock_guard<std::mutex> guard(*lock);
        renamed = stillOK() && rename(temporary.fileSystemRepresentation, path.fileSystemRepresentation) == 0;
    }
    if (!renamed) {
        unlink(temporary.fileSystemRepresentation);
    }
}

// The permanent file as read: its text and what identifies it (exists == false: there was none).
struct PermanentFile {
    bool exists = false;
    dev_t dev = 0;
    ino_t ino = 0;
    struct timespec mtime = {0, 0};
    off_t size = 0;
    mode_t mode = 0600;
    std::string text;
};

/// Reads the permanent file without following a link. false (no promotion): a link, not a regular file, too big, or
/// unreadable. A missing file reads as empty (it is created).
bool ReadPermanent(NSString *path, PermanentFile *out)
{
    *out = PermanentFile();
    int fd = open(path.fileSystemRepresentation, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return errno == ENOENT;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size > kMaxFileBytes) {
        close(fd);
        return false;
    }
    std::string text(static_cast<size_t>(st.st_size), '\0');
    size_t got = 0;
    while (got < text.size()) {
        ssize_t n = read(fd, text.data() + got, text.size() - got);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        got += static_cast<size_t>(n);
    }
    close(fd);
    if (got != text.size()) {
        return false;
    }
    out->exists = true;
    out->dev = st.st_dev;
    out->ino = st.st_ino;
    out->mtime = st.st_mtimespec;
    out->size = st.st_size;
    out->mode = st.st_mode & 0777;
    out->text = std::move(text);
    return true;
}

/// Is the file at `path` still the one read (same inode, mtime and size; absent: still absent)?
bool SamePermanent(NSString *path, const PermanentFile &read)
{
    struct stat st;
    if (lstat(path.fileSystemRepresentation, &st) != 0) {
        return errno == ENOENT && !read.exists;
    }
    return read.exists && S_ISREG(st.st_mode) && st.st_dev == read.dev && st.st_ino == read.ino && st.st_size == read.size && st.st_mtimespec.tv_sec == read.mtime.tv_sec && st.st_mtimespec.tv_nsec == read.mtime.tv_nsec;
}

/// The lines of a text ('\r' kept; a last line without '\n' included; a final '\n' makes no empty line).
std::vector<std::string> SplitLines(const std::string &text)
{
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) {
            lines.push_back(text.substr(pos));
            break;
        }
        lines.push_back(text.substr(pos, nl - pos));
        pos = nl + 1;
    }
    return lines;
}

std::string TrimmedRight(std::string s)
{
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

/// A user-phrase line's first two columns (value, reading); false for a comment or a line without two columns.
bool PhraseColumns(const std::string &line, std::string *value, std::string *reading)
{
    std::string l = TrimmedRight(line);
    size_t a = l.find_first_not_of(" \t");
    if (a == std::string::npos || l[a] == '#') {
        return false;
    }
    size_t b = l.find_first_of(" \t", a);
    size_t c = b == std::string::npos ? std::string::npos : l.find_first_not_of(" \t", b);
    if (c == std::string::npos) {
        return false;
    }
    size_t d = l.find_first_of(" \t", c);
    *value = l.substr(a, b - a);
    *reading = l.substr(c, d == std::string::npos ? std::string::npos : d - c);
    return true;
}

/// `text` with "<word> <reading>" added after the last phrase line under the "# 自動加入 <date>" line (one such line per
/// date), or with that line and the phrase at the end. Her lines are kept byte for byte (a last line gets its '\n').
/// *already: the phrase is in the file already (the text is returned as it is).
std::string WithPermanentLine(const std::string &text, const std::string &word, const std::string &reading, const std::string &date, bool *already)
{
    const std::string marker = "# 自動加入 ";
    const std::string header = marker + date;
    const std::string entry = word + " " + reading;
    std::vector<std::string> lines = SplitLines(text);
    *already = false;
    size_t headerAt = std::string::npos;
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string v, r;
        if (PhraseColumns(lines[i], &v, &r) && v == word && r == reading) {
            *already = true;
            return text;
        }
        if (TrimmedRight(lines[i]) == header) {
            headerAt = i;
        }
    }
    if (headerAt == std::string::npos) {
        std::string out = text;
        if (!out.empty() && out.back() != '\n') {
            out += "\n";
        }
        return out + header + "\n" + entry + "\n";
    }
    size_t insertAt = headerAt + 1;
    for (size_t i = headerAt + 1; i < lines.size(); ++i) {
        std::string l = TrimmedRight(lines[i]);
        if (l.rfind(marker, 0) == 0) {
            break;  // the next date's line
        }
        if (l.find_first_not_of(" \t") != std::string::npos) {
            insertAt = i + 1;
        }
    }
    lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insertAt), entry);
    std::string out;
    for (const std::string &l : lines) {
        out += l + "\n";
    }
    return out;
}
}  // namespace

@implementation SlothELearnedPhrases {
    NSUserDefaults *_defaults;
    dispatch_queue_t _queue;
    std::atomic<bool> _enabled;
    std::atomic<bool> _protect;
    std::atomic<bool> _hasPath;
    std::atomic<bool> _loaded;
    std::atomic<uint64_t> _version;
    NSString *_path;                  // @synchronized(self)
    NSString *_permanentPhrasesPath;  // @synchronized(self)
    std::mutex _snapshotMutex;        // guards _snapshot and the forget counters
    // Sol r62: held by a write from its last check of the switch and of forget through its rename, by the switch
    // when it changes, and by forgetAll while it counts itself (taken before _snapshotMutex, never the other way
    // round). So off or forget either comes before that check (nothing is written) or waits for that one rename.
    std::mutex _renameMutex;
    std::shared_ptr<const PhraseSnapshot> _snapshot;
    uint64_t _forgetsAsked;
    uint64_t _forgetsDone;
    // queue only
    PhraseMap _master;
    bool _dirty;
    bool _saveScheduled;
}

@synthesize capacity = _capacity;
@synthesize lifeSeconds = _lifeSeconds;
@synthesize usesToPromote = _usesToPromote;
@synthesize clockForTesting = _clockForTesting;
@synthesize beforePermanentRenameHookForTesting = _beforePermanentRenameHookForTesting;
@synthesize permanentWriteLimitForTesting = _permanentWriteLimitForTesting;
@synthesize snapshotTakenHookForTesting = _snapshotTakenHookForTesting;
@synthesize permanentRenameLockedHookForTesting = _permanentRenameLockedHookForTesting;

- (instancetype)initWithPath:(NSString *)path defaults:(NSUserDefaults *)defaults
{
    self = [super init];
    if (self) {
        _defaults = defaults != nil ? defaults : NSUserDefaults.standardUserDefaults;
        _queue = dispatch_queue_create("org.openvanilla.McBopomofoLM.slothe.learnedphrases", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
        _capacity = 500;
        _lifeSeconds = kDefaultLifeSeconds;
        _usesToPromote = 3;
        _permanentWriteLimitForTesting = -1;
        _dirty = false;
        _saveScheduled = false;
        _forgetsAsked = 0;
        _forgetsDone = 0;
        _version.store(0);
        _loaded.store(false);
        _snapshot = std::make_shared<const PhraseSnapshot>();
        _enabled.store(DefaultsBool(_defaults, SlothELearnedPhrasesEnabledDefaultsKey));
        _protect.store(DefaultsBool(_defaults, SlothEUserPhrasesProtectedDefaultsKey));
        [_defaults addObserver:self forKeyPath:SlothELearnedPhrasesEnabledDefaultsKey options:0 context:kPhrasesObservationContext];
        [_defaults addObserver:self forKeyPath:SlothEUserPhrasesProtectedDefaultsKey options:0 context:kPhrasesObservationContext];
        self.path = path;
    }
    return self;
}

- (void)dealloc
{
    [_defaults removeObserver:self forKeyPath:SlothELearnedPhrasesEnabledDefaultsKey context:kPhrasesObservationContext];
    [_defaults removeObserver:self forKeyPath:SlothEUserPhrasesProtectedDefaultsKey context:kPhrasesObservationContext];
}

/// A switch that goes off releases what key handlers fixed for it (Sol r61, as the picks store does, Sol r53).
- (void)observeValueForKeyPath:(NSString *)keyPath ofObject:(id)object change:(NSDictionary *)change context:(void *)context
{
    if (context == kPhrasesObservationContext) {
        bool on = DefaultsBool(_defaults, SlothELearnedPhrasesEnabledDefaultsKey);
        bool protect = DefaultsBool(_defaults, SlothEUserPhrasesProtectedDefaultsKey);
        bool was = false;
        {
            std::lock_guard<std::mutex> renameLock(_renameMutex);  // Sol r62: waits for a rename under way
            was = _enabled.exchange(on);
        }
        bool wasProtecting = _protect.exchange(protect);
        _version.fetch_add(1);  // the language model re-reads the (now empty or full) set
        BOOL releaseTemporary = was && !on;
        BOOL releaseUserPhrases = wasProtecting && !protect;
        if (releaseTemporary || releaseUserPhrases) {
            PostPhrasesRelease(self, releaseTemporary, releaseUserPhrases);
        }
    } else {
        [super observeValueForKeyPath:keyPath ofObject:object change:change context:context];
    }
}

- (BOOL)enabled { return _enabled.load() && _hasPath.load(); }
- (BOOL)protectsUserPhrases { return _protect.load(); }
- (BOOL)loaded { return _loaded.load(); }

- (uint64_t)version
{
    [self _expireIfDue];
    return _version.load();
}

- (NSString *)path { @synchronized(self) { return _path; } }
- (NSString *)permanentPhrasesPath { @synchronized(self) { return _permanentPhrasesPath; } }
- (void)setPermanentPhrasesPath:(NSString *)p { @synchronized(self) { _permanentPhrasesPath = [p copy]; } }

- (void)setPath:(NSString *)path
{
    NSString *copy = [path copy];
    @synchronized(self) {
        _path = copy;
    }
    _hasPath.store(copy != nil);
    _loaded.store(false);
    dispatch_async(_queue, ^{
        self->_master = copy != nil ? [self _read:copy] : PhraseMap();
        self->_dirty = false;
        [self _publishFromQueue];
        self->_loaded.store(copy != nil);
    });
}

- (double)_now
{
    NSDate * (^clock)(void) = self.clockForTesting;
    return (clock != nil ? clock() : [NSDate date]).timeIntervalSince1970;
}

- (bool)_forgetPending
{
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    return _forgetsAsked != _forgetsDone;
}

/// Queue: the temporary phrases of the master, unless a forget is pending.
- (void)_publishFromQueue
{
    auto snapshot = std::make_shared<PhraseSnapshot>();
    for (const auto &[k, e] : _master) {
        if (e.temporary) {
            snapshot->live.emplace(k, e.last);
            snapshot->earliest = std::min(snapshot->earliest, e.last);
        }
    }
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    if (_forgetsAsked == _forgetsDone) {
        _snapshot = std::move(snapshot);
        _version.fetch_add(1);
    }
}

- (std::shared_ptr<const PhraseSnapshot>)_currentSnapshot
{
    std::lock_guard<std::mutex> lock(_snapshotMutex);
    return _snapshot;
}

/// Sol r61: a temporary phrase that expired since the last change leaves the snapshot now (and `version` changes, so
/// the language model drops it); the master is pruned on the queue (lazily) and the file written.
- (void)_expireIfDue
{
    if (!self.enabled) {
        return;
    }
    double now = [self _now];
    double life = self.lifeSeconds;
    {
        std::lock_guard<std::mutex> lock(_snapshotMutex);
        if (_snapshot == nullptr || !(now - _snapshot->earliest > life)) {
            return;
        }
        auto next = std::make_shared<PhraseSnapshot>();
        for (const auto &[k, last] : _snapshot->live) {
            if (now - last <= life) {
                next->live.emplace(k, last);
                next->earliest = std::min(next->earliest, last);
            }
        }
        _snapshot = std::move(next);
        _version.fetch_add(1);
    }
    dispatch_async(_queue, ^{
        if (!self.enabled) {
            return;
        }
        [self _pruneAt:now];
        [self _publishFromQueue];
        [self _scheduleSave];
    });
}

- (BOOL)isTemporaryReading:(NSString *)reading word:(NSString *)word
{
    if (!self.enabled || reading.length == 0 || word.length == 0) {
        return NO;
    }
    std::shared_ptr<const PhraseSnapshot> snapshot = [self _currentSnapshot];
    if (snapshot == nullptr) {
        return NO;
    }
    auto it = snapshot->live.find({std::string(reading.UTF8String), std::string(word.UTF8String)});
    return it != snapshot->live.end() && [self _now] - it->second <= self.lifeSeconds;
}

- (NSArray<NSArray<NSString *> *> *)temporaryPhrases
{
    NSMutableArray *out = [NSMutableArray array];
    if (!self.enabled) {
        return out;
    }
    // Sol r61: held in a local for the loop (a range-for over `*[self _currentSnapshot]` let the temporary pointer go
    // before the loop, and a snapshot replaced meanwhile was freed under it)
    std::shared_ptr<const PhraseSnapshot> snapshot = [self _currentSnapshot];
    void (^hook)(void) = self.snapshotTakenHookForTesting;
    if (hook != nil) {
        hook();
    }
    if (snapshot == nullptr) {
        return out;
    }
    double now = [self _now];
    double life = self.lifeSeconds;
    for (const auto &[k, last] : snapshot->live) {
        if (now - last <= life) {
            [out addObject:@[ @(k.first.c_str()), @(k.second.c_str()) ]];
        }
    }
    return out;
}

/// Queue: drops expired entries and old fixes; keeps at most `capacity`.
- (void)_pruneAt:(double)now
{
    double life = self.lifeSeconds;
    for (auto it = _master.begin(); it != _master.end();) {
        PhraseEntry &e = it->second;
        if (e.temporary) {
            it = now - e.last > life ? _master.erase(it) : std::next(it);
            continue;
        }
        e.fixes.erase(std::remove_if(e.fixes.begin(), e.fixes.end(), [&](double t) { return now - t > life; }), e.fixes.end());
        it = e.fixes.empty() ? _master.erase(it) : std::next(it);
    }
    while (_master.size() > self.capacity) {
        _master.erase(std::min_element(_master.begin(), _master.end(), [](const auto &a, const auto &b) { return a.second.touched() < b.second.touched(); }));
    }
}

- (void)_mutate:(NSString *)reading word:(NSString *)word with:(void (^)(PhraseKey key, double now))block
{
    if (!self.enabled || reading.length == 0 || word.length == 0) {
        return;
    }
    double now = [self _now];
    PhraseKey key {std::string(reading.UTF8String), std::string(word.UTF8String)};
    dispatch_async(_queue, ^{
        if (!self.enabled) {
            return;
        }
        [self _pruneAt:now];
        block(key, now);
        [self _publishFromQueue];
        [self _scheduleSave];
    });
}

- (void)noteFixWithReading:(NSString *)reading word:(NSString *)word
{
    [self _mutate:reading word:word with:^(PhraseKey key, double now) {
        PhraseEntry &e = self->_master[key];
        if (e.temporary) {
            [self _useOnQueue:key at:now];  // fixed to it although it is temporary: she kept it
            return;
        }
        e.fixes.push_back(now);
        if (e.fixes.size() >= 2) {
            e.fixes.clear();
            e.temporary = true;
            e.last = now;
            e.uses = 0;
        }
    }];
}

- (void)noteUseWithReading:(NSString *)reading word:(NSString *)word
{
    [self _mutate:reading word:word with:^(PhraseKey key, double now) {
        [self _useOnQueue:key at:now];
    }];
}

- (void)noteChangeWithReading:(NSString *)reading word:(NSString *)word
{
    [self _mutate:reading word:word with:^(PhraseKey key, double now) {
        auto it = self->_master.find(key);
        if (it != self->_master.end() && it->second.temporary) {
            self->_master.erase(it);  // undo: changed away at commit
        }
    }];
}

/// Queue: a use of a temporary phrase; the `usesToPromote`th makes it permanent (added to the permanent file). A
/// promotion that cannot be written leaves it temporary: the next use tries again.
- (void)_useOnQueue:(const PhraseKey &)key at:(double)now
{
    auto it = _master.find(key);
    if (it == _master.end() || !it->second.temporary) {
        return;
    }
    it->second.last = now;
    if (++it->second.uses < static_cast<int>(self.usesToPromote)) {
        return;
    }
    NSString *target = self.permanentPhrasesPath;
    if (target == nil) {
        return;
    }
    NSDateFormatter *f = [[NSDateFormatter alloc] init];
    f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.dateFormat = @"yyyy-MM-dd";
    NSString *date = [f stringFromDate:[NSDate dateWithTimeIntervalSince1970:now]];
    PermanentResult result = [self _addPermanentWord:key.second reading:key.first date:std::string(date.UTF8String) path:target];
    if (result == PermanentResult::failed) {
        return;
    }
    _master.erase(it);
    if (result == PermanentResult::written) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [NSNotificationCenter.defaultCenter postNotificationName:SlothELearnedPhrasesDidPromoteNotification object:self];
        });
    }
}

/// Queue (Sol r61): the permanent file is read, the phrase added to that text, the whole text written to a new
/// temporary file next to it and renamed over it, never written in place. The switch is checked right before the
/// write and again right before the rename; a file that changed since it was read (her editor saved it) is read and
/// tried once more, then left alone.
- (PermanentResult)_addPermanentWord:(const std::string &)word reading:(const std::string &)reading date:(const std::string &)date path:(NSString *)path
{
    NSString *temporary = [path stringByAppendingString:@".tmp"];
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!self.enabled || [self _forgetPending]) {
            return PermanentResult::failed;
        }
        PermanentFile file;
        if (!ReadPermanent(path, &file)) {
            return PermanentResult::failed;  // a link, not a regular file, or unreadable
        }
        bool already = false;
        std::string text = WithPermanentLine(file.text, word, reading, date, &already);
        if (already) {
            return PermanentResult::alreadyThere;
        }
        unlink(temporary.fileSystemRepresentation);
        mode_t mode = file.exists ? file.mode : 0600;
        int fd = open(temporary.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
        if (fd < 0) {
            return PermanentResult::failed;  // e.g. the folder is missing: nothing is created
        }
        bool ok = fchmod(fd, mode) == 0 && WriteAll(fd, text.data(), text.size(), self.permanentWriteLimitForTesting) && fsync(fd) == 0;
        ok = close(fd) == 0 && ok;
        if (!ok) {
            unlink(temporary.fileSystemRepresentation);
            return PermanentResult::failed;  // the file was not touched
        }
        void (^hook)(void) = self.beforePermanentRenameHookForTesting;
        if (hook != nil) {
            hook();
        }
        int rc = -1;
        int error = 0;
        bool stillOn = false;
        bool same = false;
        {
            // Sol r62: the checks and the rename under the lock the switch and forget take
            std::lock_guard<std::mutex> renameLock(_renameMutex);
            stillOn = self.enabled && ![self _forgetPending];
            same = stillOn && SamePermanent(path, file);
            if (same) {
                void (^locked)(void) = self.permanentRenameLockedHookForTesting;
                if (locked != nil) {
                    locked();
                }
                // an absent file stays absent until this rename (RENAME_EXCL): one created meanwhile is read again
                rc = file.exists ? rename(temporary.fileSystemRepresentation, path.fileSystemRepresentation)
                                 : renamex_np(temporary.fileSystemRepresentation, path.fileSystemRepresentation, RENAME_EXCL);
                error = errno;
            }
        }
        if (rc == 0) {
            return PermanentResult::written;
        }
        unlink(temporary.fileSystemRepresentation);
        if (!stillOn) {
            return PermanentResult::failed;
        }
        if (!same) {
            continue;  // her save came in between: read it again (once)
        }
        if (!(error == EEXIST && !file.exists)) {
            return PermanentResult::failed;
        }
    }
    return PermanentResult::failed;  // changed twice while this wrote: it stays temporary
}

/// The temporary list only (the permanent file is hers to edit). Lookups see it empty at once; key handlers release
/// the nodes they fixed for temporary phrases (Sol r61).
- (void)forgetAll
{
    uint64_t ticket = 0;
    {
        std::lock_guard<std::mutex> renameLock(_renameMutex);  // Sol r62: waits for a rename under way
        std::lock_guard<std::mutex> lock(_snapshotMutex);
        ticket = ++_forgetsAsked;
        _snapshot = std::make_shared<const PhraseSnapshot>();
    }
    _version.fetch_add(1);
    NSString *path = self.path;
    dispatch_async(_queue, ^{
        self->_master.clear();
        self->_dirty = false;
        for (NSString *p in path != nil ? @[ path, [path stringByAppendingString:@".tmp"] ] : @[]) {
            struct stat st;
            if (lstat(p.fileSystemRepresentation, &st) == 0 && S_ISREG(st.st_mode)) {
                unlink(p.fileSystemRepresentation);
            }
        }
        std::lock_guard<std::mutex> lock(self->_snapshotMutex);
        self->_forgetsDone = ticket;
    });
    PostPhrasesRelease(self, YES, NO);
}

- (void)_scheduleSave
{
    _dirty = true;
    if (_saveScheduled) {
        return;
    }
    _saveScheduled = true;
    __weak SlothELearnedPhrases *weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(kPickSaveDelaySeconds * NSEC_PER_SEC)), _queue, ^{
        [weakSelf _saveOnQueue];
    });
}

- (void)_saveOnQueue
{
    _saveScheduled = false;
    NSString *path = self.path;
    if (!_dirty || path == nil || !self.enabled || [self _forgetPending]) {
        return;
    }
    _dirty = false;
    NSMutableArray *items = [NSMutableArray array];
    for (const auto &[k, e] : _master) {
        NSMutableArray *fixes = [NSMutableArray array];
        for (double t : e.fixes) {
            [fixes addObject:@(t)];
        }
        [items addObject:@{ @"r" : @(k.first.c_str()), @"w" : @(k.second.c_str()), @"f" : fixes, @"t" : @(e.temporary), @"l" : @(e.last), @"u" : @(e.uses) }];
    }
    NSData *json = [NSJSONSerialization dataWithJSONObject:@{ @"v" : @1, @"phrases" : items } options:0 error:nil];
    if (json != nil) {
        WriteReplacing(json, path, ^BOOL {
            return self.enabled && ![self _forgetPending];
        }, &_renameMutex);
    }
}

- (PhraseMap)_read:(NSString *)path
{
    PhraseMap map;
    NSData *data = ReadRegularFile(path);
    NSDictionary *root = data != nil ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    NSArray *items = [root isKindOfClass:[NSDictionary class]] ? root[@"phrases"] : nil;
    if (![items isKindOfClass:[NSArray class]]) {
        return map;
    }
    for (NSDictionary *d in items) {
        if (![d isKindOfClass:[NSDictionary class]] || ![d[@"r"] isKindOfClass:[NSString class]] || ![d[@"w"] isKindOfClass:[NSString class]]) {
            continue;
        }
        PhraseEntry e;
        NSArray *fixes = [d[@"f"] isKindOfClass:[NSArray class]] ? d[@"f"] : @[];
        for (id t in fixes) {
            if ([t isKindOfClass:[NSNumber class]]) {
                e.fixes.push_back([t doubleValue]);
            }
        }
        e.temporary = [d[@"t"] isKindOfClass:[NSNumber class]] && [d[@"t"] boolValue];
        e.last = [d[@"l"] isKindOfClass:[NSNumber class]] ? [d[@"l"] doubleValue] : 0;
        e.uses = [d[@"u"] isKindOfClass:[NSNumber class]] ? [d[@"u"] intValue] : 0;
        map[{std::string([d[@"r"] UTF8String]), std::string([d[@"w"] UTF8String])}] = e;
    }
    _master.swap(map);
    [self _pruneAt:[self _now]];
    map.swap(_master);
    return map;
}

- (void)flush
{
    dispatch_sync(_queue, ^{
        [self _saveOnQueue];
    });
}

- (void)waitForTesting
{
    dispatch_sync(_queue, ^{});
}

- (NSArray<NSNumber *> *)entryForTestingReading:(NSString *)reading word:(NSString *)word
{
    __block NSArray *out = nil;
    PhraseKey key {std::string(reading.UTF8String), std::string(word.UTF8String)};
    dispatch_sync(_queue, ^{
        auto it = self->_master.find(key);
        if (it != self->_master.end()) {
            out = @[ @(it->second.fixes.size()), @(it->second.temporary ? 1 : 0), @(it->second.uses), @(it->second.last) ];
        }
    });
    return out;
}

@end
