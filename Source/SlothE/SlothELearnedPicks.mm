// McBopomofoLM v3.4r: remembered candidate picks (learned-picks.json). See SlothELearnedPicks.h.

#import "SlothELearnedPicks.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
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
