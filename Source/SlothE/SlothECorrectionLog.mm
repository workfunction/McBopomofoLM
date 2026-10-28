// McBopomofoLM v3.4q: the opt-in correction log (corrections.jsonl). See SlothECorrectionLog.h.

#import "SlothECorrectionLog.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

NSString *const SlothECorrectionLogEnabledDefaultsKey = @"SlothECorrectionLogEnabled";

static void *kEnabledObservationContext = &kEnabledObservationContext;
static const char *const kQueueSpecificKey = "org.openvanilla.McBopomofoLM.slothe.corrections.queue";
static const unsigned long long kDefaultMaxBytes = 20ull * 1024ull * 1024ull;
static const NSTimeInterval kDefaultRetentionSeconds = 30.0 * 24.0 * 3600.0;
static const NSTimeInterval kMaintenanceIntervalSeconds = 24.0 * 3600.0;

#pragma mark - JSON (ordered keys, so that a line starts with v, ts, ev)

static NSArray<NSString *> *TopLevelKeyOrder(void)
{
    static NSArray<NSString *> *order;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        order = @[ @"v", @"ts", @"ev", @"id", @"of", @"run", @"buf", @"app", @"ai", @"readings", @"shown", @"ctx", @"nodes",
            @"window", @"start", @"len", @"from_start", @"from_len", @"from", @"from_src", @"to", @"rank", @"top5",
            @"from_reading", @"to_reading", @"enc", @"dec", @"outcome", @"key", @"cursor", @"removed_readings",
            @"removed_text", @"removed_src", @"text", @"picks", @"deletes", @"deleted", @"approx", @"tail", @"tail_src",
            @"prev_buf", @"prev_text", @"after_commit_ms", @"retype_ms" ];
    });
    return order;
}

static NSArray<NSString *> *NestedKeyOrder(void)
{
    static NSArray<NSString *> *order;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        order = @[ @"s", @"n", @"t", @"src", @"pos", @"top", @"from", @"from_lp", @"to", @"to_lp", @"pass", @"values", @"enc",
            @"dec", @"blend", @"p", @"best", @"shown", @"raw", @"pin", @"cached", @"fallback" ];
    });
    return order;
}

static void AppendJSONString(NSMutableString *out, NSString *s)
{
    [out appendString:@"\""];
    NSUInteger runStart = 0;
    NSUInteger n = s.length;
    for (NSUInteger i = 0; i < n; ++i) {
        unichar c = [s characterAtIndex:i];
        NSString *escape = nil;
        switch (c) {
        case '"':
            escape = @"\\\"";
            break;
        case '\\':
            escape = @"\\\\";
            break;
        case '\n':
            escape = @"\\n";
            break;
        case '\r':
            escape = @"\\r";
            break;
        case '\t':
            escape = @"\\t";
            break;
        default:
            if (c < 0x20 || c == 0x7f || c == 0x2028 || c == 0x2029) {
                escape = [NSString stringWithFormat:@"\\u%04x", c];
            }
        }
        if (escape != nil) {
            if (i > runStart) {
                [out appendString:[s substringWithRange:NSMakeRange(runStart, i - runStart)]];
            }
            [out appendString:escape];
            runStart = i + 1;
        }
    }
    if (n > runStart) {
        [out appendString:[s substringWithRange:NSMakeRange(runStart, n - runStart)]];
    }
    [out appendString:@"\""];
}

static void AppendJSONValue(NSMutableString *out, id value, BOOL topLevel);

static void AppendJSONObject(NSMutableString *out, NSDictionary<NSString *, id> *dict, BOOL topLevel)
{
    NSArray<NSString *> *order = topLevel ? TopLevelKeyOrder() : NestedKeyOrder();
    NSMutableArray<NSString *> *keys = [NSMutableArray array];
    for (NSString *k in order) {
        if (dict[k] != nil) {
            [keys addObject:k];
        }
    }
    NSMutableArray<NSString *> *rest = [NSMutableArray array];
    for (NSString *k in dict) {
        if (![order containsObject:k]) {
            [rest addObject:k];
        }
    }
    [rest sortUsingSelector:@selector(compare:)];
    [keys addObjectsFromArray:rest];
    [out appendString:@"{"];
    BOOL first = YES;
    for (NSString *k in keys) {
        if (!first) {
            [out appendString:@","];
        }
        first = NO;
        AppendJSONString(out, k);
        [out appendString:@":"];
        AppendJSONValue(out, dict[k], NO);
    }
    [out appendString:@"}"];
}

static void AppendJSONValue(NSMutableString *out, id value, BOOL topLevel)
{
    if ([value isKindOfClass:[NSString class]]) {
        AppendJSONString(out, value);
    } else if ([value isKindOfClass:[NSNumber class]]) {
        NSNumber *n = value;
        if (CFGetTypeID((__bridge CFTypeRef)n) == CFBooleanGetTypeID()) {
            [out appendString:n.boolValue ? @"true" : @"false"];
        } else if (strcmp(n.objCType, "d") == 0 || strcmp(n.objCType, "f") == 0) {
            double d = n.doubleValue;
            if (std::isfinite(d)) {
                [out appendFormat:@"%.6g", d];
            } else {
                [out appendString:@"null"];
            }
        } else if (strcmp(n.objCType, "Q") == 0) {
            [out appendFormat:@"%llu", n.unsignedLongLongValue];
        } else {
            [out appendFormat:@"%lld", n.longLongValue];
        }
    } else if ([value isKindOfClass:[NSArray class]]) {
        [out appendString:@"["];
        BOOL first = YES;
        for (id item in (NSArray *)value) {
            if (!first) {
                [out appendString:@","];
            }
            first = NO;
            AppendJSONValue(out, item, NO);
        }
        [out appendString:@"]"];
    } else if ([value isKindOfClass:[NSDictionary class]]) {
        AppendJSONObject(out, value, topLevel);
    } else {
        [out appendString:@"null"];
    }
}

#pragma mark - The log

@implementation SlothECorrectionLog {
    NSUserDefaults *_defaults;
    dispatch_queue_t _queue;
    std::atomic<bool> _enabled;
    std::atomic<bool> _hasPath;
    std::atomic<uint64_t> _eventIDs;
    std::atomic<uint64_t> _bufferIDs;
    NSString *_path;
    uint64_t _runID;

    // log queue only
    int _fd;
    NSDate *_nextMaintenance;
    NSUInteger _rewrites;
    NSISO8601DateFormatter *_formatter;
}

@synthesize runID = _runID;
@synthesize maxBytes = _maxBytes;
@synthesize retentionSeconds = _retentionSeconds;
@synthesize clockForTesting = _clockForTesting;

- (instancetype)initWithPath:(NSString *)path defaults:(NSUserDefaults *)defaults
{
    self = [super init];
    if (self) {
        _defaults = defaults != nil ? defaults : NSUserDefaults.standardUserDefaults;
        _queue = dispatch_queue_create("org.openvanilla.McBopomofoLM.slothe.corrections", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
        dispatch_queue_set_specific(_queue, kQueueSpecificKey, (void *)kQueueSpecificKey, NULL);
        _fd = -1;
        _path = [path copy];
        _hasPath.store(path != nil);
        _eventIDs.store(0);
        _bufferIDs.store(0);
        _runID = static_cast<uint64_t>(NSDate.date.timeIntervalSince1970);
        _maxBytes = kDefaultMaxBytes;
        _retentionSeconds = kDefaultRetentionSeconds;
        _enabled.store([_defaults boolForKey:SlothECorrectionLogEnabledDefaultsKey]);
        [_defaults addObserver:self forKeyPath:SlothECorrectionLogEnabledDefaultsKey options:0 context:kEnabledObservationContext];
    }
    return self;
}

- (void)dealloc
{
    [_defaults removeObserver:self forKeyPath:SlothECorrectionLogEnabledDefaultsKey context:kEnabledObservationContext];
    if (_fd >= 0) {
        close(_fd);
    }
}

- (void)observeValueForKeyPath:(NSString *)keyPath ofObject:(id)object change:(NSDictionary *)change context:(void *)context
{
    if (context == kEnabledObservationContext) {
        [self refreshEnabled];
    } else {
        [super observeValueForKeyPath:keyPath ofObject:object change:change context:context];
    }
}

- (NSString *)path
{
    @synchronized(self) {
        return _path;
    }
}

- (void)setPath:(NSString *)path
{
    @synchronized(self) {
        _path = [path copy];
        _hasPath.store(path != nil);
    }
}

- (BOOL)enabled
{
    return _enabled.load(std::memory_order_acquire) && _hasPath.load(std::memory_order_acquire);
}

/// The flag flips at once, so every block still waiting on the queue finds the log off and drops its event. The
/// OFF transition then runs ON the queue and the caller waits for it: a block that is already running finishes
/// first, the file is closed, and when this returns nothing is created, rewritten or appended any more (every
/// create / rewrite / append also re-checks the flag, see `_stillOn`).
- (void)refreshEnabled
{
    BOOL on = [_defaults boolForKey:SlothECorrectionLogEnabledDefaultsKey];
    BOOL was = _enabled.exchange(on, std::memory_order_acq_rel);
    if (was && !on) {
        if (dispatch_get_specific(kQueueSpecificKey) != NULL) {
            [self _closeOnQueue];
        } else {
            dispatch_sync(_queue, ^{
                [self _closeOnQueue];
            });
        }
    }
}

- (uint64_t)nextEventID
{
    return _eventIDs.fetch_add(1) + 1;
}

- (uint64_t)nextBufferID
{
    return _bufferIDs.fetch_add(1) + 1;
}

- (NSDate *)_now
{
    NSDate * (^clock)(void) = _clockForTesting;
    return clock != nil ? clock() : [NSDate date];
}

- (void)enqueueEvent:(NSDictionary<NSString *, id> * (^)(void))builder
{
    if (!self.enabled) {
        return;
    }
    NSDate *now = [self _now];
    dispatch_async(_queue, ^{
        if (![self _stillOn]) {
            return;  // turned off since: nothing is written
        }
        NSDictionary<NSString *, id> *event = builder();
        if (event != nil) {
            [self _writeEvent:event date:now];
        }
    });
}

- (void)flush
{
    dispatch_sync(_queue, ^{});
}

- (BOOL)isOpenForTesting
{
    __block BOOL open = NO;
    dispatch_sync(_queue, ^{
        open = self->_fd >= 0;
    });
    return open;
}

- (NSUInteger)rewriteCountForTesting
{
    __block NSUInteger n = 0;
    dispatch_sync(_queue, ^{
        n = self->_rewrites;
    });
    return n;
}

- (void)resetMaintenanceForTesting
{
    dispatch_sync(_queue, ^{
        self->_nextMaintenance = nil;
    });
}

#pragma mark - Log queue

- (NSISO8601DateFormatter *)_isoFormatter
{
    if (_formatter == nil) {
        _formatter = [[NSISO8601DateFormatter alloc] init];
        _formatter.formatOptions = NSISO8601DateFormatWithInternetDateTime | NSISO8601DateFormatWithFractionalSeconds;
        _formatter.timeZone = NSTimeZone.localTimeZone;
    }
    return _formatter;
}

- (NSString *)_lineForEvent:(NSDictionary<NSString *, id> *)event date:(NSDate *)date
{
    NSMutableDictionary<NSString *, id> *d = [event mutableCopy];
    d[@"v"] = @1;
    d[@"ts"] = [[self _isoFormatter] stringFromDate:date];
    d[@"run"] = @(_runID);
    NSMutableString *line = [NSMutableString stringWithCapacity:512];
    AppendJSONObject(line, d, YES);
    return line;
}

/// Log queue: is the log still on? Asked right before every create, rewrite and append, because the flag can flip
/// while a block is running.
- (BOOL)_stillOn
{
    return _enabled.load(std::memory_order_acquire) && _hasPath.load(std::memory_order_acquire);
}

- (void)_writeEvent:(NSDictionary<NSString *, id> *)event date:(NSDate *)date
{
    NSData *data = [[[self _lineForEvent:event date:date] stringByAppendingString:@"\n"] dataUsingEncoding:NSUTF8StringEncoding];
    if (![self _ensureOpenOnQueue]) {
        return;
    }
    if (_nextMaintenance == nil || [date compare:_nextMaintenance] != NSOrderedAscending) {
        _nextMaintenance = [date dateByAddingTimeInterval:kMaintenanceIntervalSeconds];
        [self _pruneOnQueueAsOf:date];
        if (![self _ensureOpenOnQueue]) {
            return;
        }
    }
    struct stat st;
    if (fstat(_fd, &st) == 0 && static_cast<unsigned long long>(st.st_size) + data.length > self.maxBytes) {
        [self _cutToFitOnQueue:data.length];
        if (![self _ensureOpenOnQueue]) {
            return;
        }
    }
    if (![self _stillOn]) {
        return;
    }
    // One write() of the whole line and its newline. A write that fails part-way closes the file; the next open
    // starts a new line first (see _openOnQueue), so the fragment costs one broken line, not the next event.
    const char *bytes = static_cast<const char *>(data.bytes);
    size_t left = data.length;
    while (left > 0) {
        ssize_t n = write(_fd, bytes, left);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            [self _closeOnQueue];
            return;
        }
        bytes += n;
        left -= static_cast<size_t>(n);
    }
}

/// The file is open and is the file the path names now. The user may delete corrections.jsonl (or its folder) at any
/// time: an open descriptor then points at an unlinked inode, so it is compared with the path before each append
/// (device and inode; no file = open again, which creates it).
- (BOOL)_ensureOpenOnQueue
{
    if (![self _stillOn]) {
        return NO;
    }
    if (_fd >= 0) {
        NSString *path = self.path;
        struct stat byPath, byFd;
        if (path == nil || stat(path.fileSystemRepresentation, &byPath) != 0 || fstat(_fd, &byFd) != 0 || byPath.st_dev != byFd.st_dev || byPath.st_ino != byFd.st_ino) {
            [self _closeOnQueue];
        }
    }
    return _fd >= 0 || [self _openOnQueue];
}

/// Opens (creating, never following a symlink) the log for appending, mode 0600 whatever it was before, and ends a
/// last line that was left without its newline.
- (BOOL)_openOnQueue
{
    NSString *path = self.path;
    if (path == nil || ![self _stillOn]) {
        return NO;
    }
    NSString *dir = path.stringByDeletingLastPathComponent;
    if (![NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions : @(0700)} error:nil]) {
        return NO;
    }
    int fd = open(path.fileSystemRepresentation, O_RDWR | O_APPEND | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);  // read: the first entry decides about pruning
    if (fd < 0) {
        return NO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return NO;
    }
    if ((st.st_mode & 07777) != 0600 && fchmod(fd, 0600) != 0) {
        close(fd);  // not ours to make private: nothing private is written to it
        return NO;
    }
    if (st.st_size > 0) {
        char last = '\n';
        if (pread(fd, &last, 1, st.st_size - 1) == 1 && last != '\n') {
            (void)!write(fd, "\n", 1);  // a fragment from a failed write stays one broken line
        }
    }
    _fd = fd;
    return YES;
}

- (void)_closeOnQueue
{
    if (_fd >= 0) {
        close(_fd);
        _fd = -1;
    }
}

/// The "ts" of a line (nil when there is none that parses).
- (NSDate *)_timestampInLine:(const char *)line length:(size_t)length
{
    static const char kNeedle[] = "\"ts\":\"";
    const size_t needle = sizeof(kNeedle) - 1;
    size_t limit = std::min<size_t>(length, 96);
    for (size_t i = 0; i + needle < limit; ++i) {
        if (memcmp(line + i, kNeedle, needle) == 0) {
            size_t from = i + needle;
            size_t to = from;
            while (to < length && line[to] != '"') {
                ++to;
            }
            NSString *s = [[NSString alloc] initWithBytes:line + from length:to - from encoding:NSUTF8StringEncoding];
            return s != nil ? [[self _isoFormatter] dateFromString:s] : nil;
        }
    }
    return nil;
}

/// Drops the entries older than the retention. Cheap unless the oldest entry is past it (one pread). The check runs
/// at most once a day, so an entry lives the retention plus less than that day.
- (void)_pruneOnQueueAsOf:(NSDate *)now
{
    NSString *path = self.path;
    if (path == nil || _fd < 0) {
        return;
    }
    NSDate *cutoff = [now dateByAddingTimeInterval:-self.retentionSeconds];
    char head[4096];
    ssize_t n = pread(_fd, head, sizeof(head), 0);
    if (n <= 0) {
        return;
    }
    const char *newline = static_cast<const char *>(memchr(head, '\n', static_cast<size_t>(n)));
    size_t firstLength = newline != nullptr ? static_cast<size_t>(newline - head) : static_cast<size_t>(n);
    NSDate *first = [self _timestampInLine:head length:firstLength];
    if (first != nil && [first compare:cutoff] != NSOrderedAscending) {
        return;
    }
    NSData *all = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    if (all == nil) {
        return;
    }
    const char *bytes = static_cast<const char *>(all.bytes);
    size_t total = all.length;
    size_t offset = 0;
    while (offset < total) {
        const char *eol = static_cast<const char *>(memchr(bytes + offset, '\n', total - offset));
        size_t lineEnd = eol != nullptr ? static_cast<size_t>(eol - bytes) : total;
        NSDate *ts = [self _timestampInLine:bytes + offset length:lineEnd - offset];
        if (ts != nil && [ts compare:cutoff] != NSOrderedAscending) {
            break;  // entries are appended in time order: this one and the rest stay
        }
        offset = eol != nullptr ? lineEnd + 1 : total;
    }
    if (offset == 0) {
        return;
    }
    [self _replaceWithData:[all subdataWithRange:NSMakeRange(offset, total - offset)]];
}

/// Drops the oldest entries so that the file, with `incoming` bytes added, is at 80% of the limit.
- (void)_cutToFitOnQueue:(NSUInteger)incoming
{
    NSString *path = self.path;
    if (path == nil) {
        return;
    }
    NSData *all = [NSData dataWithContentsOfFile:path options:0 error:nil];
    if (all == nil) {
        return;
    }
    unsigned long long target = self.maxBytes / 10ull * 8ull;
    target = target > incoming ? target - incoming : 0;
    if (all.length <= target) {
        return;
    }
    const char *bytes = static_cast<const char *>(all.bytes);
    size_t i = static_cast<size_t>(all.length - target);  // at least this many bytes go
    while (i < all.length && bytes[i - 1] != '\n') {
        ++i;  // ... up to the start of the next entry
    }
    [self _replaceWithData:[all subdataWithRange:NSMakeRange(i, all.length - i)]];
}

/// Rewrites the file as `data` through a temporary file that is made here and nowhere else: whatever was at the
/// temporary path is unlinked first (a symlink is removed, not followed), the new file is created exclusively,
/// without following links, at 0600, and renamed over the log.
- (void)_replaceWithData:(NSData *)data
{
    NSString *path = self.path;
    if (path == nil || ![self _stillOn]) {
        return;
    }
    [self _closeOnQueue];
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
    if (ok && [self _stillOn] && rename(temporary.fileSystemRepresentation, path.fileSystemRepresentation) == 0) {
        ++_rewrites;
    } else {
        unlink(temporary.fileSystemRepresentation);
    }
}

@end
