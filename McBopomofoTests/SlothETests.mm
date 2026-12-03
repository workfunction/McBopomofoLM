// Tests for the McBopomofoLM SlothE-T integration: syllable mapping, rerank
// ordering rule, variant guard, runtime loading, latency log format, and an
// in-process model run over the bundled Core ML encoder (v2: 25M on the ANE)
// with timing. Reference data (SlothEFixtures/): syllable_map from the offline
// PoC's Python code (SlothE/make_test_fixtures.py); rerank_parity and
// logprob_probe re-made with the same Core ML model (SlothE/v2/make_v2_fixtures.py).

#import <CommonCrypto/CommonDigest.h>
#import <XCTest/XCTest.h>

#import "SlothERuntime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <set>
#include <string>

// v3.4r (macOS 26, reports/v34-app.md §27.4): with SLOTHE_DUMP_DIR set, a reference test also writes the numbers it
// computed (as %.17g strings), so two builds can be compared on one Mac (lab/ane26/diff_vs_v34q.py).
static void SlothEDumpValues(NSString *name, NSArray<NSString *> *values)
{
    NSString *dir = NSProcessInfo.processInfo.environment[@"SLOTHE_DUMP_DIR"];
    if (dir.length == 0) {
        return;
    }
    [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    NSData *data = [NSJSONSerialization dataWithJSONObject:values options:0 error:nil];
    [data writeToFile:[dir stringByAppendingPathComponent:[name stringByAppendingString:@".json"]] atomically:YES];
}

static NSString *SlothEDumpNumber(double v)
{
    return [NSString stringWithFormat:@"%.17g", v];
}
#include <vector>

#include "SlothEEngine.h"
#include "SlothEWalk.h"

using McBopomofoSlothE::Engine;
using McBopomofoSlothE::MapHow;
using McBopomofoSlothE::RerankItem;
using McBopomofoSlothE::RerankOrder;
using McBopomofoSlothE::VariantTable;
using McBopomofoSlothE::Vocabulary;

static NSString *const kEncoderWeightSha256 = @"3d5722a18782f13023d8";  // enc25m.mlmodelc/weights/weight.bin prefix
// v3.1b: the t* + n* package (SlothE/v31b/build_dec_tn.py): the shipped t* blobs (weight.bin b28b6b08fde8...)
// at the same offsets + the n* blobs appended; t* outputs bit-identical (check_dec_tn.py)
static NSString *const kDecoderWeightSha256 = @"862afa757bdc1957b808";  // dec60m.mlmodelc/weights/weight.bin prefix

static NSString *SlothEResourceDir(void)
{
    return [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"SlothE"];
}

static std::vector<std::string> ToStrings(NSArray<NSString *> *array)
{
    std::vector<std::string> out;
    for (NSString *s in array) {
        out.emplace_back(s.UTF8String);
    }
    return out;
}

static double Percentile(std::vector<double> v, double p)
{
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    double rank = p / 100.0 * static_cast<double>(v.size() - 1);
    auto lo = static_cast<size_t>(std::floor(rank));
    auto hi = static_cast<size_t>(std::ceil(rank));
    return v[lo] + (v[hi] - v[lo]) * (rank - static_cast<double>(lo));
}

static double MsSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

@interface SlothETests : XCTestCase
@end

static Engine *gEngine = nullptr;
static double gEngineLoadMs = 0;

@implementation SlothETests

+ (void)setUp
{
    auto t0 = std::chrono::steady_clock::now();
    SlothERuntime *runtime = SlothERuntime.sharedLoadedRuntimeForTesting;
    gEngine = [runtime engine];
    if (gEngine == nullptr) {
        NSLog(@"SLOTHE_TEST engine load failed: %@", runtime.loadError);
    }
    gEngineLoadMs = MsSince(t0);
}

+ (void)tearDown
{
    gEngine = nullptr;
}

- (NSArray<NSDictionary *> *)fixture:(NSString *)name
{
    NSBundle *bundle = [NSBundle bundleForClass:[SlothETests class]];
    NSString *path = [[bundle.resourcePath stringByAppendingPathComponent:@"SlothEFixtures"] stringByAppendingPathComponent:name];
    NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    XCTAssertNotNil(text, @"missing fixture %@", path);
    NSMutableArray *rows = [NSMutableArray array];
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        if (line.length == 0) {
            continue;
        }
        id obj = [NSJSONSerialization JSONObjectWithData:[line dataUsingEncoding:NSUTF8StringEncoding] options:0 error:nil];
        XCTAssertNotNil(obj);
        if (obj) {
            [rows addObject:obj];
        }
    }
    return rows;
}

#pragma mark - Bundle

- (void)testBundledModelsAreTheCoreMLPackages
{
    // v2 bundles the two compiled Core ML models and no GGUF / ggml / llama.cpp file.
    NSFileManager *fm = NSFileManager.defaultManager;
    NSArray<NSString *> *all = [fm subpathsOfDirectoryAtPath:SlothEResourceDir() error:nil];
    for (NSString *p in all) {
        XCTAssertFalse([p.pathExtension isEqualToString:@"gguf"], @"%@", p);
        XCTAssertFalse([p containsString:@"llama"] || [p containsString:@"ggml"], @"%@", p);
    }
    NSString *manifest = [NSString stringWithContentsOfFile:[SlothEResourceDir() stringByAppendingPathComponent:@"runtime-manifest.txt"] encoding:NSUTF8StringEncoding error:nil];
    XCTAssertTrue([manifest containsString:kEncoderWeightSha256]);
    XCTAssertTrue([manifest containsString:kDecoderWeightSha256]);
    for (NSString *name in @[ @"enc25m.mlmodelc/weights/weight.bin", @"enc25m.mlmodelc/model.mil", @"dec60m.mlmodelc/weights/weight.bin",
                              @"enc25m_embed_f16.bin", @"dec_tokenizer.json", @"dec_next_first.tsv", @"syl_vocab.tsv", @"char2id.tsv", @"syl2legal.bin",
                              @"variants.tsv", @"MANIFEST.txt", @"NOTICE.txt" ]) {
        XCTAssertTrue([fm fileExistsAtPath:[SlothEResourceDir() stringByAppendingPathComponent:name]], @"%@", name);
    }
    std::string error;
    XCTAssertTrue(McBopomofoSlothE::VerifyRuntimeFiles(std::string(SlothEResourceDir().fileSystemRepresentation), McBopomofoSlothE::EncoderRuntimeFiles(), &error), @"%s", error.c_str());
    XCTAssertTrue(McBopomofoSlothE::VerifyRuntimeFiles(std::string(SlothEResourceDir().fileSystemRepresentation), McBopomofoSlothE::DecoderRuntimeFiles(), &error), @"%s", error.c_str());
}

#pragma mark - Syllable mapping

- (void)testSyllableMappingMatchesZhuyinFmt
{
    Vocabulary vocab;
    std::string error;
    XCTAssertTrue(vocab.load(std::string(SlothEResourceDir().fileSystemRepresentation), &error), @"%s", error.c_str());
    XCTAssertEqual(vocab.syllableCount(), 1539);
    XCTAssertEqual(vocab.charCount(), 8342);

    NSArray<NSDictionary *> *rows = [self fixture:@"syllable_map.jsonl"];
    XCTAssertGreaterThan(rows.count, 2000u);
    NSUInteger mismatches = 0;
    NSUInteger exact = 0, toneless = 0, unk = 0;
    for (NSDictionary *row in rows) {
        McBopomofoSlothE::MappedSyllable m = vocab.mapSyllable(std::string([row[@"in"] UTF8String]));
        NSString *how = m.how == MapHow::kExact ? @"exact" : (m.how == MapHow::kToneless ? @"toneless" : @"unk");
        exact += m.how == MapHow::kExact;
        toneless += m.how == MapHow::kToneless;
        unk += m.how == MapHow::kUnk;
        BOOL same = [@(m.token.c_str()) isEqualToString:row[@"token"]] && m.id == [row[@"id"] intValue] && [how isEqualToString:row[@"how"]];
        if (!same) {
            ++mismatches;
            NSLog(@"SLOTHE_MAP mismatch in=[%@] got=(%s,%d,%@) want=(%@,%@,%@)", row[@"in"], m.token.c_str(), m.id, how, row[@"token"], row[@"id"], row[@"how"]);
        }
    }
    NSLog(@"SLOTHE_MAP rows=%lu mismatches=%lu exact=%lu toneless=%lu unk=%lu", (unsigned long)rows.count, (unsigned long)mismatches, (unsigned long)exact, (unsigned long)toneless, (unsigned long)unk);
    XCTAssertEqual(mismatches, 0u);
}

- (void)testSyllableNormalizationEdgeCases
{
    XCTAssertTrue(McBopomofoSlothE::NormalizeSyllable("˙ㄉㄜ") == std::string("ㄉㄜ˙"));
    XCTAssertTrue(McBopomofoSlothE::NormalizeSyllable(" ㄇㄚ・") == std::string("ㄇㄚ˙"));
    XCTAssertTrue(McBopomofoSlothE::NormalizeSyllable("ㄉㄜˉ") == std::string("ㄉㄜ"));
    XCTAssertTrue(McBopomofoSlothE::NormalizeSyllable("˙") == std::string("˙"));
    XCTAssertTrue(McBopomofoSlothE::StripTones("ㄇㄛ˙") == std::string("ㄇㄛ"));
    XCTAssertEqual(McBopomofoSlothE::Utf8Length("台灣"), 2u);
    XCTAssertEqual(McBopomofoSlothE::Utf8Length("𠀀a"), 2u);
}

#pragma mark - Rerank rule

- (void)testRerankSortsAlignedByScoreAndKeepsOthersInOrder
{
    // index: 0 long phrase (not aligned), 1 aligned -5, 2 aligned -1,
    //        3 not aligned, 4 aligned -1 (ties keep McBopomofo order)
    std::vector<RerankItem> items = {
        { "LONG", false, 0 }, { "Y", true, -5 }, { "Z", true, -1 }, { "W", false, 0 }, { "V", true, -1 },
    };
    std::vector<size_t> order = RerankOrder(items, "Y", nullptr);
    XCTAssertTrue((order == std::vector<size_t> { 2, 4, 1, 0, 3 }));

    std::vector<RerankItem> none = { { "A", false, 0 }, { "B", false, 0 } };
    XCTAssertTrue((RerankOrder(none, "A", nullptr) == std::vector<size_t> { 0, 1 }));

    std::vector<RerankItem> ties = { { "A", true, -2 }, { "B", true, -2 }, { "C", true, -2 } };
    XCTAssertTrue((RerankOrder(ties, "B", nullptr) == std::vector<size_t> { 0, 1, 2 }));

    XCTAssertTrue(RerankOrder({}, "", nullptr).empty());
}

- (void)testVariantGuard
{
    VariantTable bundled;
    std::string error;
    XCTAssertTrue(bundled.load(std::string([SlothEResourceDir() stringByAppendingPathComponent:@"variants.tsv"].fileSystemRepresentation), &error));
    XCTAssertGreaterThan(bundled.classCount(), 50u);
    XCTAssertTrue(bundled.isVariantPair("臺灣", "台灣"));
    XCTAssertTrue(bundled.isVariantPair("台中市", "臺中市"));
    XCTAssertTrue(bundled.isVariantPair("裡面", "裏面"));
    XCTAssertFalse(bundled.isVariantPair("台灣", "台灣"));
    XCTAssertFalse(bundled.isVariantPair("臺中", "台灣"));
    XCTAssertFalse(bundled.isVariantPair("臺灣", "台"));
    XCTAssertFalse(bundled.isVariantPair("回覆", "回復"));

    // 12M scores for ㄊㄞˊ-ㄨㄢ: 臺灣 -0.002, 台灣 -8.533. Walk form stays first.
    std::vector<RerankItem> taiwan = { { "台灣", true, -8.533 }, { "臺灣", true, -0.002 }, { "灣", false, 0 } };
    XCTAssertTrue((RerankOrder(taiwan, "台灣", nullptr) == std::vector<size_t> { 1, 0, 2 }));
    XCTAssertTrue((RerankOrder(taiwan, "台灣", &bundled) == std::vector<size_t> { 0, 1, 2 }));
    // When the walk already chose 臺灣, 台灣 may not jump above it either.
    XCTAssertTrue((RerankOrder(taiwan, "臺灣", &bundled) == std::vector<size_t> { 1, 0, 2 }));

    // A non-variant candidate still moves above the walk form.
    std::vector<RerankItem> reply = { { "回復", true, -2.923 }, { "回覆", true, -0.193 } };
    XCTAssertTrue((RerankOrder(reply, "回復", &bundled) == std::vector<size_t> { 1, 0 }));

    // Only variants are demoted, right after the walk form, in their order.
    VariantTable synthetic;
    synthetic.addClass({ "a", "b", "c" });
    std::vector<RerankItem> mixed = {
        { "a1", true, -3 }, { "b1", true, -1 }, { "x1", true, -2 }, { "c1", true, -1.5 }, { "y1", true, -4 },
    };
    // unguarded: b1(-1) c1(-1.5) x1(-2) a1(-3) y1(-4)
    XCTAssertTrue((RerankOrder(mixed, "a1", nullptr) == std::vector<size_t> { 1, 3, 2, 0, 4 }));
    XCTAssertTrue((RerankOrder(mixed, "a1", &synthetic) == std::vector<size_t> { 2, 0, 1, 3, 4 }));
    // walk form not among the aligned candidates: no guard effect
    XCTAssertTrue((RerankOrder(mixed, "zz", &synthetic) == std::vector<size_t> { 1, 3, 2, 0, 4 }));
}

#pragma mark - Model

- (void)testModelLoadScoreAndTiming
{
    XCTAssertTrue(gEngine != nullptr, @"bundled model failed to load");
    if (gEngine == nullptr) {
        return;
    }
    NSLog(@"SLOTHE_TIMING shared_runtime_ms=%.1f (first test class to ask loads both models; includes any ANE compile)", gEngineLoadMs);

    // Per-position log-probs agree with the Python reference (the same Core ML model, coremltools, ANE).
    double maxDiff = 0;
    NSMutableArray<NSString *> *dump = [NSMutableArray array];
    for (NSDictionary *row in [self fixture:@"logprob_probe.jsonl"]) {
        double ms = 0;
        bool hit = false;
        auto r = gEngine->forward(ToStrings(row[@"readings"]), &ms, &hit);
        XCTAssertTrue(r != nullptr);
        if (r == nullptr) {
            continue;
        }
        int32_t cid = gEngine->vocabulary().charId(std::string([row[@"char"] UTF8String]));
        double lp = McBopomofoSlothE::LogProb(*r, gEngine->vocabulary(), [row[@"pos"] unsignedIntegerValue], cid);
        if ([row[@"logp"] isKindOfClass:[NSNull class]]) {
            XCTAssertFalse(std::isfinite(lp));
            continue;
        }
        [dump addObject:SlothEDumpNumber(lp)];
        double diff = std::fabs(lp - [row[@"logp"] doubleValue]);
        maxDiff = std::max(maxDiff, diff);
        XCTAssertLessThan(diff, 1e-3, @"%@ pos %@", row[@"char"], row[@"pos"]);
    }
    // 40 dev sentences, a few chars at every position (v2_logprob_probe.jsonl)
    size_t points = 0;
    for (NSDictionary *row in [self fixture:@"v2_logprob_probe.jsonl"]) {
        double ms = 0;
        bool hit = false;
        auto r = gEngine->forward(ToStrings(row[@"readings"]), &ms, &hit);
        XCTAssertTrue(r != nullptr);
        if (r == nullptr) {
            continue;
        }
        for (NSArray *pt in row[@"points"]) {
            double lp = McBopomofoSlothE::LogProb(*r, gEngine->vocabulary(), [pt[0] unsignedIntegerValue], [pt[1] intValue]);
            [dump addObject:SlothEDumpNumber(lp)];
            double diff = std::fabs(lp - [pt[2] doubleValue]);
            maxDiff = std::max(maxDiff, diff);
            XCTAssertLessThan(diff, 1e-3, @"%@ pos %@ char id %@", row[@"sid"], pt[0], pt[1]);
            ++points;
        }
    }
    SlothEDumpValues(@"testModelLoadScoreAndTiming", dump);
    NSLog(@"SLOTHE_PROBE points=%zu max_abs_logprob_diff_vs_coremltools=%.2e", points + 20, maxDiff);

    // 市 wins at ㄕˋ in 我今天去市場買菜.
    std::vector<std::string> sentence = { "ㄨㄛˇ", "ㄐㄧㄣ", "ㄊㄧㄢ", "ㄑㄩˋ", "ㄕˋ", "ㄔㄤˇ", "ㄇㄞˇ", "ㄘㄞˋ" };
    double ms = 0;
    bool hit = false;
    auto r = gEngine->forward(sentence, &ms, &hit);
    XCTAssertTrue(r != nullptr);
    if (r != nullptr) {
        const Vocabulary &v = gEngine->vocabulary();
        double shi = McBopomofoSlothE::ScoreCandidate(*r, v, 4, "市場").score;
        double shi2 = McBopomofoSlothE::ScoreCandidate(*r, v, 4, "是場").score;
        XCTAssertGreaterThan(shi, shi2);
        XCTAssertGreaterThan(std::exp(McBopomofoSlothE::LogProb(*r, v, 4, v.charId("市"))), 0.95);
    }

    // Timing: one forward pass (ids + model + legal-masked logZ) per call.
    // (a) same length T, cache bypassed by rotating the readings;
    // (b) "typing": T = 1, 2, ..., 30 (functions L8 / L16 / L32 / L64 by length).
    std::vector<std::string> pool = { "ㄨㄛˇ", "ㄐㄧㄣ", "ㄊㄧㄢ", "ㄑㄩˋ", "ㄕˋ", "ㄔㄤˇ", "ㄇㄞˇ", "ㄘㄞˋ", "ㄓㄜˋ", "ㄍㄜ˙", "ㄍㄨㄥ", "ㄏㄣˇ", "ㄋㄢˊ" };
    for (size_t T : { 6u, 12u, 20u, 30u }) {
        std::vector<double> samples;
        for (size_t run = 0; run < 60; ++run) {
            // Rotating the pool gives 13 distinct sequences per T, more than
            // the 8-entry cache holds, so every call runs the model.
            std::vector<std::string> readings;
            for (size_t i = 0; i < T; ++i) {
                readings.push_back(pool[(i + run) % pool.size()]);
            }
            auto t0 = std::chrono::steady_clock::now();
            double fwd = 0;
            bool cached = false;
            auto res = gEngine->forward(readings, &fwd, &cached);
            double wall = MsSince(t0);
            XCTAssertTrue(res != nullptr);
            if (run >= 10 && !cached) {
                samples.push_back(wall);
            }
        }
        NSLog(@"SLOTHE_TIMING same_T=%zu n=%zu p50_ms=%.3f p95_ms=%.3f max_ms=%.3f", T, samples.size(), Percentile(samples, 50), Percentile(samples, 95), Percentile(samples, 100));
        XCTAssertGreaterThan(samples.size(), 0u);
        XCTAssertLessThan(Percentile(samples, 50), 50.0);
    }
    std::vector<double> typing;
    for (size_t round = 0; round < 5; ++round) {
        std::vector<std::string> readings;
        for (size_t T = 1; T <= 30; ++T) {
            readings.push_back(pool[(T * 3 + round) % pool.size()]);
            auto t0 = std::chrono::steady_clock::now();
            double fwd = 0;
            bool cached = false;
            gEngine->forward(readings, &fwd, &cached);
            if (!cached) {
                typing.push_back(MsSince(t0));
            }
        }
    }
    NSLog(@"SLOTHE_TIMING typing_T1..30 n=%zu p50_ms=%.3f p95_ms=%.3f max_ms=%.3f", typing.size(), Percentile(typing, 50), Percentile(typing, 95), Percentile(typing, 100));
}

- (void)testRerankParityWithPythonReference
{
    XCTAssertTrue(gEngine != nullptr);
    if (gEngine == nullptr) {
        return;
    }
    NSArray<NSDictionary *> *rows = [self fixture:@"rerank_parity.jsonl"];
    XCTAssertEqual(rows.count, 2332u);
    NSUInteger fullMatch = 0, top1Match = 0, scoredCountMatch = 0, loggedDiffs = 0, splitChanged = 0;
    NSMutableArray<NSString *> *dump = [NSMutableArray array];
    std::vector<double> perItemMs;
    for (NSDictionary *row in rows) {
        auto t0 = std::chrono::steady_clock::now();
        double fwd = 0;
        bool hit = false;
        auto r = gEngine->forward(ToStrings(row[@"readings"]), &fwd, &hit);
        XCTAssertTrue(r != nullptr);
        if (r == nullptr) {
            continue;
        }
        size_t s = [row[@"span"][0] unsignedIntegerValue];
        size_t e = [row[@"span"][1] unsignedIntegerValue];
        std::set<std::string> spanSet;
        for (NSString *c in row[@"span_candidates"]) {
            spanSet.insert(c.UTF8String);
        }
        std::vector<RerankItem> items;
        NSArray<NSString *> *cands = row[@"candidates"];
        size_t nScored = 0;
        for (NSString *c in cands) {
            RerankItem item;
            item.value = c.UTF8String;
            item.aligned = McBopomofoSlothE::Utf8Length(item.value) == e - s && spanSet.count(item.value) > 0;
            if (item.aligned) {
                item.score = McBopomofoSlothE::ScoreCandidate(*r, gEngine->vocabulary(), s, item.value).score;
                ++nScored;
            }
            items.push_back(item);
        }
        // The reference is upstream run_sloth_rerank (whole UNK-bucket log-prob per rare char). v3.0.2
        // splits it (CharLogProb); adding log(N) back per scoreable UNK char gives the upstream score, so
        // this keeps the Python parity of everything else. The split itself: SlothEInWalkTests v302.
        std::vector<RerankItem> upstream = items;
        for (RerankItem &item : upstream) {
            std::vector<std::string> chars = McBopomofoSlothE::Utf8Chars(item.value);
            for (size_t k = 0; item.aligned && k < chars.size(); ++k) {
                if (gEngine->vocabulary().charId(chars[k]) == McBopomofoSlothE::kUnkCharId && std::isfinite(McBopomofoSlothE::LogProb(*r, gEngine->vocabulary(), s + k, McBopomofoSlothE::kUnkCharId))) {
                    item.score += gEngine->vocabulary().unkLogShare();
                }
            }
        }
        std::string walkText([row[@"walk_text"] UTF8String]);
        std::vector<size_t> order = RerankOrder(upstream, walkText, nullptr);
        splitChanged += RerankOrder(items, walkText, nullptr) != order;
        perItemMs.push_back(MsSince(t0));
        NSMutableArray<NSString *> *ranking = [NSMutableArray array];
        for (size_t i : order) {
            [ranking addObject:cands[i]];
        }
        NSArray<NSString *> *want = row[@"ranking"];
        [dump addObject:[ranking componentsJoinedByString:@","]];
        fullMatch += [ranking isEqualToArray:want];
        top1Match += ranking.count > 0 && want.count > 0 && [ranking[0] isEqualToString:want[0]];
        scoredCountMatch += nScored == [row[@"n_scored"] unsignedIntegerValue];
        if (![ranking isEqualToArray:want] && ++loggedDiffs <= 20) {
            NSLog(@"SLOTHE_PARITY diff id=%@ got=%@ want=%@", row[@"id"], [ranking componentsJoinedByString:@","], [want componentsJoinedByString:@","]);
        }
    }
    SlothEDumpValues(@"testRerankParityWithPythonReference", dump);
    NSLog(@"SLOTHE_PARITY items=%lu full_ranking_match=%lu top1_match=%lu n_scored_match=%lu unk_split_changes=%lu per_item_p50_ms=%.3f p95_ms=%.3f (forward cached across items of one sentence)", (unsigned long)rows.count, (unsigned long)fullMatch, (unsigned long)top1Match, (unsigned long)scoredCountMatch, (unsigned long)splitChanged, Percentile(perItemMs, 50), Percentile(perItemMs, 95));
    XCTAssertEqual(scoredCountMatch, rows.count);
    // Same model, same device: the app's ranking equals the reference everywhere.
    XCTAssertEqual(top1Match, rows.count);
    XCTAssertEqual(fullMatch, rows.count);
}

#pragma mark - Runtime

- (void)testRuntimeLoadsBothModelsOnTheNeuralEngine
{
    SlothERuntime *runtime = [[SlothERuntime alloc] initWithResourcePath:SlothEResourceDir() logPath:nil];
    XCTAssertFalse(runtime.loaded);
    XCTAssertTrue([runtime engine] == nullptr);
    XCTAssertTrue([runtime loadSynchronously]);
    XCTAssertTrue(runtime.loaded);
    XCTAssertFalse(runtime.loadFailed);
    XCTAssertTrue(runtime.decoderLoaded);
    XCTAssertEqualObjects(runtime.loadReason, @"ok");
    XCTAssertEqualObjects(runtime.decoderLoadReason, @"ok");
    NSDictionary *p = runtime.placementSummary;
    XCTAssertGreaterThanOrEqual([p[@"encoderANECostPercent"] doubleValue], 99.0);
    XCTAssertGreaterThanOrEqual([p[@"decoderANECostPercent"] doubleValue], 50.0);
    XCTAssertLessThan([p[@"encoderProbeMs"] doubleValue], 10.0);
    XCTAssertLessThan([p[@"decoderProbeMs"] doubleValue], 15.0);
    NSLog(@"SLOTHE_TIMING runtime_load (models already compiled + cached in this process): encoder %.0f ms, decoder %.0f ms | placement %@", runtime.loadMilliseconds, runtime.decoderLoadMilliseconds, p);
}

- (void)testRuntimeMissingResourcesFailsWithoutAborting
{
    NSString *empty = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID UUID].UUIDString];
    [NSFileManager.defaultManager createDirectoryAtPath:empty withIntermediateDirectories:YES attributes:nil error:nil];
    SlothERuntime *runtime = [[SlothERuntime alloc] initWithResourcePath:empty logPath:nil];
    XCTAssertFalse([runtime loadSynchronously]);
    XCTAssertTrue(runtime.loadFailed);
    XCTAssertNotNil(runtime.loadError);
    XCTAssertTrue([runtime engine] == nullptr);
    [NSFileManager.defaultManager removeItemAtPath:empty error:nil];
}

- (void)testLatencyLogRecordsOnlyLengthsAndTimings
{
    NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID UUID].UUIDString];
    NSString *log = [dir stringByAppendingPathComponent:@"latency.log"];
    SlothERuntime *runtime = [[SlothERuntime alloc] initWithResourcePath:SlothEResourceDir() logPath:log];
    [runtime beginKeystroke];
    [runtime noteStockWalkMilliseconds:0.125];
    [runtime noteProvisionalMilliseconds:0.375];
    [runtime noteForwardQueued];
    [runtime noteRerankMilliseconds:0.25];
    [runtime noteInWalkMilliseconds:0.5];
    [runtime noteSettle:@"waited" milliseconds:4.0];
    [runtime endKeystrokeWithBufferLength:7 handlerMilliseconds:3.125 state:@"on"];
    [runtime beginKeystroke];
    [runtime endKeystrokeWithBufferLength:0 handlerMilliseconds:0.5 state:@"loading"];
    [runtime noteAsyncResult:@"stale" bufferLength:6 queueMilliseconds:0.75 forwardMilliseconds:2.5 decoderMilliseconds:1.25 decoderCalls:1 pins:0 decoder:@"stale" inWalkMilliseconds:0 endToEndMilliseconds:-1];
    [runtime noteAsyncResult:@"applied" bufferLength:7 queueMilliseconds:0.25 forwardMilliseconds:3.0 decoderMilliseconds:2.5 decoderCalls:2 pins:1 decoder:@"scored" inWalkMilliseconds:0.2 endToEndMilliseconds:9.75];
    [runtime flushLog];
    XCTAssertEqual(runtime.staleCount, 1u);
    XCTAssertEqual(runtime.appliedCount, 1u);
    XCTAssertEqual(runtime.commitWaitCount, 1u);
    XCTAssertEqual(runtime.decoderRunCount, 1u);
    XCTAssertEqual(runtime.decoderStaleCount, 1u);
    XCTAssertEqual(runtime.decoderPinCount, 1u);
    XCTAssertEqualObjects(runtime.recentEndToEndMilliseconds, @[ @9.75 ]);

    NSString *text = [NSString stringWithContentsOfFile:log encoding:NSUTF8StringEncoding error:nil];
    XCTAssertNotNil(text);
    NSMutableArray<NSString *> *data = [NSMutableArray array];
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        if (line.length > 0 && ![line hasPrefix:@"#"]) {
            [data addObject:line];
        }
    }
    XCTAssertEqual(data.count, 4u);
    // K time buf_len handler_ms walk_ms inwalk_ms prov_ms fwd rerank_ms settle settle_ms lm
    NSArray<NSString *> *k0 = [data[0] componentsSeparatedByString:@"\t"];
    XCTAssertEqual(k0.count, 12u);
    XCTAssertEqualObjects(k0[0], @"K");
    XCTAssertEqualObjects(k0[2], @"7");
    XCTAssertEqualObjects(k0[3], @"3.125");
    XCTAssertEqualObjects(k0[4], @"0.125");
    XCTAssertEqualObjects(k0[5], @"0.500");
    XCTAssertEqualObjects(k0[6], @"0.375");
    XCTAssertEqualObjects(k0[7], @"queued");
    XCTAssertEqualObjects(k0[8], @"0.250");
    XCTAssertEqualObjects(k0[9], @"waited");
    XCTAssertEqualObjects(k0[10], @"4.000");
    XCTAssertEqualObjects(k0[11], @"on");
    NSArray<NSString *> *k1 = [data[1] componentsSeparatedByString:@"\t"];
    XCTAssertEqualObjects(k1[7], @"none");
    XCTAssertEqualObjects(k1[9], @"none");
    XCTAssertEqualObjects(k1[11], @"loading");
    // A time buf_len queue_ms fwd_ms dec_ms dec_calls pins inwalk_ms e2e_ms result decoder
    NSArray<NSString *> *a0 = [data[2] componentsSeparatedByString:@"\t"];
    XCTAssertEqual(a0.count, 12u);
    XCTAssertEqualObjects(a0[0], @"A");
    XCTAssertEqualObjects(a0[2], @"6");
    XCTAssertEqualObjects(a0[4], @"2.500");
    XCTAssertEqualObjects(a0[5], @"1.250");
    XCTAssertEqualObjects(a0[9], @"");
    XCTAssertEqualObjects(a0[10], @"stale");
    XCTAssertEqualObjects(a0[11], @"stale");
    NSArray<NSString *> *a1 = [data[3] componentsSeparatedByString:@"\t"];
    XCTAssertEqualObjects(a1[6], @"2");
    XCTAssertEqualObjects(a1[7], @"1");
    XCTAssertEqualObjects(a1[9], @"9.750");
    XCTAssertEqualObjects(a1[10], @"applied");
    XCTAssertEqualObjects(a1[11], @"scored");
    // Nothing but ASCII in the whole file: no Bopomofo, no Han, no typed text.
    NSData *bytes = [NSData dataWithContentsOfFile:log];
    const auto *p = static_cast<const unsigned char *>(bytes.bytes);
    XCTAssertTrue(std::all_of(p, p + bytes.length, [](unsigned char c) { return c < 0x80; }));
    [NSFileManager.defaultManager removeItemAtPath:dir error:nil];
}

@end

#pragma mark - v3.4r variant guard on decoder pins (no model)

// v3.4r: 帳／賬 joins the variant relation (VariantSupplement, added by Engine::load), and a decoder pin takes the
// lexicon's form of a variant (LexiconVariantForm) before the old checks. No model: the engine runs on a stub encoder.
namespace {
class V34rStubEncoder : public McBopomofoSlothE::EncoderBackend {
 public:
  V34rStubEncoder(int32_t chars, int32_t syllables) : chars_(chars), syllables_(syllables) {}
  int32_t charCount() const override { return chars_; }
  int32_t syllableCount() const override { return syllables_; }
  size_t maxLength() const override { return 8; }
  bool logits(const std::vector<int32_t> &ids, std::vector<float> *out) override
  {
    out->assign(ids.size() * static_cast<size_t>(chars_), 0.0f);
    return true;
  }

 private:
  int32_t chars_;
  int32_t syllables_;
};

// A request at node 0 whose decoder scores make values[favoured] the blend's top with p > 0.9.
McBopomofoSlothE::DecoderRequest V34rRequest(const std::vector<std::string> &values, const std::string &shown,
                                             const std::vector<std::pair<std::string, double>> &lexicon)
{
  McBopomofoSlothE::DecoderRequest q;
  q.start = 0;
  q.len = McBopomofoSlothE::Utf8Length(values[0]);
  q.values = values;
  q.enc.assign(values.size(), -1.0);
  q.shown = q.raw = shown;
  q.lexicon = lexicon;
  return q;
}

std::vector<double> V34rScoresFavouring(size_t n, size_t favoured)
{
  std::vector<double> s(n, -20.0);
  s[favoured] = -10.0;
  return s;
}

// variants.tsv alone (the OpenCC classes), as Engine::load reads it before the supplement; empty when unreadable
VariantTable V34rBundledTable()
{
  VariantTable t;
  std::string error;
  t.load(std::string([SlothEResourceDir() stringByAppendingPathComponent:@"variants.tsv"].fileSystemRepresentation), &error);
  return t;
}
}  // namespace

@interface SlothEVariantPinGuardTests : XCTestCase
@end

@implementation SlothEVariantPinGuardTests

- (void)testSupplementAddsChang4WhichOpenCCDoesNotList
{
    const auto &supplement = McBopomofoSlothE::VariantSupplement();
    XCTAssertEqual(supplement.size(), 1u);
    XCTAssertTrue((supplement[0] == std::vector<std::string> { "帳", "賬" }));

    VariantTable opencc = V34rBundledTable();
    XCTAssertEqual(opencc.classCount(), 80u, @"variants.tsv changed: the runtime manifest and the model set id change with it");
    XCTAssertFalse(opencc.isVariantPair("帳", "賬"));
    XCTAssertFalse(opencc.isVariantPair("結帳", "結賬"));

    // Engine::load adds the supplement (a stub encoder; the vocabulary files are the bundled ones)
    std::string dir([SlothEResourceDir() fileSystemRepresentation]), error;
    Vocabulary vocab;
    XCTAssertTrue(vocab.load(dir, &error), @"%s", error.c_str());
    Engine engine;
    XCTAssertTrue(engine.load(dir, std::make_unique<V34rStubEncoder>(vocab.charCount(), vocab.syllableCount()), &error), @"%s", error.c_str());
    const VariantTable &v = engine.variants();
    XCTAssertEqual(v.classCount(), 81u);
    XCTAssertTrue(v.isVariantPair("帳", "賬"));
    XCTAssertTrue(v.isVariantPair("賬單", "帳單"));
    XCTAssertTrue(v.isVariantPair("結帳日", "結賬日"));
    XCTAssertFalse(v.isVariantPair("帳", "障"));
    XCTAssertFalse(v.isVariantPair("帳單", "障單"));
    // the OpenCC classes are all still there
    XCTAssertTrue(v.isVariantPair("臺灣", "台灣"));
    XCTAssertTrue(v.isVariantPair("裡面", "裏面"));
    XCTAssertTrue(v.isVariantPair("粽", "糭"));
}

- (void)testPinTakesTheLexiconFormWhenTheShownValueIsAnotherWord
{
    // The node shows 障; the decoder prefers 賬 (the 帳 sense) with p > 0.9. data.txt: 障 -4.05, 帳 -4.50, 賬 -5.82.
    VariantTable table = V34rBundledTable();
    for (const auto &cls : McBopomofoSlothE::VariantSupplement()) {
        table.addClass(cls);
    }
    std::vector<std::pair<std::string, double>> lexicon = { { "障", -4.05 }, { "帳", -4.50 }, { "丈", -4.73 }, { "賬", -5.82 } };
    McBopomofoSlothE::DecoderRequest q = V34rRequest({ "賬", "帳", "障" }, "障", lexicon);
    std::vector<double> scores = V34rScoresFavouring(3, 0);
    McBopomofoSlothE::WalkPin pin;
    McBopomofoSlothE::DecisionTrace trace;
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(q, scores, McBopomofoSlothE::DecoderParams(), table, &pin, &trace));
    XCTAssertEqual(pin.value, "帳");
    XCTAssertEqual(trace.best, 0u, @"the trace keeps the decoder's own top value");
    XCTAssertTrue(trace.pinned);

    // before v3.4r: no supplement, or no lexicon on the request = the old gate, which pins 賬
    McBopomofoSlothE::WalkPin old;
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(q, scores, McBopomofoSlothE::DecoderParams(), V34rBundledTable(), &old));
    XCTAssertEqual(old.value, "賬");
    McBopomofoSlothE::DecoderRequest bare = q;
    bare.lexicon.clear();
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(bare, scores, McBopomofoSlothE::DecoderParams(), table, &old));
    XCTAssertEqual(old.value, "賬");

    // the variant form is found among all aligned values, not only the decoder's top 3
    McBopomofoSlothE::DecoderRequest top2 = V34rRequest({ "賬", "障" }, "障", lexicon);
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(top2, V34rScoresFavouring(2, 0), McBopomofoSlothE::DecoderParams(), table, &pin));
    XCTAssertEqual(pin.value, "帳");

    // a non-variant top value is pinned as before
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(3, 1), McBopomofoSlothE::DecoderParams(), table, &pin));
    XCTAssertEqual(pin.value, "帳");
    XCTAssertFalse(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(3, 2), McBopomofoSlothE::DecoderParams(), table, &pin), @"the shown value is never pinned");
}

- (void)testPinNeverSwitchesTheShownValueToALowerRankedVariant
{
    VariantTable table = V34rBundledTable();
    for (const auto &cls : McBopomofoSlothE::VariantSupplement()) {
        table.addClass(cls);
    }
    // shown 結帳 (-5.49); the decoder prefers 結賬 (-6.57)
    McBopomofoSlothE::DecoderRequest q = V34rRequest({ "結賬", "結帳" }, "結帳", { { "結帳", -5.49 }, { "結賬", -6.57 } });
    McBopomofoSlothE::WalkPin pin;
    XCTAssertFalse(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(2, 0), McBopomofoSlothE::DecoderParams(), table, &pin));
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(2, 0), McBopomofoSlothE::DecoderParams(), V34rBundledTable(), &pin), @"the old relation lets it through");
    XCTAssertEqual(pin.value, "結賬");
    // the v3.0-v3.3 gate (DecoderParams::V2) gets the same guard
    XCTAssertFalse(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(2, 0), McBopomofoSlothE::DecoderParams::V2(), table, &pin));
}

- (void)testLexiconFormFollowsTheScoresNotTheCharacter
{
    VariantTable table = V34rBundledTable();
    for (const auto &cls : McBopomofoSlothE::VariantSupplement()) {
        table.addClass(cls);
    }
    // data.txt ranks 付賬 (-6.39) above 付帳 (-6.47): there 賬 is the lexicon's form, and stays
    std::vector<std::pair<std::string, double>> lexicon = { { "腹脹", -5.9 }, { "付賬", -6.39 }, { "付帳", -6.47 } };
    McBopomofoSlothE::DecoderRequest q = V34rRequest({ "付帳", "付賬", "腹脹" }, "腹脹", lexicon);
    McBopomofoSlothE::WalkPin pin;
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(3, 0), McBopomofoSlothE::DecoderParams(), table, &pin));
    XCTAssertEqual(pin.value, "付賬");
    XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(q, V34rScoresFavouring(3, 1), McBopomofoSlothE::DecoderParams(), table, &pin));
    XCTAssertEqual(pin.value, "付賬");
    // a tie keeps the decoder's value (登帳 / 登賬 -7.47 both)
    McBopomofoSlothE::DecoderRequest tie = V34rRequest({ "登賬", "登帳", "燈" }, "燈", { { "登帳", -7.47 }, { "登賬", -7.47 } });
    XCTAssertEqual(McBopomofoSlothE::LexiconVariantForm(tie, "登賬", table), "登賬");
    XCTAssertEqual(McBopomofoSlothE::LexiconVariantForm(tie, "登帳", table), "登帳");
    // a value that is not in the lexicon list is returned as it is
    XCTAssertEqual(McBopomofoSlothE::LexiconVariantForm(tie, "等帳", table), "等帳");
}

// Every pair of every class (the 80 of variants.tsv and the supplement), in both directions: the decoder's top value
// is the lower-ranked form and the node shows a third word -> the pin is the higher-ranked form; the node shows the
// higher-ranked form -> no pin.
- (void)testGuardOnEveryVariantPairOfTheTable
{
    VariantTable table = V34rBundledTable();
    std::vector<std::vector<std::string>> classes;
    NSString *text = [NSString stringWithContentsOfFile:[SlothEResourceDir() stringByAppendingPathComponent:@"variants.tsv"] encoding:NSUTF8StringEncoding error:nil];
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
        NSArray<NSString *> *chars = [line componentsSeparatedByCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        std::vector<std::string> cls;
        for (NSString *c in chars) {
            if (c.length > 0) {
                cls.emplace_back(c.UTF8String);
            }
        }
        if (cls.size() > 1) {
            classes.push_back(cls);
        }
    }
    for (const auto &cls : McBopomofoSlothE::VariantSupplement()) {
        table.addClass(cls);
        classes.push_back(cls);
    }
    size_t pairs = 0;
    for (const auto &cls : classes) {
        for (const std::string &hi : cls) {
            for (const std::string &lo : cls) {
                if (hi == lo) {
                    continue;
                }
                std::vector<std::pair<std::string, double>> lexicon = { { "〇", -3.0 }, { hi, -4.0 }, { lo, -6.0 } };
                McBopomofoSlothE::WalkPin pin;
                McBopomofoSlothE::DecoderRequest other = V34rRequest({ lo, hi, "〇" }, "〇", lexicon);
                XCTAssertTrue(McBopomofoSlothE::DecideDecoderPin(other, V34rScoresFavouring(3, 0), McBopomofoSlothE::DecoderParams(), table, &pin), @"%s/%s", hi.c_str(), lo.c_str());
                XCTAssertEqual(pin.value, hi);
                McBopomofoSlothE::DecoderRequest shownHi = V34rRequest({ lo, hi, "〇" }, hi, lexicon);
                XCTAssertFalse(McBopomofoSlothE::DecideDecoderPin(shownHi, V34rScoresFavouring(3, 0), McBopomofoSlothE::DecoderParams(), table, &pin), @"%s/%s", hi.c_str(), lo.c_str());
                ++pairs;
            }
        }
    }
    XCTAssertEqual(pairs, 2u * 83u, @"80 classes give 82 pairs (one class has 3 chars), the supplement 1");
}

- (void)testRequestsCarryEveryAlignedValueWithItsLanguageModelScore
{
    McBopomofoSlothE::InWalkNode n;
    n.start = 0;
    n.len = 1;
    n.raw = n.shown = "障";
    n.aligned = { { "障", -2.0 }, { "帳", -3.0 }, { "丈", -4.0 }, { "賬", -1.0 } };
    n.alignedLM = { -4.05, -4.50, -4.73, -5.82 };
    auto requests = McBopomofoSlothE::BuildDecoderRequests({ n }, 3);
    XCTAssertEqual(requests.size(), 1u);
    XCTAssertTrue((requests[0].values == std::vector<std::string> { "賬", "障", "帳" }), @"top 3 by the neural term");
    XCTAssertEqual(requests[0].lexicon.size(), 4u, @"the lexicon list is not cut to the top 3");
    XCTAssertEqual(requests[0].lexicon[3].first, "賬");
    XCTAssertEqual(requests[0].lexicon[3].second, -5.82);
    n.alignedLM.pop_back();
    XCTAssertTrue(McBopomofoSlothE::BuildDecoderRequests({ n }, 3)[0].lexicon.empty(), @"no scores, no substitution");
}

@end
