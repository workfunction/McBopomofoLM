// McBopomofoLM v3.4q: the opt-in correction log (corrections.jsonl).
//
//   V34qWriterTests        the writer alone (SlothECorrectionLog): off = nothing, on = JSON Lines, live toggle,
//                          30-day pruning, 20 MB cap, escaping. No models.
//   V34qKeyHandlerTests    KeyHandler on an unloaded runtime (the stock walk): pick + pick_result + commit, the
//                          user-override model's "override", delete, retype_after_commit. No models.
//   V34qModelTests         the same through the real models: "inwalk" and "pin", the encoder and decoder
//                          numbers of a pick, the typo-window pick. Loads the models (once per test process).
//   V34qPauseModelTests    "pause" (the typing-pause gate's sticky pin). Loads the models.
//
// The hidden preference is SlothECorrectionLogEnabled (Bool, default NO).

import XCTest

@testable import McBopomofo

private let enabledKey = "SlothECorrectionLogEnabled"

/// The lines of a corrections.jsonl as dictionaries (empty when there is no file).
private func readEvents(_ path: String) throws -> [[String: Any]] {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return [] }
    return try text.split(separator: "\n").map { line in
        let object = try JSONSerialization.jsonObject(with: Data(line.utf8))
        return try XCTUnwrap(object as? [String: Any], "not an object: \(line)")
    }
}

private func uniqueTempDirectory() -> String {
    (NSTemporaryDirectory() as NSString).appendingPathComponent("v34q-" + UUID().uuidString)
}

// MARK: - The writer

/// A UserDefaults whose values live in memory (a suite would leave a plist in ~/Library/Preferences). It posts the
/// KVO notifications the log observes, like the real one does for a `defaults write`.
final class MemoryDefaults: UserDefaults {
    private var values: [String: Bool] = [:]
    private let lock = NSLock()

    override func bool(forKey defaultName: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return values[defaultName] ?? false
    }

    override func set(_ value: Bool, forKey defaultName: String) {
        willChangeValue(forKey: defaultName)
        lock.lock()
        values[defaultName] = value
        lock.unlock()
        didChangeValue(forKey: defaultName)
    }

    override func removeObject(forKey defaultName: String) {
        willChangeValue(forKey: defaultName)
        lock.lock()
        values[defaultName] = nil
        lock.unlock()
        didChangeValue(forKey: defaultName)
    }
}

final class V34qWriterTests: XCTestCase {
    var dir = ""
    var suite: UserDefaults!

    override func setUpWithError() throws {
        dir = uniqueTempDirectory()
        suite = MemoryDefaults(suiteName: nil)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(atPath: dir)
    }

    var path: String { ((dir as NSString).appendingPathComponent("McBopomofoLM") as NSString).appendingPathComponent("corrections.jsonl") }

    func makeLog() -> SlothECorrectionLog {
        SlothECorrectionLog(path: path, defaults: suite)
    }

    func isoLine(daysAgo: Double, id: Int) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        f.timeZone = .current
        let ts = f.string(from: Date().addingTimeInterval(-daysAgo * 86400))
        return "{\"v\":1,\"ts\":\"\(ts)\",\"ev\":\"pick\",\"id\":\(id)}\n"
    }

    func testOffByDefaultMeansNoFileAndNoFolder() {
        let log = makeLog()
        XCTAssertFalse(log.enabled)
        var built = 0
        log.enqueueEvent {
            built += 1
            return ["ev": "pick"]
        }
        log.flush()
        XCTAssertEqual(built, 0, "an event is not even built while the log is off")
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: (path as NSString).deletingLastPathComponent))
    }

    func testNoPathMeansNeverEnabled() {
        suite.set(true, forKey: enabledKey)
        let log = SlothECorrectionLog(path: nil, defaults: suite)
        XCTAssertFalse(log.enabled)
        log.path = path
        XCTAssertTrue(log.enabled)
    }

    func testOnWritesJSONLinesWithTheCommonFields() throws {
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        XCTAssertTrue(log.enabled)
        log.enqueueEvent { ["ev": "pick", "id": 1, "buf": 7, "readings": ["ㄏㄨㄟˊ", "ㄈㄨˋ"], "shown": "回復"] }
        log.enqueueEvent { ["ev": "commit", "id": 2, "buf": 7, "readings": ["ㄏㄨㄟˊ", "ㄈㄨˋ"], "shown": "回覆"] }
        log.flush()
        let raw = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(raw.hasSuffix("\n"))
        XCTAssertTrue(raw.hasPrefix("{\"v\":1,\"ts\":\""), "v and ts lead each line: \(raw.prefix(40))")
        let events = try readEvents(path)
        XCTAssertEqual(events.count, 2)
        let iso = try NSRegularExpression(pattern: "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}\\.\\d{3}(Z|[+-]\\d{2}:\\d{2})$")
        for e in events {
            XCTAssertEqual(e["v"] as? Int, 1)
            let ts = try XCTUnwrap(e["ts"] as? String)
            XCTAssertEqual(iso.numberOfMatches(in: ts, range: NSRange(ts.startIndex..., in: ts)), 1, ts)
            XCTAssertEqual(e["run"] as? UInt64, log.runID)
            XCTAssertEqual(e["buf"] as? Int, 7)
            XCTAssertEqual(e["readings"] as? [String], ["ㄏㄨㄟˊ", "ㄈㄨˋ"])
        }
        XCTAssertEqual(events.map { $0["ev"] as? String }, ["pick", "commit"])
        let mode = try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int
        XCTAssertEqual(mode, 0o600, "real text: readable by the user only")
    }

    func testTheFolderFollowsTheBundleIdAndTestsNeverUseTheRealOne() {
        let production = SlothERuntime.correctionLogPath(forBundleIdentifier: "org.openvanilla.inputmethod.McBopomofoLM")
        let dev = SlothERuntime.correctionLogPath(forBundleIdentifier: "org.openvanilla.inputmethod.McBopomofoLM.dev")
        XCTAssertTrue(production.hasSuffix("/Library/Application Support/McBopomofoLM/corrections.jsonl"), production)
        XCTAssertTrue(dev.hasSuffix("/Library/Application Support/McBopomofoLM.dev/corrections.jsonl"), dev)
        // a runtime of the test host has no path, so even with the preference on it writes nothing
        XCTAssertNil(SlothERuntime.shared.correctionLog.path)
        XCTAssertFalse(SlothERuntime.shared.correctionLog.enabled)
        // a runtime with a latency log path writes next to it
        let runtime = SlothERuntime(resourcePath: SlothEKeyHandlerTests.resourcePath, logPath: dir + "/latency.log")
        XCTAssertEqual(runtime.correctionLog.path, dir + "/corrections.jsonl")
    }

    func testIdsOnlyGoUp() {
        let log = makeLog()
        let events = (0..<5).map { _ in log.nextEventID() }
        XCTAssertEqual(events, Array(1...5).map { UInt64($0) })
        XCTAssertEqual(log.nextBufferID(), 1)
        XCTAssertEqual(log.nextBufferID(), 2)
    }

    func testTheSwitchTakesEffectLive() throws {
        let log = makeLog()
        XCTAssertFalse(log.enabled)
        suite.set(true, forKey: enabledKey)  // no restart, no refresh call: the defaults key is observed
        XCTAssertTrue(log.enabled)
        log.enqueueEvent { ["ev": "one"] }
        log.flush()
        XCTAssertTrue(log.isOpenForTesting)
        XCTAssertEqual(try readEvents(path).count, 1)

        suite.set(false, forKey: enabledKey)
        XCTAssertFalse(log.enabled)
        log.enqueueEvent { ["ev": "two"] }
        log.flush()
        XCTAssertFalse(log.isOpenForTesting, "turning it off closes the file")
        XCTAssertEqual(try readEvents(path).count, 1, "nothing is written while it is off, and the file is kept")

        suite.removeObject(forKey: enabledKey)
        XCTAssertFalse(log.enabled)
        suite.set(true, forKey: enabledKey)
        log.enqueueEvent { ["ev": "three"] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["ev"] as? String }, ["one", "three"])
    }

    func testEntriesOlderThanThirtyDaysArePrunedOnceADay() throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let old = isoLine(daysAgo: 40, id: 1) + isoLine(daysAgo: 35, id: 2) + isoLine(daysAgo: 10, id: 3) + isoLine(daysAgo: 1, id: 4)
        try old.write(toFile: path, atomically: true, encoding: .utf8)
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "pick", "id": 5] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["id"] as? Int }, [3, 4, 5])
        XCTAssertEqual(log.rewriteCountForTesting, 1)
        // the same day: no second check, however many events
        log.enqueueEvent { ["ev": "pick", "id": 6] }
        log.flush()
        XCTAssertEqual(log.rewriteCountForTesting, 1)
        // a check that finds nothing old does not rewrite
        log.resetMaintenanceForTesting()
        log.enqueueEvent { ["ev": "pick", "id": 7] }
        log.flush()
        XCTAssertEqual(log.rewriteCountForTesting, 1)
        XCTAssertEqual(try readEvents(path).map { $0["id"] as? Int }, [3, 4, 5, 6, 7])
    }

    func testPruningStartsAtThirtyDaysSoNothingLivesPastThirtyOne() throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let old = isoLine(daysAgo: 30.5, id: 1) + isoLine(daysAgo: 29.5, id: 2) + isoLine(daysAgo: 1, id: 3)
        try old.write(toFile: path, atomically: true, encoding: .utf8)
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "pick", "id": 4] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["id"] as? Int }, [2, 3, 4], "30.5 days old goes at the first check, 29.5 stays")
    }

    func testDeletingTheFileWhileEnabledRecreatesItWithTheNextEvent() throws {
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "one", "id": 1] }
        log.flush()
        XCTAssertEqual(try readEvents(path).count, 1)
        try FileManager.default.removeItem(atPath: path)  // "deleting the file is safe"
        log.enqueueEvent { ["ev": "two", "id": 2] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["ev"] as? String }, ["two"], "a new file with the new event; not the unlinked one")
        // the folder too
        try FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent)
        log.enqueueEvent { ["ev": "three", "id": 3] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["ev"] as? String }, ["three"])
        // and a file replaced by another one
        try FileManager.default.removeItem(atPath: path)
        try "".write(toFile: path, atomically: true, encoding: .utf8)
        log.enqueueEvent { ["ev": "four", "id": 4] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["ev"] as? String }, ["four"])
    }

    func testAnExistingLogIsMadePrivateBeforeAnythingIsAppended() throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try isoLine(daysAgo: 1, id: 1).write(toFile: path, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: path)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int, 0o644)
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "pick", "id": 2] }
        log.flush()
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int, 0o600)
        XCTAssertEqual(try readEvents(path).count, 2)
    }

    func testARewriteIsPrivateAndDoesNotFollowASymlinkAtTheTemporaryPath() throws {
        let folder = (path as NSString).deletingLastPathComponent
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        try (isoLine(daysAgo: 40, id: 1) + isoLine(daysAgo: 1, id: 2)).write(toFile: path, atomically: true, encoding: .utf8)
        let victim = (dir as NSString).appendingPathComponent("victim.txt")
        try "do not touch".write(toFile: victim, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(atPath: path + ".tmp", withDestinationPath: victim)
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "pick", "id": 3] }
        log.flush()
        XCTAssertEqual(try String(contentsOfFile: victim, encoding: .utf8), "do not touch")
        XCTAssertEqual(try readEvents(path).map { $0["id"] as? Int }, [2, 3], "the prune still worked")
        XCTAssertEqual(log.rewriteCountForTesting, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: path + ".tmp"))
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int, 0o600)
    }

    func testALogThatIsASymlinkIsNotWrittenThrough() throws {
        let folder = (path as NSString).deletingLastPathComponent
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        let victim = (dir as NSString).appendingPathComponent("victim.txt")
        try "do not touch".write(toFile: victim, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(atPath: path, withDestinationPath: victim)
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "pick", "id": 1] }
        log.flush()
        XCTAssertEqual(try String(contentsOfFile: victim, encoding: .utf8), "do not touch")
    }

    func testAPartialLastLineCostsOneLineNotTheNextEvent() throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let fragment = "{\"v\":1,\"ts\":\"2026-10-"  // a write that failed half way
        try (isoLine(daysAgo: 1, id: 1) + fragment).write(toFile: path, atomically: true, encoding: .utf8)
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.enqueueEvent { ["ev": "pick", "id": 2] }
        log.flush()
        let lines = try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n").map(String.init)
        XCTAssertEqual(lines.count, 3)
        XCTAssertEqual(lines[1], fragment, "the fragment stays one broken line")
        let last = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[2].utf8)) as? [String: Any])
        XCTAssertEqual(last["id"] as? Int, 2, "the next event is whole and on its own line")
    }

    // The switch off wins: an event that is being formatted when it is turned off is not written (the flag is asked
    // again right before the create and the append), the events behind it are dropped without being built, and the
    // change has taken effect, with nothing created, when the setter returns.
    func testTurningItOffWinsOverWorkThatIsRunningOrQueued() throws {
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        let started = DispatchSemaphore(value: 0)
        var builtLater = 0
        log.enqueueEvent {
            started.signal()
            Thread.sleep(forTimeInterval: 0.3)
            return ["ev": "running", "id": 1]
        }
        for i in 2...6 {
            log.enqueueEvent {
                builtLater += 1
                return ["ev": "queued", "id": i]
            }
        }
        XCTAssertEqual(started.wait(timeout: .now() + 5), .success)
        suite.set(false, forKey: enabledKey)  // returns when the change has taken effect
        XCTAssertFalse(FileManager.default.fileExists(atPath: path), "the running event was not created after the switch")
        XCTAssertFalse(log.isOpenForTesting)
        log.enqueueEvent { ["ev": "after", "id": 7] }
        log.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        XCTAssertEqual(builtLater, 0, "the queued events were dropped, not even built")
    }

    func testTheClockDecidesWhatIsOld() throws {
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        var now = Date()
        log.clockForTesting = { now }
        log.enqueueEvent { ["ev": "pick", "id": 1] }
        now = now.addingTimeInterval(20 * 86400)
        log.enqueueEvent { ["ev": "pick", "id": 2] }
        now = now.addingTimeInterval(20 * 86400)  // the first one is 40 days old, the second 20
        log.enqueueEvent { ["ev": "pick", "id": 3] }
        log.flush()
        XCTAssertEqual(try readEvents(path).map { $0["id"] as? Int }, [2, 3])
    }

    func testTheFileNeverPassesTheSizeLimit() throws {
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        log.maxBytes = 4000
        let filler = String(repeating: "字", count: 40)
        for i in 1...60 {
            log.enqueueEvent { ["ev": "pick", "id": i, "shown": filler] }
            log.flush()
            let size = (try FileManager.default.attributesOfItem(atPath: path)[.size] as? Int) ?? 0
            XCTAssertLessThanOrEqual(size, 4000, "after event \(i)")
        }
        let ids = try readEvents(path).compactMap { $0["id"] as? Int }  // every line still parses
        XCTAssertEqual(ids.last, 60)
        XCTAssertGreaterThan(ids.first ?? 0, 1, "the oldest entries went first")
        XCTAssertEqual(ids, Array((ids.first ?? 0)...60), "whole entries, in order")
        XCTAssertGreaterThanOrEqual(log.rewriteCountForTesting, 1)
        XCTAssertEqual(SlothECorrectionLog(path: nil, defaults: suite).maxBytes, 20 * 1024 * 1024)
        XCTAssertEqual(SlothECorrectionLog(path: nil, defaults: suite).retentionSeconds, 30 * 86400)
    }

    func testTextIsEscapedAndNumbersStayJSON() throws {
        suite.set(true, forKey: enabledKey)
        let log = makeLog()
        let text = "引號\" 反斜線\\ 斜線/ 換行\n 控制\u{01} 表情🙂 台"
        log.enqueueEvent { ["ev": "x", "shown": text, "lp": -0.1234567, "bad": Double.nan, "n": 3, "yes": true, "list": [["要", -2.5]]] }
        log.flush()
        let raw = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(raw.contains("斜線/"), "a slash is not escaped")
        XCTAssertTrue(raw.contains("🙂"), "text stays text")
        XCTAssertEqual(raw.split(separator: "\n").count, 1, "a newline in the text does not break the line")
        let e = try XCTUnwrap(try readEvents(path).first)
        XCTAssertEqual(e["shown"] as? String, text)
        XCTAssertTrue(e["bad"] is NSNull)
        XCTAssertEqual(e["n"] as? Int, 3)
        XCTAssertEqual(e["yes"] as? Bool, true)
        XCTAssertEqual(try XCTUnwrap(e["lp"] as? Double), -0.123457, accuracy: 1e-9)
        XCTAssertEqual((e["list"] as? [[Any]])?.first?.first as? String, "要")
    }
}

// MARK: - KeyHandler, without models

/// Types readings through a KeyHandler whose runtime has no models (the stock walk) and reads what the log wrote.
class V34qKeyHandlerCase: SlothEV32TestCase {
    var dir = ""
    var savedFlag: Any?

    override func setUpWithError() throws {
        try super.setUpWithError()
        dir = uniqueTempDirectory()
        savedFlag = UserDefaults.standard.object(forKey: enabledKey)
        UserDefaults.standard.set(true, forKey: enabledKey)
        LanguageModelManager.resetUserOverrideModelForTesting()
    }

    override func tearDownWithError() throws {
        if let saved = savedFlag {
            UserDefaults.standard.set(saved, forKey: enabledKey)
        } else {
            UserDefaults.standard.removeObject(forKey: enabledKey)
        }
        LanguageModelManager.resetUserOverrideModelForTesting()
        try? FileManager.default.removeItem(atPath: dir)
        try super.tearDownWithError()
    }

    var latencyLog: String { (dir as NSString).appendingPathComponent("latency.log") }

    /// One line of each kind (and each `ai` state) is printed for the report: `V34Q_SAMPLE <json line>`.
    static var sampled = Set<String>()

    func events(_ runtime: SlothERuntime) throws -> [[String: Any]] {
        runtime.correctionLog.flush()
        let path = try XCTUnwrap(runtime.correctionLog.path)
        let parsed = try readEvents(path)
        if let text = try? String(contentsOfFile: path, encoding: .utf8) {
            for (line, event) in zip(text.split(separator: "\n"), parsed) {
                let key = "\(event["ev"] ?? "")/\(event["ai"] ?? "")/\(event["window"] ?? "")/\(event["outcome"] ?? "")"
                if Self.sampled.insert(key).inserted {
                    NSLog("V34Q_SAMPLE %@", String(line))
                }
            }
        }
        return parsed
    }

    /// A runtime that never loaded a model: the walk on screen is the plain McBopomofo walk.
    func stockRuntime() -> SlothERuntime {
        SlothERuntime(resourcePath: SlothEKeyHandlerTests.resourcePath, logPath: latencyLog)
    }

    let huifu = ["ㄏㄨㄟˊ", "ㄈㄨˋ"]  // 回復 in the plain walk; 回覆 is the other reading of the same node

    /// Opens the candidate window and picks `value`; returns the window it picked from.
    @discardableResult
    func pick(_ rig: Rig, _ value: String, line: UInt = #line) -> InputState.ChoosingCandidate? {
        rig.down()
        guard let window = rig.delegate.state as? InputState.ChoosingCandidate,
            let candidate = window.candidates.first(where: { $0.value == value })
        else {
            XCTFail("no \(value) in the window: \(rig.delegate.state)", line: line)
            return nil
        }
        rig.handler.fixNode(
            reading: candidate.reading, value: candidate.value, originalCursorIndex: Int(window.originalCursorIndex),
            useMoveCursorAfterSelectionSetting: false)
        rig.delegate.take(rig.handler.buildInputtingState())
        return window
    }

    /// Return, then what the input controller does with the committed text.
    func commit(_ rig: Rig) {
        rig.enter()
        if let text = rig.delegate.committed.last {
            rig.handler.slothENoteCommittedText(text, insertedLength: text.utf16.count)
        }
    }

    func backspace(_ rig: Rig) { rig.key("\u{8}", keyCode: 51, charCode: 8) }
    func forwardDelete(_ rig: Rig) { rig.key("\u{F728}", keyCode: 117, charCode: 0xF728) }

    func nodes(_ event: [String: Any]) -> [(start: Int, len: Int, text: String, src: String)] {
        (event["nodes"] as? [[String: Any]] ?? []).map {
            ($0["s"] as? Int ?? -1, $0["n"] as? Int ?? -1, $0["t"] as? String ?? "", $0["src"] as? String ?? "")
        }
    }
}

final class V34qKeyHandlerTests: V34qKeyHandlerCase {
    func testAPickGivesPickPickResultAndCommitOfOneBuffer() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.handler.slothEClientID = "com.example.editor"
        rig.typeReadings(huifu)
        let before = rig.buffer
        XCTAssertEqual(before.count, 2)
        guard let window = pick(rig, "回覆") else { return }
        XCTAssertEqual(rig.buffer, "回覆")
        commit(rig)

        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }, ["pick", "pick_result", "commit"])
        let pickEvent = e[0], result = e[1], commitEvent = e[2]

        XCTAssertEqual(pickEvent["window"] as? String, "candidate")
        XCTAssertEqual(pickEvent["from"] as? String, before)
        XCTAssertEqual(pickEvent["from_src"] as? String, "stock")
        XCTAssertEqual(pickEvent["to"] as? String, "回覆")
        XCTAssertEqual(pickEvent["start"] as? Int, 0)
        XCTAssertEqual(pickEvent["len"] as? Int, 2)
        let values = window.candidates.map { $0.value }
        XCTAssertEqual(pickEvent["rank"] as? Int, values.firstIndex(of: "回覆"))
        XCTAssertEqual(pickEvent["top5"] as? [String], Array(values.prefix(5)))
        XCTAssertEqual(pickEvent["readings"] as? [String], huifu)
        XCTAssertEqual(pickEvent["shown"] as? String, before, "shown is the buffer before the event")
        XCTAssertEqual(pickEvent["app"] as? String, "com.example.editor")
        XCTAssertTrue(["loading", "none"].contains(pickEvent["ai"] as? String ?? ""), "\(pickEvent["ai"] ?? "")")
        XCTAssertNil(pickEvent["enc"], "no encoder result without a model")
        XCTAssertEqual(nodes(pickEvent).map { $0.src }, ["stock"])

        XCTAssertEqual(result["of"] as? Int, pickEvent["id"] as? Int)
        XCTAssertEqual(result["outcome"] as? String, "none", "no model pass follows a pick on the plain walk")
        XCTAssertEqual(result["shown"] as? String, "回覆")
        XCTAssertEqual(nodes(result).map { $0.src }, ["user"])

        XCTAssertEqual(commitEvent["text"] as? String, "回覆")
        XCTAssertEqual(commitEvent["picks"] as? Int, 1)
        XCTAssertEqual(commitEvent["deletes"] as? Int, 0)
        XCTAssertEqual(nodes(commitEvent).map { $0.src }, ["user"])

        let buffers = Set(e.compactMap { $0["buf"] as? Int })
        XCTAssertEqual(buffers.count, 1, "one composing buffer, one id")
        XCTAssertEqual(Set(e.compactMap { $0["id"] as? Int }).count, 3)
    }

    func testABufferWithoutACorrectionLeavesNoTrace() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        commit(rig)
        XCTAssertEqual(try events(runtime).count, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: try XCTUnwrap(runtime.correctionLog.path)), "no file until there is something to write")
    }

    func testTheSwitchOffMeansNothingIsKeptOrWritten() throws {
        UserDefaults.standard.set(false, forKey: enabledKey)
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        _ = pick(rig, "回覆")
        backspace(rig)
        commit(rig)
        XCTAssertEqual(try events(runtime).count, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: try XCTUnwrap(runtime.correctionLog.path)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir + "/corrections.jsonl"))
    }

    func testTurningTheSwitchOnMidwayStartsLoggingWithoutARestart() throws {
        UserDefaults.standard.set(false, forKey: enabledKey)
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        UserDefaults.standard.set(true, forKey: enabledKey)  // `defaults write ... -bool true`
        _ = pick(rig, "回覆")
        commit(rig)
        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }, ["pick", "pick_result", "commit"])
        UserDefaults.standard.set(false, forKey: enabledKey)
        let rig2 = Rig(runtime)
        rig2.typeReadings(huifu)
        _ = pick(rig2, "回覆")
        commit(rig2)
        XCTAssertEqual(try events(runtime).count, 3, "off again: nothing more")
    }

    func testBackspaceAndDeleteGiveDeleteEvents() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        let before = rig.buffer
        backspace(rig)  // the 覆/復 syllable
        rig.left()
        forwardDelete(rig)  // the 回 syllable, forward
        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }, ["delete", "delete"])
        XCTAssertEqual(e[0]["key"] as? String, "backspace")
        XCTAssertEqual(e[0]["cursor"] as? Int, 2)
        XCTAssertEqual(e[0]["removed_readings"] as? [String], ["ㄈㄨˋ"])
        XCTAssertEqual(e[0]["removed_text"] as? String, String(before.suffix(1)))
        XCTAssertEqual(e[0]["removed_src"] as? String, "stock")
        XCTAssertEqual(e[0]["shown"] as? String, before)
        XCTAssertEqual(e[0]["readings"] as? [String], huifu)
        XCTAssertEqual(e[1]["key"] as? String, "delete")
        XCTAssertEqual(e[1]["cursor"] as? Int, 0)
        XCTAssertEqual(e[1]["removed_readings"] as? [String], ["ㄏㄨㄟˊ"])
        XCTAssertEqual(e[1]["readings"] as? [String], ["ㄏㄨㄟˊ"])
        XCTAssertEqual(e[1]["buf"] as? Int, e[0]["buf"] as? Int)
    }

    func testABufferDeletedAwayEndsItsEventsAndTheNextOneHasItsOwnId() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(["ㄏㄨㄟˊ"])
        backspace(rig)  // empty again: the buffer is gone
        rig.typeReadings(["ㄏㄨㄟˊ"])
        backspace(rig)
        let ids = try events(runtime).compactMap { $0["buf"] as? Int }
        XCTAssertEqual(ids.count, 2)
        XCTAssertNotEqual(ids[0], ids[1])
    }

    func testDeletingTheTonePartOfASyllableInTheReadingBufferIsNotADelete() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(["ㄏㄨㄟˊ"])
        rig.type("cj")  // ㄏㄨ in the reading buffer, not composed
        backspace(rig)  // takes back the typing, not a chosen char
        XCTAssertEqual(try events(runtime).count, 0)
    }

    func testLiteralsAreNotAModelsChoice() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        let savedShift = Preferences.slothEShiftToggleEnabled, savedKeypad = Preferences.selectCandidateWithNumericKeypad
        Preferences.slothEShiftToggleEnabled = true
        Preferences.selectCandidateWithNumericKeypad = false
        defer {
            Preferences.slothEShiftToggleEnabled = savedShift
            Preferences.selectCandidateWithNumericKeypad = savedKeypad
        }
        rig.typeReadings(huifu)
        let keypad = KeyHandlerInput(inputText: "5", keyCode: 87, charCode: 0x35, flags: [.numericPad], isVerticalMode: false)
        _ = rig.handler.handle(input: keypad, state: rig.delegate.state) { rig.delegate.take($0) } errorCallback: {}
        let shown = rig.buffer
        backspace(rig)  // the literal goes: not logged
        XCTAssertTrue(shown.hasSuffix("5"), shown)
        XCTAssertEqual(try events(runtime).count, 0)
    }

    // The user-override model ("remembered picks") fixes a node when its reading is typed again. That node is
    // not the user's choice in this buffer and not the walk's: "override".
    func testAnOverrideModelSuggestionIsAttributedToIt() throws {
        let runtime = stockRuntime()
        let first = Rig(runtime)
        first.typeReadings(huifu)
        _ = pick(first, "回覆")  // teaches the model
        commit(first)

        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        XCTAssertEqual(rig.buffer, "回覆", "the remembered pick is back without a pick")
        backspace(rig)  // an event to read the sources from
        var e = try events(runtime)
        let delete = try XCTUnwrap(e.last)
        XCTAssertEqual(delete["ev"] as? String, "delete")
        XCTAssertEqual(delete["removed_src"] as? String, "override")
        XCTAssertEqual(nodes(delete).map { $0.src }, ["override"])
        XCTAssertEqual(nodes(delete).map { $0.text }, ["回覆"])

        // typing the syllable again, then picking on the node: now it is the user's
        rig.typeReadings(["ㄈㄨˋ"])
        XCTAssertEqual(rig.buffer, "回覆")
        let second = Rig(runtime)
        second.typeReadings(huifu)
        XCTAssertEqual(second.buffer, "回覆")
        _ = pick(second, "回復")
        e = try events(runtime)
        let picks = e.filter { $0["ev"] as? String == "pick" }
        let overridePick = try XCTUnwrap(picks.last)
        XCTAssertEqual(overridePick["from"] as? String, "回覆")
        XCTAssertEqual(overridePick["from_src"] as? String, "override", "who had chosen what the user then changed")
        XCTAssertEqual(overridePick["to"] as? String, "回復")
        let result = try XCTUnwrap(e.last)
        XCTAssertEqual(result["ev"] as? String, "pick_result")
        XCTAssertEqual(nodes(result).map { $0.src }, ["user"], "a pick on an override node makes it the user's")
    }

    // A phrase chosen in the associated-phrases window (Shift+Return after 中華) fixes a longer node.
    func testAnAssociatedPhrasePick() throws {
        let saved = Preferences.associatedPhrasesEnabled
        Preferences.associatedPhrasesEnabled = false
        defer { Preferences.associatedPhrasesEnabled = saved }
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.type("5j/ cj86")  // 中華
        let before = rig.buffer
        XCTAssertEqual(before, "中華")
        rig.key(" ", keyCode: 0, charCode: 13, flags: [.shift])
        guard let window = rig.delegate.state as? InputState.AssociatedPhrases else { return XCTFail("\(rig.delegate.state)") }
        let phrase = window.candidates[0]
        rig.handler.fixNodeForAssociatedPhraseWithPrefix(
            at: Int(window.cursorIndex), prefixReading: window.prefixReading, prefixValue: window.prefixValue,
            associatedPhraseReading: phrase.reading, associatedPhraseValue: phrase.value)
        rig.delegate.take(rig.handler.buildInputtingState())
        XCTAssertEqual(rig.buffer, "中華民國")
        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }, ["pick", "pick_result"])
        XCTAssertEqual(e[0]["window"] as? String, "associated")
        XCTAssertEqual(e[0]["shown"] as? String, before)
        XCTAssertEqual(e[0]["to"] as? String, phrase.value)
        XCTAssertEqual(e[0]["start"] as? Int, 0)
        XCTAssertEqual(e[0]["len"] as? Int, phrase.value.count)
        XCTAssertEqual(e[1]["shown"] as? String, "中華民國")
        XCTAssertEqual(nodes(e[1]).map { $0.src }, ["user"])
    }

    func testTabCyclingIsAPickWithItsOwnWindowName() throws {
        let runtime = stockRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        let before = rig.buffer
        rig.key("\t", keyCode: 48, charCode: 9)
        XCTAssertNotEqual(rig.buffer, before)
        let pickEvent = try XCTUnwrap(try events(runtime).first)
        XCTAssertEqual(pickEvent["ev"] as? String, "pick")
        XCTAssertEqual(pickEvent["window"] as? String, "tab")
        XCTAssertEqual(pickEvent["from"] as? String, before)
        let to = try XCTUnwrap(pickEvent["to"] as? String)
        XCTAssertFalse(to.isEmpty)
        XCTAssertTrue(rig.buffer.contains(to), "\(to) in \(rig.buffer)")
    }

    // MARK: retype after commit

    func testBackspaceAfterACommitAndARetypeGiveOneRetypeEvent() throws {
        let runtime = stockRuntime()
        var now = 100.0
        let first = Rig(runtime)
        first.handler.slothEClock = { now }
        first.typeReadings(huifu)
        _ = pick(first, "回覆")
        commit(first)  // t = 100
        let committed = try events(runtime).filter { $0["ev"] as? String == "commit" }
        let firstBuf = try XCTUnwrap(committed.first?["buf"] as? Int)

        now = 110
        backspace(first)  // deletes 覆 (the app does)
        now = 111
        backspace(first)  // deletes 回
        XCTAssertEqual(try events(runtime).filter { $0["ev"] as? String == "retype_after_commit" }.count, 0, "nothing until the retyping is committed")
        now = 115
        first.typeReadings(huifu)  // the same readings again; the model remembers the pick
        XCTAssertEqual(first.buffer, "回覆")
        commit(first)  // t = 115

        let e = try events(runtime)
        let retype = try XCTUnwrap(e.last)
        XCTAssertEqual(retype["ev"] as? String, "retype_after_commit")
        XCTAssertEqual(retype["deleted"] as? Int, 2)
        XCTAssertEqual(retype["approx"] as? Bool, true)
        XCTAssertEqual(retype["tail"] as? String, "回覆")
        XCTAssertEqual(retype["tail_src"] as? [String], ["user", "user"])
        XCTAssertEqual(retype["prev_text"] as? String, "回覆")
        XCTAssertEqual(retype["prev_buf"] as? Int, firstBuf)
        XCTAssertEqual(retype["after_commit_ms"] as? Int, 10_000)
        XCTAssertEqual(retype["retype_ms"] as? Int, 4_000)
        XCTAssertEqual(retype["text"] as? String, "回覆")
        XCTAssertEqual(retype["readings"] as? [String], huifu)
        XCTAssertEqual(nodes(retype).map { $0.src }, ["override"], "what the retyping got: the remembered pick")
        XCTAssertNotEqual(retype["buf"] as? Int, firstBuf)
        XCTAssertEqual(e.map { $0["ev"] as? String }.filter { $0 == "retype_after_commit" }.count, 1)
    }

    func testBackspaceAfterMoreThanSixtySecondsIsNoRetype() throws {
        let runtime = stockRuntime()
        var now = 100.0
        let rig = Rig(runtime)
        rig.handler.slothEClock = { now }
        rig.typeReadings(huifu)
        _ = pick(rig, "回覆")
        commit(rig)
        now = 161
        backspace(rig)
        now = 165
        rig.typeReadings(huifu)
        commit(rig)
        XCTAssertEqual(try events(runtime).filter { $0["ev"] as? String == "retype_after_commit" }.count, 0)
    }

    func testARetypeNeedsTheNextCommitWithinSixtySeconds() throws {
        let runtime = stockRuntime()
        var now = 100.0
        let rig = Rig(runtime)
        rig.handler.slothEClock = { now }
        rig.typeReadings(huifu)
        commit(rig)
        now = 105
        backspace(rig)
        now = 170  // 65 s after the Backspace
        rig.typeReadings(huifu)
        commit(rig)
        XCTAssertEqual(try events(runtime).count, 0)
    }

    func testANavigationKeyEndsTheRetype() throws {
        let runtime = stockRuntime()
        var now = 100.0
        let rig = Rig(runtime)
        rig.handler.slothEClock = { now }
        rig.typeReadings(huifu)
        commit(rig)
        now = 105
        backspace(rig)
        rig.left()  // the user went elsewhere: the context is reset
        now = 108
        rig.typeReadings(huifu)
        commit(rig)
        XCTAssertEqual(try events(runtime).count, 0)
    }
}

// MARK: - KeyHandler, with the models

/// v3.4 whole-buffer gate, the hidden switch on.
final class V34qModelTests: V34qKeyHandlerCase {
    override var legacyDecoderGate: Bool { false }

    override func setUpWithError() throws {
        try super.setUpWithError()
        UserDefaults.standard.removeObject(forKey: "SlothEPauseGateEnabled")
    }

    func modelRuntime() -> SlothERuntime { makeRuntime(logPath: latencyLog) }

    func home(_ rig: Rig) { rig.key("\u{F729}", keyCode: 115, charCode: 0xF729) }

    // 會再加以討論: the plain walk has 會在 (the dictionary's word), the encoder prefers 再: "inwalk". A pick back to
    // 會在 logs the encoder's numbers for the span, and the pick_result says what the pass did afterwards.
    func testInwalkChoiceAndTheEncoderNumbersOfAPick() throws {
        let runtime = modelRuntime()
        let rig = Rig(runtime)
        rig.handler.slothEClientID = "com.example.editor"
        let readings = ["ㄏㄨㄟˋ", "ㄗㄞˋ", "ㄐㄧㄚ", "ㄧˇ", "ㄊㄠˇ", "ㄌㄨㄣˋ"]
        rig.typeReadings(readings)
        rig.drain()
        XCTAssertEqual(rig.buffer, "會再加以討論")
        home(rig)
        guard let window = pick(rig, "會在") else { return }
        rig.drain()
        XCTAssertEqual(rig.buffer.hasPrefix("會在"), true, rig.buffer)
        commit(rig)

        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }, ["pick", "pick_result", "commit"])
        let p = e[0]
        XCTAssertEqual(p["ai"] as? String, "on")
        XCTAssertEqual(p["from"] as? String, "會再")
        XCTAssertEqual(p["from_src"] as? String, "inwalk", "the plain walk has 會在: 會再 is the encoder's")
        XCTAssertEqual(p["to"] as? String, "會在")
        XCTAssertEqual(p["rank"] as? Int, window.candidates.firstIndex(where: { $0.value == "會在" }))
        XCTAssertEqual(p["shown"] as? String, "會再加以討論")
        XCTAssertEqual(nodes(p).first?.src, "inwalk")
        XCTAssertEqual(nodes(p).first?.text, "會再")
        // the encoder, per position of the span (positions 0 and 1: 會 and 再 / 在)
        let enc = try XCTUnwrap(p["enc"] as? [[String: Any]])
        XCTAssertEqual(enc.map { $0["pos"] as? Int }, [0, 1])
        let second = enc[1]
        let top = try XCTUnwrap(second["top"] as? [[Any]])
        XCTAssertEqual(top.count, 3)
        XCTAssertEqual(top.first?.first as? String, "再", "the encoder's first at the second position")
        XCTAssertEqual(second["from"] as? String, "再")
        XCTAssertEqual(second["to"] as? String, "在")
        let fromLP = try XCTUnwrap(second["from_lp"] as? Double)
        let toLP = try XCTUnwrap(second["to_lp"] as? Double)
        XCTAssertGreaterThan(fromLP, toLP, "the encoder liked what was shown better than what the user picked")
        XCTAssertGreaterThan(fromLP, -1.0)
        XCTAssertLessThan(toLP, -1.0)

        let result = e[1]
        XCTAssertEqual(result["of"] as? Int, p["id"] as? Int)
        XCTAssertTrue(["applied", "unchanged", "settled", "consumed"].contains(result["outcome"] as? String ?? ""), "\(result["outcome"] ?? "")")
        XCTAssertEqual((result["shown"] as? String)?.hasPrefix("會在"), true)
        XCTAssertEqual(nodes(result).first?.src, "user")
        XCTAssertEqual(e[2]["picks"] as? Int, 1)
    }

    // 會自己把舊的 settles with a decoder pin on 舊 (decided with 的 on its right). A pick on it logs the decoder's
    // request: the candidates, their encoder terms, the decoder scores, the blend and the probability.
    func testAPinIsAttributedAndItsDecoderNumbersAreLogged() throws {
        let runtime = modelRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(SlothEV34KeyHandlerTests.huiZiJiBaJiuDe)
        rig.drain()
        XCTAssertEqual(rig.buffer, "會自己把舊的")
        rig.left()  // the window of the node before the cursor: 舊
        rig.down()
        guard let window = rig.delegate.state as? InputState.ChoosingCandidate,
            let other = window.candidates.first(where: { $0.value != "舊" && $0.value.count == 1 })
        else { return XCTFail("\(rig.delegate.state)") }
        rig.handler.fixNode(
            reading: other.reading, value: other.value, originalCursorIndex: Int(window.originalCursorIndex),
            useMoveCursorAfterSelectionSetting: false)
        rig.delegate.take(rig.handler.buildInputtingState())
        rig.drain()

        let pickEvent = try XCTUnwrap(try events(runtime).first)
        XCTAssertEqual(pickEvent["from"] as? String, "舊")
        XCTAssertEqual(pickEvent["from_src"] as? String, "pin")
        let dec = try XCTUnwrap(pickEvent["dec"] as? [[String: Any]], "the pass's request at that node")
        let request = try XCTUnwrap(dec.first)
        XCTAssertEqual(request["pass"] as? String, "key")
        XCTAssertEqual(request["s"] as? Int, 4)
        XCTAssertEqual(request["n"] as? Int, 1)
        XCTAssertEqual(request["pin"] as? String, "舊")
        let values = try XCTUnwrap(request["values"] as? [String])
        XCTAssertTrue(values.contains("舊"))
        XCTAssertLessThanOrEqual(values.count, 3)
        XCTAssertEqual((request["enc"] as? [Double])?.count, values.count)
        XCTAssertEqual((request["dec"] as? [Double])?.count, values.count)
        XCTAssertEqual((request["blend"] as? [Double])?.count, values.count)
        XCTAssertEqual(request["best"] as? String, "舊")
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(request["p"] as? Double), 0.5, "a pin needs p >= tau")
    }

    // The correction entry of a legal-but-wrong syllable (v3.2b), picked from the window: the reading was
    // replaced; the log names both readings.
    func testALegalTypoEntryPick() throws {
        let savedEntry = Preferences.slothETypoEntryEnabled
        Preferences.slothETypoEntryEnabled = true
        defer { Preferences.slothETypoEntryEnabled = savedEntry }
        Preferences.slothEPauseGateEnabled = false
        let runtime = modelRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(["ㄋㄧˇ", "ㄏㄠˇ", "ㄇㄚ"])  // 你好嗎, the cursor at the end
        rig.drain()
        let before = rig.buffer
        rig.handler.slothEInstallLegalEntryForTesting(withReading: "ㄇㄚˇ", value: "馬")
        rig.down()
        guard let window = rig.delegate.state as? InputState.ChoosingCandidate,
            let slot = window.candidates.firstIndex(where: { $0.isLegalTypoEntry })
        else { return XCTFail("no entry in the window: \(rig.delegate.state)") }
        rig.handler.slothEApplyLegalTypoCorrection(withReading: "ㄇㄚˇ", slot: slot, originalCursorIndex: Int(window.originalCursorIndex))
        rig.delegate.take(rig.handler.buildInputtingState())
        rig.drain()

        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }.prefix(2), ["pick", "pick_result"])
        let p = e[0]
        XCTAssertEqual(p["window"] as? String, "legal_typo")
        XCTAssertEqual(p["from_reading"] as? String, "ㄇㄚ")
        XCTAssertEqual(p["to_reading"] as? String, "ㄇㄚˇ")
        XCTAssertEqual(p["start"] as? Int, 2)
        XCTAssertEqual(p["len"] as? Int, 1)
        XCTAssertEqual(p["rank"] as? Int, slot)
        let from = try XCTUnwrap(p["from"] as? String)
        XCTAssertFalse(from.isEmpty)
        XCTAssertTrue(before.hasSuffix(from), "\(from) is the node that was at the cursor, in \(before)")
        XCTAssertFalse((p["to"] as? String ?? "").isEmpty)
        XCTAssertEqual(p["shown"] as? String, before)
        XCTAssertEqual(p["top5"] as? [String], Array(window.candidates.prefix(5).map { $0.value }))
        XCTAssertEqual(e[1]["of"] as? Int, p["id"] as? Int)
        XCTAssertEqual(e[1]["readings"] as? [String], ["ㄋㄧˇ", "ㄏㄠˇ", "ㄇㄚˇ"])
    }

    // An illegal reading, its correction window, a pick: the typed reading and the chosen syllable are logged.
    func testATypoWindowPick() throws {
        let runtime = modelRuntime()
        let rig = Rig(runtime)
        rig.handler.slothETypoWaitMilliseconds = 3000
        rig.type("su3")  // 你
        rig.type("1m4")  // ㄅㄩˋ: not a reading
        rig.key(" ", keyCode: 49, charCode: 32)
        guard let window = rig.delegate.state as? InputState.ChoosingTypoCorrection else { return XCTFail("\(rig.delegate.state)") }
        let k = min(2, window.candidates.count - 1)
        let picked = window.candidates[k]
        rig.handler.slothEApplyTypoCorrection(withReading: picked.reading, value: picked.value, rank: k)
        rig.delegate.take(rig.handler.buildInputtingState())
        rig.drain()

        let e = try events(runtime)
        XCTAssertEqual(e.map { $0["ev"] as? String }.prefix(2), ["pick", "pick_result"])
        let p = e[0]
        XCTAssertEqual(p["window"] as? String, "typo")
        XCTAssertEqual(p["from_reading"] as? String, "ㄅㄩˋ")
        XCTAssertEqual(p["to_reading"] as? String, picked.reading)
        XCTAssertEqual(p["to"] as? String, picked.value)
        XCTAssertEqual(p["rank"] as? Int, k)
        XCTAssertEqual(p["top5"] as? [String], Array(window.candidates.prefix(5).map { $0.value }))
        XCTAssertEqual(p["start"] as? Int, 1)
        XCTAssertEqual(p["readings"] as? [String], ["ㄋㄧˇ"], "the buffer before the corrected syllable went in")
        XCTAssertEqual(nodes(e[1]).last?.src, "user")
    }
}

/// The v3.2 typing-pause gate (off by default; on here): its sticky pin is "pause".
final class V34qPauseModelTests: V34qKeyHandlerCase {
    func testAStickyPinFromThePauseGateIsPause() throws {
        let runtime = makeRuntime(logPath: latencyLog)
        let rig = Rig(runtime)
        let readings = SlothEPauseGateTests.sentences[32]  // 乃是濟弱扶貧的具體實踐
        rig.typeReadings(readings)
        rig.drain()
        XCTAssertEqual(rig.buffer, "乃是濟若扶貧的具體實踐", "the per-key gate")
        rig.firePause()
        XCTAssertEqual(rig.buffer, "乃是濟弱扶貧的具體實踐", "after the pause")
        backspace(rig)  // an event to read the sources from
        let delete = try XCTUnwrap(try events(runtime).first)
        let weak = nodes(delete).filter { $0.text.contains("弱") }
        XCTAssertEqual(weak.map { $0.src }, ["pause"], "\(nodes(delete))")
    }
}
