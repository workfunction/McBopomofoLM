// McBopomofoLM v3.4r: remembered candidate picks (learned-picks.json).
//
//   V34rStoreTests        the store alone (SlothELearnedPicks): the 2nd identical pick teaches, expiry, abstain both
//                         ways, undo, capacity, persistence, file safety, reset, the switch. No models.
//   V34rKeyHandlerTests   KeyHandler on an unloaded runtime (the stock walk): two picks teach, the third buffer shows
//                         the word; a pick of another word undoes it; switch off; Tab is not remembered; the
//                         correction log's src "learned". No models.
//   V34rModelTests        the real models: a remembered value stays although the decoder gate prefers another one.
//
// The hidden preference is SlothELearnedPicksEnabled (Bool, default YES). All sentences here are made up for the
// tests.

import AppKit
import XCTest

@testable import McBopomofo

private let learnedKey = "SlothELearnedPicksEnabled"
private let day: TimeInterval = 24 * 3600

/// A UserDefaults in memory for the store's switch (object(forKey:) is what the store reads), with the KVO
/// notifications a `defaults write` gives.
final class SwitchDefaults: UserDefaults {
    private var values: [String: Bool] = [:]
    private let lock = NSLock()

    override func object(forKey defaultName: String) -> Any? {
        lock.lock()
        defer { lock.unlock() }
        return values[defaultName]
    }

    override func bool(forKey defaultName: String) -> Bool {
        (object(forKey: defaultName) as? Bool) ?? false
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

/// The store applies changes on its queue: these wait for them, as the next buffer would.
func learn(_ s: SlothELearnedPicks, _ reading: String, _ value: String) {
    s.notePick(withReading: reading, value: value)
    s.waitForTesting()
}

func applied(_ s: SlothELearnedPicks, _ reading: String, _ value: String) {
    s.noteAppliedReading(reading, value: value)
    s.waitForTesting()
}

// MARK: - The store

final class V34rStoreTests: XCTestCase {
    var dir = ""
    var defaults = SwitchDefaults(suiteName: nil)!
    var now = Date(timeIntervalSince1970: 1_800_000_000)

    override func setUpWithError() throws {
        dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("v34r-" + UUID().uuidString)
        defaults = SwitchDefaults(suiteName: nil)!
        now = Date(timeIntervalSince1970: 1_800_000_000)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(atPath: dir)
    }

    var path: String { (dir as NSString).appendingPathComponent("learned-picks.json") }

    func store(_ at: String? = nil) -> SlothELearnedPicks {
        let s = SlothELearnedPicks(path: at ?? path, defaults: defaults)
        s.clockForTesting = { [unowned self] in self.now }
        s.waitForTesting()  // loaded
        return s
    }

    func later(_ seconds: TimeInterval) { now = now.addingTimeInterval(seconds) }

    func testOnByDefaultAndNothingWithoutAPath() {
        XCTAssertTrue(store().enabled, "the switch defaults to on")
        let none = SlothELearnedPicks(path: nil, defaults: defaults)
        XCTAssertFalse(none.enabled)
        learn(none, "ㄒㄧㄝˇ", "寫")
        learn(none, "ㄒㄧㄝˇ", "寫")
        XCTAssertNil(none.proposal(forReading: "ㄒㄧㄝˇ"))
    }

    func testTheFirstPickTeachesNothingTheSecondIdenticalOneDoes() {
        let s = store()
        learn(s, "ㄒㄧㄝˇ", "寫")
        XCTAssertNil(s.proposal(forReading: "ㄒㄧㄝˇ"), "one pick is not enough")
        later(3 * day)
        learn(s, "ㄒㄧㄝˇ", "寫")
        XCTAssertEqual(s.proposal(forReading: "ㄒㄧㄝˇ"), "寫")
        XCTAssertNil(s.proposal(forReading: "ㄒㄧㄝ"), "the key is the exact reading span")
        XCTAssertNil(s.proposal(forReading: "ㄒㄧㄝˇ-ㄗˋ"))
    }

    func testTwoPicksMoreThan30DaysApartTeachNothing() {
        let s = store()
        learn(s, "ㄊㄧㄢˊ", "填")
        later(29 * day)
        s.proposal(forReading: "ㄊㄧㄢˊ").map { XCTFail("learned from one pick: \($0)") }
        later(2 * day)  // the first pick is now 31 days old and expired
        learn(s, "ㄊㄧㄢˊ", "填")
        XCTAssertNil(s.proposal(forReading: "ㄊㄧㄢˊ"), "the two picks are 31 days apart")
        later(day)
        learn(s, "ㄊㄧㄢˊ", "填")
        XCTAssertEqual(s.proposal(forReading: "ㄊㄧㄢˊ"), "填", "the two newest are a day apart")
    }

    func testALearnedKeyExpires30DaysAfterItsLastUseOrConfirmation() {
        let s = store()
        learn(s, "ㄉㄠˋ", "到")
        learn(s, "ㄉㄠˋ", "到")
        later(20 * day)
        XCTAssertEqual(s.proposal(forReading: "ㄉㄠˋ"), "到")
        applied(s, "ㄉㄠˋ", "到")  // used: 30 more days
        later(25 * day)
        XCTAssertEqual(s.proposal(forReading: "ㄉㄠˋ"), "到", "45 days after the picks, 25 after the last use")
        later(6 * day)
        XCTAssertNil(s.proposal(forReading: "ㄉㄠˋ"), "31 days after the last use")
        XCTAssertEqual(s.keyCountForTesting, 0)

        // a confirmation (the same pick again) also extends it
        learn(s, "ㄉㄥ", "登")
        learn(s, "ㄉㄥ", "登")
        later(29 * day)
        learn(s, "ㄉㄥ", "登")
        later(29 * day)
        XCTAssertEqual(s.proposal(forReading: "ㄉㄥ"), "登")
        // noteApplied for a value that is not the proposal changes nothing
        applied(s, "ㄉㄥ", "燈")
        later(2 * day)
        XCTAssertNil(s.proposal(forReading: "ㄉㄥ"))
    }

    func testAbstainWhenSheCorrectedBothWaysAndHowItResolves() {
        let s = store()
        learn(s, "ㄗㄞˋ", "再")  // 在 -> 再
        learn(s, "ㄗㄞˋ", "在")  // 再 -> 在
        XCTAssertNil(s.proposal(forReading: "ㄗㄞˋ"))
        learn(s, "ㄗㄞˋ", "再")
        XCTAssertNil(s.proposal(forReading: "ㄗㄞˋ"), "the two newest picks still differ")
        learn(s, "ㄗㄞˋ", "再")
        XCTAssertEqual(s.proposal(forReading: "ㄗㄞˋ"), "再", "two identical picks in a row resolve it")
        // and back
        learn(s, "ㄗㄞˋ", "在")
        XCTAssertNil(s.proposal(forReading: "ㄗㄞˋ"))
        learn(s, "ㄗㄞˋ", "在")
        XCTAssertEqual(s.proposal(forReading: "ㄗㄞˋ"), "在")
        XCTAssertEqual(s.picksForReading(forTesting: "ㄗㄞˋ")?.count, 4, "at most 4 picks are kept per key")
    }

    func testAContraryPickUndoesALearnedValueAtOnce() {
        let s = store()
        learn(s, "ㄢˋ-ㄐㄧㄢˋ", "按鍵")
        learn(s, "ㄢˋ-ㄐㄧㄢˋ", "按鍵")
        XCTAssertEqual(s.proposal(forReading: "ㄢˋ-ㄐㄧㄢˋ"), "按鍵")
        learn(s, "ㄢˋ-ㄐㄧㄢˋ", "案件")
        XCTAssertNil(s.proposal(forReading: "ㄢˋ-ㄐㄧㄢˋ"), "one pick against it is enough to stop")
    }

    func testCapacityDropsTheLeastRecentlyTouchedKey() {
        let s = store()
        s.capacity = 3
        for (k, r) in ["ㄅㄚ", "ㄅㄚˊ", "ㄅㄚˇ"].enumerated() {
            learn(s, r, "\(k)")
            learn(s, r, "\(k)")
            later(60)
        }
        applied(s, "ㄅㄚ", "0")  // the oldest key is used: now the newest
        later(60)
        learn(s, "ㄅㄚˋ", "3")
        XCTAssertEqual(s.keyCountForTesting, 3)
        XCTAssertEqual(s.proposal(forReading: "ㄅㄚ"), "0")
        XCTAssertNil(s.picksForReading(forTesting: "ㄅㄚˊ"), "the least recently touched key went")
        XCTAssertNotNil(s.picksForReading(forTesting: "ㄅㄚˇ"))
    }

    func testItIsKeptAcrossANewStoreAndTheFileIsPrivate() throws {
        let s = store()
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄓㄤˋ-ㄉㄢ", "帳單")
        s.flush()
        let attributes = try FileManager.default.attributesOfItem(atPath: path)
        XCTAssertEqual((attributes[.posixPermissions] as? NSNumber)?.intValue, 0o600)
        XCTAssertFalse(FileManager.default.fileExists(atPath: path + ".tmp"))

        let again = store()  // a new process, the same file
        XCTAssertEqual(again.proposal(forReading: "ㄕˋ"), "是")
        XCTAssertNil(again.proposal(forReading: "ㄓㄤˋ-ㄉㄢ"))
        learn(again, "ㄓㄤˋ-ㄉㄢ", "帳單")
        XCTAssertEqual(again.proposal(forReading: "ㄓㄤˋ-ㄉㄢ"), "帳單", "the first pick was kept")

        // a file that someone made 0644 is replaced by a 0600 one at the next write
        again.flush()
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: path)
        learn(again, "ㄅㄨˋ", "不")
        again.flush()
        let mode = try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? NSNumber
        XCTAssertEqual(mode?.intValue, 0o600)
    }

    func testASymlinkIsNeitherReadNorWrittenThrough() throws {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let victim = (dir as NSString).appendingPathComponent("victim.json")
        let other = SlothELearnedPicks(path: victim, defaults: defaults)
        other.waitForTesting()
        learn(other, "ㄒㄧㄝˇ", "寫")
        learn(other, "ㄒㄧㄝˇ", "寫")
        other.flush()
        let victimBytes = try Data(contentsOf: URL(fileURLWithPath: victim))
        try FileManager.default.createSymbolicLink(atPath: path, withDestinationPath: victim)

        let s = store()
        XCTAssertNil(s.proposal(forReading: "ㄒㄧㄝˇ"), "the symlinked file was not read")
        learn(s, "ㄉㄠˋ", "到")
        s.flush()
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: victim)), victimBytes, "nothing written through the link")
        XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: path), victim, "the link is left alone")
        XCTAssertFalse(FileManager.default.fileExists(atPath: path + ".tmp"))

        // a symlinked temporary file is removed, not followed
        try FileManager.default.removeItem(atPath: path)
        try FileManager.default.createSymbolicLink(atPath: path + ".tmp", withDestinationPath: victim)
        learn(s, "ㄉㄠˋ", "到")
        s.flush()
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: victim)), victimBytes)
        XCTAssertTrue(FileManager.default.fileExists(atPath: path))
        XCTAssertEqual(store().proposal(forReading: "ㄉㄠˋ"), "到")
    }

    func testForgetAllClearsTheFileAndTheMemoryEvenWhenOff() throws {
        let s = store()
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        s.flush()
        XCTAssertTrue(FileManager.default.fileExists(atPath: path))
        defaults.set(false, forKey: learnedKey)
        s.forgetAll()
        s.waitForTesting()  // Sol r54: the file goes on the store's queue
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        defaults.set(true, forKey: learnedKey)
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"))
        XCTAssertEqual(s.keyCountForTesting, 0)
        XCTAssertNil(store().proposal(forReading: "ㄕˋ"))
    }

    // [Sol r55] forget arrives while a write is running (between the temporary file and the rename): the rename yields
    func testForgetDuringAWriteWins() throws {
        let s = store()
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        s.beforeRenameHookForTesting = {
            s.forgetAll()                // the menu, while the write is under way
            s.suspendQueueForTesting()   // hold the forget's own block: what the write did is what is seen
        }
        s.flush()
        s.beforeRenameHookForTesting = nil
        XCTAssertFalse(FileManager.default.fileExists(atPath: path), "no file appears after forget returned")
        XCTAssertFalse(FileManager.default.fileExists(atPath: path + ".tmp"))
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"))
        s.resumeQueueForTesting()
        s.waitForTesting()
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        XCTAssertEqual(s.keyCountForTesting, 0)
    }

    // [Sol r56] forget cannot return between a write's forget check and its rename: it waits for that one rename (the
    // queue stays busy, so this is not a wait for the queue), and its queued deletion then removes the file
    func testForgetWaitsForARenameAlreadyUnderWay() throws {
        let s = store()
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        let returned = DispatchSemaphore(value: 0)
        let flags = NSLock()
        var returnedDuringRename = false
        s.renameLockedHookForTesting = {
            s.suspendQueueForTesting()  // hold the forget's own block: what the write did is what is seen
            DispatchQueue.global().async {
                s.forgetAll()  // the menu, after the write's check passed and before its rename
                returned.signal()
            }
            if returned.wait(timeout: .now() + 0.5) == .success {
                flags.lock()
                returnedDuringRename = true
                flags.unlock()
                returned.signal()
            }
        }
        s.flush()
        s.renameLockedHookForTesting = nil
        XCTAssertEqual(returned.wait(timeout: .now() + 10), .success, "forget returned once the rename was done")
        flags.lock()
        XCTAssertFalse(returnedDuringRename, "forget did not return between the check and the rename")
        flags.unlock()
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: path), "the rename forget waited for")
        s.resumeQueueForTesting()
        s.waitForTesting()
        XCTAssertFalse(FileManager.default.fileExists(atPath: path), "the forget's deletion removed the file")
        XCTAssertFalse(FileManager.default.fileExists(atPath: path + ".tmp"))
        XCTAssertEqual(s.keyCountForTesting, 0)
    }

    // [Sol r54] forget does not wait for the queue, and a change or write queued before it brings nothing back
    func testForgetReturnsAtOnceAndAQueuedWriteDoesNotBringTheDataBack() throws {
        let s = store()
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        s.flush()
        XCTAssertEqual(s.proposal(forReading: "ㄕˋ"), "是")
        learn(s, "ㄕˋ", "是")  // a write is due in 1 s
        s.suspendQueueForTesting()  // a slow disk: the queue is busy
        RunLoop.current.run(until: Date().addingTimeInterval(1.3))  // the write is queued behind it
        s.notePick(withReading: "ㄕˋ", value: "是")  // queued too: it would republish and schedule another write
        s.forgetAll()  // a wait for the queue would never return here
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"), "empty at once, before the queue ran")
        s.resumeQueueForTesting()
        s.waitForTesting()
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        RunLoop.current.run(until: Date().addingTimeInterval(1.3))  // past the 1 s write the queued pick scheduled
        s.waitForTesting()
        XCTAssertFalse(FileManager.default.fileExists(atPath: path), "the queued write did not bring the file back")
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"))
        XCTAssertEqual(s.keyCountForTesting, 0)
        learn(s, "ㄕˋ", "事")  // learning goes on after a forget
        XCTAssertEqual(s.picksForReading(forTesting: "ㄕˋ")?.count, 1)
    }

    func testSwitchOffLearnsAndProposesNothingAndLeavesTheFileAlone() throws {
        let s = store()
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        s.flush()
        let bytes = try Data(contentsOf: URL(fileURLWithPath: path))
        let modified = try FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date

        defaults.set(false, forKey: learnedKey)  // live, no restart
        XCTAssertFalse(s.enabled)
        XCTAssertNil(s.proposal(forReading: "ㄕˋ"))
        learn(s, "ㄉㄠˋ", "到")
        learn(s, "ㄉㄠˋ", "到")
        applied(s, "ㄕˋ", "是")
        s.flush()
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: path)), bytes)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date, modified)

        defaults.set(true, forKey: learnedKey)
        XCTAssertEqual(s.proposal(forReading: "ㄕˋ"), "是", "the store was kept")
        XCTAssertNil(s.proposal(forReading: "ㄉㄠˋ"), "nothing was learned while off")
        // turned off by an absent key? No: an absent key means on
        defaults.removeObject(forKey: learnedKey)
        XCTAssertTrue(s.enabled)
    }

    // [MEDIUM 4] "used" reaches the file within the throttle window (measured from the last write)
    func testAUsedTimeSurvivesARestartWithinTheThrottleWindow() throws {
        let s = store()
        s.usedSaveIntervalSeconds = 0.3
        learn(s, "ㄕˋ", "是")
        learn(s, "ㄕˋ", "是")
        s.flush()
        for step in 1...3 {
            later(day)
            applied(s, "ㄕˋ", "是")  // no flush: the throttled write must do it
            let want = now.timeIntervalSince1970
            let deadline = Date().addingTimeInterval(3)
            var seen = 0.0
            while Date() < deadline {
                RunLoop.current.run(until: Date().addingTimeInterval(0.05))
                let fresh = SlothELearnedPicks(path: path, defaults: defaults)
                fresh.waitForTesting()
                seen = fresh.usedForReading(forTesting: "ㄕˋ")
                if seen == want { break }
            }
            XCTAssertEqual(seen, want, "write \(step) came within the window")
        }
    }

    // [MEDIUM 5] the store loads on its queue: before that, nothing is proposed and the caller reads no file
    func testTheFirstLookupBeforeTheLoadReturnsNothingWithoutDiskIO() throws {
        let seed = store()
        learn(seed, "ㄉㄠˋ", "到")
        learn(seed, "ㄉㄠˋ", "到")
        seed.flush()

        let s = SlothELearnedPicks(path: nil, defaults: defaults)
        s.clockForTesting = { [unowned self] in self.now }
        s.suspendQueueForTesting()
        s.path = path  // the load is queued behind the suspension
        XCTAssertFalse(s.loaded)
        XCTAssertNil(s.proposal(forReading: "ㄉㄠˋ"), "no proposal and no read on this thread before the load")
        s.resumeQueueForTesting()
        s.waitForTesting()
        XCTAssertTrue(s.loaded)
        XCTAssertEqual(s.proposal(forReading: "ㄉㄠˋ"), "到")
    }

    func testPathsFollowTheBundleIdAndTheTestHostHasNone() {
        let production = SlothERuntime.learnedPicksPath(forBundleIdentifier: "org.openvanilla.inputmethod.McBopomofoLM")
        let dev = SlothERuntime.learnedPicksPath(forBundleIdentifier: "org.openvanilla.inputmethod.McBopomofoLM.dev")
        XCTAssertTrue(production.hasSuffix("/Application Support/McBopomofoLM/learned-picks.json"), production)
        XCTAssertTrue(dev.hasSuffix("/Application Support/McBopomofoLM.dev/learned-picks.json"), dev)
        XCTAssertNil(SlothERuntime.shared.learnedPicks.path, "the test host never touches the real store")
        let runtime = SlothERuntime(resourcePath: SlothEKeyHandlerTests.resourcePath, logPath: (dir as NSString).appendingPathComponent("latency.log"))
        XCTAssertEqual(runtime.learnedPicks.path, path)
    }
}

// MARK: - KeyHandler, without models

/// The stock walk (a runtime without models). 回復 is the plain walk's word for ㄏㄨㄟˊ-ㄈㄨˋ; 回覆 the other one.
class V34rKeyHandlerCase: V34qKeyHandlerCase {
    var savedLearned: Any?

    /// Commit, then wait for the store to take what the commit reported.
    override func commit(_ rig: Rig) {
        super.commit(rig)
        rig.runtime.learnedPicks.waitForTesting()
    }

    /// A runtime without models whose store finished loading.
    func learningRuntime() -> SlothERuntime {
        let runtime = stockRuntime()
        runtime.learnedPicks.waitForTesting()
        return runtime
    }

    override func setUpWithError() throws {
        try super.setUpWithError()
        savedLearned = UserDefaults.standard.object(forKey: learnedKey)
        UserDefaults.standard.removeObject(forKey: learnedKey)  // the default: on
    }

    override func tearDownWithError() throws {
        if let saved = savedLearned {
            UserDefaults.standard.set(saved, forKey: learnedKey)
        } else {
            UserDefaults.standard.removeObject(forKey: learnedKey)
        }
        try super.tearDownWithError()
    }

    /// Types the readings, picks `value` (when given) and commits; returns what the buffer showed before the pick.
    /// The in-memory user-override model is reset afterwards, as by a restart (it would show the picked word in the
    /// next buffer for about 30 hours by itself; the remembered picks are what this suite tests).
    @discardableResult
    func buffer(_ runtime: SlothERuntime, _ readings: [String], pick value: String? = nil) -> String {
        let rig = Rig(runtime)
        rig.typeReadings(readings)
        let shown = rig.buffer
        if let value = value {
            pick(rig, value)
        }
        commit(rig)
        runtime.learnedPicks.waitForTesting()
        LanguageModelManager.resetUserOverrideModelForTesting()
        return shown
    }
}

final class V34rKeyHandlerTests: V34rKeyHandlerCase {
    func testTwoPicksTeachAndTheNextBufferShowsTheWord() throws {
        let runtime = learningRuntime()
        XCTAssertEqual(buffer(runtime, huifu, pick: "回覆"), "回復")
        XCTAssertEqual(buffer(runtime, huifu), "回復", "one pick teaches nothing")
        XCTAssertEqual(buffer(runtime, huifu, pick: "回覆"), "回復")
        XCTAssertEqual(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "回覆")
        XCTAssertEqual(buffer(runtime, huifu), "回覆", "the remembered word, without a pick")
        XCTAssertEqual(buffer(runtime, huifu + ["ㄊㄚ"]), "回覆他", "also inside a longer buffer")
    }

    func testTheRememberedWordIsALearnedNodeInTheCorrectionLog() throws {
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        let rig = Rig(runtime)
        rig.typeReadings(huifu + ["ㄊㄚ"])
        XCTAssertEqual(rig.buffer, "回覆他")
        // a pick elsewhere makes the buffer a logged one: the remembered node is "learned"
        pick(rig, "她")
        commit(rig)
        let e = try events(runtime)
        let p = try XCTUnwrap(e.first { $0["ev"] as? String == "pick" })
        XCTAssertEqual(nodes(p).first?.src, "learned")
        XCTAssertEqual(nodes(p).first?.text, "回覆")
    }

    func testAPickOfAnotherWordUndoesIt() throws {
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        XCTAssertEqual(buffer(runtime, huifu, pick: "回復"), "回覆", "the learned word was on screen")
        XCTAssertNil(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "her pick counted against it")
        XCTAssertEqual(buffer(runtime, huifu), "回復")
    }

    func testAPickInsideALearnedWordCountsAgainstIt() throws {
        // learned: ㄏㄨㄟˊ-ㄈㄨˋ -> 回覆; she then picks the single char 付 on its second syllable
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        XCTAssertEqual(rig.buffer, "回覆")
        pick(rig, "付")
        XCTAssertTrue(rig.buffer.hasSuffix("付"), rig.buffer)
        commit(rig)
        XCTAssertNil(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "the word she broke up no longer proposes")
        let picks = try XCTUnwrap(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ"))
        XCTAssertEqual(picks.last?.first as? String, rig.delegate.committed.last, "counted with the text she ended up with")
        XCTAssertEqual(runtime.learnedPicks.picksForReading(forTesting: "ㄈㄨˋ")?.count, 1, "and the pick itself is noted")
    }

    func testSwitchOffLearnsNothingAndWritesNothing() throws {
        UserDefaults.standard.set(false, forKey: learnedKey)
        let runtime = learningRuntime()
        buffer(runtime, huifu, pick: "回覆")
        buffer(runtime, huifu, pick: "回覆")
        runtime.learnedPicks.flush()
        XCTAssertEqual(buffer(runtime, huifu), "回復")
        XCTAssertFalse(FileManager.default.fileExists(atPath: try XCTUnwrap(runtime.learnedPicks.path)))
        UserDefaults.standard.removeObject(forKey: learnedKey)
        XCTAssertNil(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"))
    }

    func testTabIsNotRemembered() throws {
        let runtime = learningRuntime()
        for _ in 0..<2 {
            let rig = Rig(runtime)
            rig.typeReadings(huifu)
            rig.key(" ", keyCode: KeyCode.tab.rawValue, charCode: 0)  // Tab steps to the next candidate
            XCTAssertNotEqual(rig.buffer, "回復", "Tab changed the word")
            commit(rig)
        }
        XCTAssertNil(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ"))
    }

    func testTheStoreSurvivesANewRuntime() throws {
        let first = learningRuntime()
        buffer(first, huifu, pick: "回覆")
        buffer(first, huifu, pick: "回覆")
        first.learnedPicks.flush()
        let second = learningRuntime()  // the same folder: a restart
        XCTAssertEqual(buffer(second, huifu), "回覆")
        second.learnedPicks.forgetAll()
        XCTAssertEqual(buffer(second, huifu), "回復")
    }
}

// MARK: - Sol r53

final class V34rCommitOnlyTests: V34rKeyHandlerCase {
    func backspaces(_ rig: Rig, _ n: Int) { for _ in 0..<n { backspace(rig) } }

    // [HIGH 1] a pick in a buffer that is erased or cancelled teaches nothing
    func testPicksInErasedOrCancelledBuffersTeachNothing() throws {
        let runtime = learningRuntime()
        for _ in 0..<2 {
            let rig = Rig(runtime)
            rig.typeReadings(huifu)
            pick(rig, "回覆")
            XCTAssertEqual(rig.buffer, "回覆")
            backspaces(rig, 2)  // erased
            XCTAssertEqual(rig.buffer, "")
            LanguageModelManager.resetUserOverrideModelForTesting()
        }
        let savedEsc = Preferences.escToCleanInputBuffer
        Preferences.escToCleanInputBuffer = true  // Esc clears the buffer (off: it only cancels the reading)
        defer { Preferences.escToCleanInputBuffer = savedEsc }
        for _ in 0..<2 {
            let rig = Rig(runtime)
            rig.typeReadings(huifu)
            pick(rig, "回覆")
            rig.key("\u{1B}", keyCode: 53, charCode: 27)  // Esc
            XCTAssertEqual(rig.buffer, "")
            LanguageModelManager.resetUserOverrideModelForTesting()
        }
        runtime.learnedPicks.waitForTesting()
        XCTAssertNil(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ"), "nothing was committed")
        XCTAssertEqual(buffer(runtime, huifu), "回復")
        // committed picks do teach
        buffer(runtime, huifu, pick: "回覆")
        buffer(runtime, huifu, pick: "回覆")
        XCTAssertEqual(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "回覆")
    }

    // [HIGH 1] a pick whose node was deleted before the commit teaches nothing
    func testAPickLostToDeletionTeachesNothing() throws {
        let runtime = learningRuntime()
        for _ in 0..<2 {
            let rig = Rig(runtime)
            rig.typeReadings(["ㄊㄚ"] + huifu)
            pick(rig, "回覆")
            backspaces(rig, 2)
            rig.typeReadings(huifu)  // retyped: the plain walk's word, not her pick
            commit(rig)
            LanguageModelManager.resetUserOverrideModelForTesting()
        }
        XCTAssertNil(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ"))
    }

    // [HIGH 1] one committed node teaches once, however often she picked on it
    func testRepeatedPicksOnOneNodeTeachOnce() throws {
        let runtime = learningRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        pick(rig, "回覆")
        pick(rig, "回復")
        pick(rig, "回覆")
        XCTAssertEqual(rig.buffer, "回覆")
        commit(rig)
        LanguageModelManager.resetUserOverrideModelForTesting()
        XCTAssertEqual(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ")?.count, 1)
        XCTAssertNil(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "one buffer is one pick")
    }

    // [HIGH 2] turning the switch off or clearing the store releases the word it set in the buffer on screen
    func testResetAndOffReleaseALiveLearnedPin() throws {
        for release in ["reset", "off"] {
            let runtime = learningRuntime()
            learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
            learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
            let rig = Rig(runtime)
            rig.typeReadings(huifu)
            XCTAssertEqual(rig.buffer, "回覆", release)
            if release == "reset" {
                runtime.learnedPicks.forgetAll()
            } else {
                UserDefaults.standard.set(false, forKey: learnedKey)
            }
            rig.drain()
            XCTAssertEqual(rig.buffer, "回復", "\(release): the node is back to the model's word")
            commit(rig)
            XCTAssertEqual(rig.delegate.committed.last, "回復")
            UserDefaults.standard.removeObject(forKey: learnedKey)
        }
    }

    // [Sol r54] she picks another word and then the learned word back: the node is hers, a release leaves it
    func testHerPickOfTheLearnedWordBackSurvivesResetAndOff() throws {
        for release in ["reset", "off"] {
            let runtime = learningRuntime()
            learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
            learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
            let rig = Rig(runtime)
            rig.typeReadings(huifu)
            XCTAssertEqual(rig.buffer, "回覆", release)
            pick(rig, "回復")
            pick(rig, "回覆")
            XCTAssertEqual(rig.buffer, "回覆")
            if release == "reset" {
                runtime.learnedPicks.forgetAll()
            } else {
                UserDefaults.standard.set(false, forKey: learnedKey)
            }
            rig.drain()
            XCTAssertEqual(rig.buffer, "回覆", "\(release): her pick stays")
            commit(rig)
            XCTAssertEqual(rig.delegate.committed.last, "回覆")
            UserDefaults.standard.removeObject(forKey: learnedKey)
            LanguageModelManager.resetUserOverrideModelForTesting()
        }
    }

    // [Sol r55] text typed before a learned word shifts it; a pick inside it still counts against its key at commit
    func testAPickInsideAShiftedLearnedWordCountsAgainstIt() throws {
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        XCTAssertEqual(rig.buffer, "回覆")
        rig.key("\u{F729}", keyCode: KeyCode.home.rawValue, charCode: 0xF729)
        rig.typeReadings(["ㄊㄚ"])
        rig.key("\u{F72B}", keyCode: KeyCode.end.rawValue, charCode: 0xF72B)
        XCTAssertTrue(rig.buffer.hasSuffix("回覆"), rig.buffer)
        XCTAssertEqual(Array(rig.buffer).count, 3)
        pick(rig, "付")
        XCTAssertTrue(rig.buffer.hasSuffix("付"), rig.buffer)
        commit(rig)
        let committed = try XCTUnwrap(rig.delegate.committed.last)
        XCTAssertNil(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "the word she broke up no longer proposes")
        let picks = try XCTUnwrap(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ"))
        XCTAssertEqual(picks.last?.first as? String, String(Array(committed).suffix(2)), "counted with the text on its span")
    }

    // [Sol r55] her re-pick of the learned word is hers in the correction log too (pick and pick_result)
    func testReselectingTheLearnedWordLogsItAsHers() throws {
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        XCTAssertEqual(rig.buffer, "回覆")
        pick(rig, "回覆")  // the same word, chosen in the window
        commit(rig)
        let e = try events(runtime)
        let result = try XCTUnwrap(e.last { $0["ev"] as? String == "pick_result" }, "\(e.map { $0["ev"] ?? "" })")
        XCTAssertEqual(nodes(result).first?.text, "回覆")
        XCTAssertEqual(nodes(result).first?.src, "user")
        let c = try XCTUnwrap(e.last { $0["ev"] as? String == "commit" })
        XCTAssertEqual(nodes(c).first?.src, "user")
    }

    // [MEDIUM 3] Tab away from a learned word, then commit: the proposal ends
    func testTabAwayFromALearnedWordEndsItAtCommit() throws {
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        let rig = Rig(runtime)
        rig.typeReadings(huifu)
        XCTAssertEqual(rig.buffer, "回覆")
        rig.key(" ", keyCode: KeyCode.tab.rawValue, charCode: 0)
        let shown = rig.buffer
        XCTAssertNotEqual(shown, "回覆")
        XCTAssertEqual(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "回覆", "nothing counts before the commit")
        commit(rig)
        XCTAssertNil(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"))
        XCTAssertEqual(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ")?.last?.first as? String, shown)
    }

    // [MEDIUM 3] a learned word left alone stays learned after the commit
    func testACommittedLearnedWordIsNotCountedAgainstItself() throws {
        let runtime = learningRuntime()
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        learn(runtime.learnedPicks, "ㄏㄨㄟˊ-ㄈㄨˋ", "回覆")
        XCTAssertEqual(buffer(runtime, huifu + ["ㄊㄚ"], pick: "她"), "回覆他")
        XCTAssertEqual(runtime.learnedPicks.proposal(forReading: "ㄏㄨㄟˊ-ㄈㄨˋ"), "回覆")
        XCTAssertEqual(runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ")?.count, 2)
    }
}

// MARK: - Sol r54: every commit path, through the input controller

final class V34rCommitPathTests: V34rKeyHandlerCase {
    /// The real input controller, 回覆 picked on ㄏㄨㄟˊ-ㄈㄨˋ (the window is skipped: fixNode, as the window calls it).
    func pickedSession(_ runtime: SlothERuntime) -> SlothEControllerSession {
        let s = SlothEControllerSession(runtime: runtime, mouse: FakeMouse())
        s.kh.inputMode = .bopomofo
        s.type(SlothEAsyncTests.keys(for: huifu))
        XCTAssertEqual(s.buffer, "回復")
        s.kh.fixNode(reading: "ㄏㄨㄟˊ-ㄈㄨˋ", value: "回覆", originalCursorIndex: huifu.count, useMoveCursorAfterSelectionSetting: false)
        s.controller.handle(state: s.kh.buildInputtingState(), client: s.client)
        XCTAssertEqual(s.buffer, "回覆")
        return s
    }

    func counted(_ runtime: SlothERuntime, line: UInt = #line) -> Int {
        runtime.learnedPicks.waitForTesting()
        LanguageModelManager.resetUserOverrideModelForTesting()
        return runtime.learnedPicks.picksForReading(forTesting: "ㄏㄨㄟˊ-ㄈㄨˋ")?.count ?? 0
    }

    func testShiftSpaceCommitsAndCounts() throws {
        let runtime = learningRuntime()
        let s = pickedSession(runtime)
        s.key(" ", flags: [.shift], keyCode: 49)
        XCTAssertEqual(s.client.imeInserted.first, "回覆", "\(s.client.imeInserted)")
        XCTAssertEqual(counted(runtime), 1)
    }

    func testSpaceWithoutCandidateSelectionCommitsAndCounts() throws {
        let saved = Preferences.chooseCandidateUsingSpace
        Preferences.chooseCandidateUsingSpace = false
        defer { Preferences.chooseCandidateUsingSpace = saved }
        let runtime = learningRuntime()
        let s = pickedSession(runtime)
        s.key(" ", keyCode: 49)
        XCTAssertEqual(s.client.imeInserted.first, "回覆", "\(s.client.imeInserted)")
        XCTAssertEqual(counted(runtime), 1)
    }

    func testDeactivateWithAnUnfinishedSyllableCounts() throws {
        let runtime = learningRuntime()
        let s = pickedSession(runtime)
        s.type("w")  // ㄊ, not finished
        XCTAssertEqual(s.buffer, "回覆ㄊ")
        s.controller.deactivateServer(s.client)
        XCTAssertEqual(s.client.imeInserted.last, "回覆ㄊ")
        XCTAssertEqual(counted(runtime), 1, "the unfinished syllable does not hide the pick")
    }

    func testModeSwitchWithAnUnfinishedSyllableCounts() throws {
        let runtime = learningRuntime()
        let s = pickedSession(runtime)
        s.type("w")
        s.controller.setValue(InputMode.plainBopomofo.rawValue, forTag: 0, client: s.client)
        defer { s.controller.setValue(InputMode.bopomofo.rawValue, forTag: 0, client: s.client) }
        XCTAssertEqual(s.client.imeInserted.last, "回覆ㄊ")
        XCTAssertEqual(counted(runtime), 1)
    }

    func testAnUnfinishedSyllableInsideTheBufferDoesNotHideThePicksAroundIt() throws {
        // 他 回覆: the cursor moved back between them, ㄊ left unfinished there, then deactivate
        let runtime = learningRuntime()
        let s = SlothEControllerSession(runtime: runtime, mouse: FakeMouse())
        s.kh.inputMode = .bopomofo
        s.type(SlothEAsyncTests.keys(for: ["ㄊㄚ"] + huifu))
        s.kh.fixNode(reading: "ㄏㄨㄟˊ-ㄈㄨˋ", value: "回覆", originalCursorIndex: 3, useMoveCursorAfterSelectionSetting: false)
        s.controller.handle(state: s.kh.buildInputtingState(), client: s.client)
        XCTAssertTrue(s.buffer.hasSuffix("回覆"), s.buffer)
        s.key("\u{F702}", keyCode: 123)  // Left
        s.key("\u{F702}", keyCode: 123)
        s.type("w")
        let shown = s.buffer
        XCTAssertTrue(shown.contains("ㄊ回覆"), shown)
        s.controller.deactivateServer(s.client)
        XCTAssertEqual(s.client.imeInserted.last, shown)
        XCTAssertEqual(counted(runtime), 1)
    }

    func testEscThenDeactivateCountsNothing() throws {
        let saved = Preferences.escToCleanInputBuffer
        Preferences.escToCleanInputBuffer = true  // Esc clears the buffer (off: it only cancels the reading)
        defer { Preferences.escToCleanInputBuffer = saved }
        let runtime = learningRuntime()
        let s = pickedSession(runtime)
        s.key("\u{1B}", keyCode: 53)
        XCTAssertEqual(s.buffer, "")
        s.controller.deactivateServer(s.client)
        XCTAssertTrue(s.client.imeInserted.isEmpty, "\(s.client.imeInserted)")
        XCTAssertEqual(counted(runtime), 0)
    }

    func testCtrlEnterOutputOfOtherTextCountsNothing() throws {
        // Ctrl-Enter commits the readings (or Braille, pinyin) instead of the words: no pick counts
        let saved = Preferences.controlEnterOutput
        Preferences.controlEnterOutput = .bpmfReading
        defer { Preferences.controlEnterOutput = saved }
        let runtime = learningRuntime()
        let s = pickedSession(runtime)
        s.key("\r", flags: [.control], keyCode: 36)
        XCTAssertEqual(s.client.imeInserted.count, 1, "\(s.client.imeInserted)")
        XCTAssertFalse(s.client.imeInserted.contains("回覆"), "\(s.client.imeInserted)")
        XCTAssertEqual(counted(runtime), 0)
    }
}

// MARK: - The real models

final class V34rModelTests: V34rKeyHandlerCase {
    override var legacyDecoderGate: Bool { false }

    override func setUpWithError() throws {
        try super.setUpWithError()
        UserDefaults.standard.removeObject(forKey: "SlothEPauseGateEnabled")
    }

    /// The buffer for `readings` typed into a fresh runtime, with nothing remembered or with `remembered` taught twice
    /// (as two committed picks would). The store is emptied before and after, so the cases do not share a file.
    private func typed(_ readings: [String], remembering remembered: (String, String)?) -> String {
        let runtime = makeRuntime(logPath: latencyLog)
        runtime.learnedPicks.forgetAll()
        runtime.learnedPicks.waitForTesting()
        if let (reading, value) = remembered {
            learn(runtime.learnedPicks, reading, value)
            learn(runtime.learnedPicks, reading, value)
            XCTAssertEqual(runtime.learnedPicks.proposal(forReading: reading), value)
        }
        let rig = Rig(runtime)
        rig.typeReadings(readings)
        rig.drain()
        let text = rig.buffer
        runtime.learnedPicks.forgetAll()
        runtime.learnedPicks.waitForTesting()
        return text
    }

    // A remembered pick applies to a walk node with exactly its span (the node-aligned rule the replay validated,
    // reports/v34r-learning-design.md §4). 這是我的書: ㄕㄨ is the last syllable and its own walk node when it is
    // typed; with ㄕㄨ -> 舒 remembered that node is fixed like an override, the decoder makes no request for it, and
    // the buffer keeps 舒. (The sentences here are made up; none of their 4-char windows is in her log.)
    func testARememberedOneSyllablePickAppliesWhereItIsItsOwnWalkNode() throws {
        let readings = ["ㄓㄜˋ", "ㄕˋ", "ㄨㄛˇ", "ㄉㄜ˙", "ㄕㄨ"]
        let plain = typed(readings, remembering: nil)
        NSLog("V34R_MODEL nothing remembered: %@", plain)
        XCTAssertEqual(plain, "這是我的書")
        let text = typed(readings, remembering: ("ㄕㄨ", "舒"))
        NSLog("V34R_MODEL with ㄕㄨ -> 舒 remembered: %@", text)
        XCTAssertEqual(text, "這是我的舒")
    }

    // The documented limit of that rule: a remembered one-syllable pick is not applied where the walk only ever
    // has that syllable inside a longer word. 我們在討論經濟: ㄐㄧˋ is inside 經濟 at every keystroke, so ㄐㄧˋ -> 記
    // changes nothing. (In 這個月的帳單已經寄出了 it depends on the walk at each keystroke, §27.4.)
    func testARememberedOneSyllablePickInsideALongerWalkWordIsNotApplied() throws {
        let readings = ["ㄨㄛˇ", "ㄇㄣ˙", "ㄗㄞˋ", "ㄊㄠˇ", "ㄌㄨㄣˋ", "ㄐㄧㄥ", "ㄐㄧˋ"]
        XCTAssertEqual(typed(readings, remembering: nil), "我們在討論經濟")
        let text = typed(readings, remembering: ("ㄐㄧˋ", "記"))
        NSLog("V34R_MODEL with ㄐㄧˋ -> 記 remembered, inside 經濟: %@", text)
        XCTAssertEqual(text, "我們在討論經濟")
    }
}

// MARK: - v3.4s auto-learned phrases

private let chungchih = "ㄔㄨㄥˊ-ㄓˋ"  // 重置 is not in data.txt (only 重製 and longer words)
private let promotedToday = "# 自動加入 2027-01-15\n重置 ㄔㄨㄥˊ-ㄓˋ\n"  // the store tests' clock: 2027-01-15

private func contents(_ path: String) -> String? { try? String(contentsOfFile: path, encoding: .utf8) }
private func posixMode(_ path: String) -> Int? {
    ((try? FileManager.default.attributesOfItem(atPath: path))?[.posixPermissions] as? NSNumber)?.intValue
}

final class V34sPhraseStoreTests: XCTestCase {
    var dir = ""
    var defaults = SwitchDefaults(suiteName: nil)!
    var now = Date(timeIntervalSince1970: 1_800_000_000)

    override func setUpWithError() throws {
        dir = (NSTemporaryDirectory() as NSString).appendingPathComponent("v34s-" + UUID().uuidString)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defaults = SwitchDefaults(suiteName: nil)!
        now = Date(timeIntervalSince1970: 1_800_000_000)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(atPath: dir)
    }

    var path: String { (dir as NSString).appendingPathComponent("learned-phrases.json") }
    /// The permanent file, in her user phrase folder next to data.txt.
    var learnedFile: String { (dir as NSString).appendingPathComponent("learned-phrases.txt") }
    var userFile: String { (dir as NSString).appendingPathComponent("data.txt") }

    func store() -> SlothELearnedPhrases {
        let s = SlothELearnedPhrases(path: path, defaults: defaults)
        s.clockForTesting = { [unowned self] in self.now }
        s.permanentPhrasesPath = learnedFile
        s.waitForTesting()
        return s
    }

    func fix(_ s: SlothELearnedPhrases, _ r: String = chungchih, _ w: String = "重置") { s.noteFix(withReading: r, word: w); s.waitForTesting() }
    func use(_ s: SlothELearnedPhrases, _ r: String = chungchih, _ w: String = "重置") { s.noteUse(withReading: r, word: w); s.waitForTesting() }
    /// Temporary with two uses: the next use promotes it.
    func almostPermanent(_ s: SlothELearnedPhrases) { fix(s); fix(s); use(s); use(s) }

    func testTwoFixesWithin30DaysMakeATemporaryPhrase() {
        let s = store()
        fix(s)
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"), "one fix teaches nothing yet")
        now = now.addingTimeInterval(29 * day)
        fix(s)
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"))
        XCTAssertEqual(s.temporaryPhrases().first, [chungchih, "重置"])
        // two fixes more than 30 days apart do not
        fix(s, "ㄐㄧㄚˇ-ㄧˇ", "甲乙")
        now = now.addingTimeInterval(31 * day)
        fix(s, "ㄐㄧㄚˇ-ㄧˇ", "甲乙")
        XCTAssertFalse(s.isTemporaryReading("ㄐㄧㄚˇ-ㄧˇ", word: "甲乙"))
    }

    // Sol r61 #1: the promotion goes to learned-phrases.txt (created 0600 when missing); her data.txt is never written.
    func testThreeUsesPromoteItIntoTheLearnedFileNeverHerDataFile() throws {
        try "她的詞 ㄊㄚ-ㄉㄜ˙-ㄘˊ".write(toFile: userFile, atomically: true, encoding: .utf8)
        let s = store()
        let promoted = expectation(forNotification: .SlothELearnedPhrasesDidPromote, object: s)
        almostPermanent(s)
        XCTAssertNotNil(s.entry(forTestingReading: chungchih, word: "重置"), "still temporary after 2 uses")
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile))
        use(s)
        wait(for: [promoted], timeout: 5)
        XCTAssertEqual(contents(learnedFile), promotedToday)
        XCTAssertEqual(posixMode(learnedFile), 0o600, "a new file is private")
        XCTAssertEqual(contents(userFile), "她的詞 ㄊㄚ-ㄉㄜ˙-ㄘˊ", "her data.txt is untouched")
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile + ".tmp"))
        XCTAssertNil(s.entry(forTestingReading: chungchih, word: "重置"), "permanent: it left the temporary list")
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"))
    }

    // Sol r61 #1: one date line per date; her lines (a last line without its newline, her comments, her order) are kept
    // byte for byte, and so is the file's mode.
    func testOneDateLinePerDateAndHerLinesKeptByteForByte() throws {
        let hers = "# 我的註解\n甲乙 ㄐㄧㄚˇ-ㄧˇ\n# 自動加入 2027-01-15\n設定 ㄕㄜˋ-ㄉㄧㄥˋ\n\n# 自動加入 2027-01-10\n舊詞 ㄐㄧㄡˋ-ㄘˊ"
        try hers.write(toFile: learnedFile, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: learnedFile)
        let s = store()
        almostPermanent(s)
        use(s)
        let first = "# 我的註解\n甲乙 ㄐㄧㄚˇ-ㄧˇ\n# 自動加入 2027-01-15\n設定 ㄕㄜˋ-ㄉㄧㄥˋ\n重置 ㄔㄨㄥˊ-ㄓˋ\n\n# 自動加入 2027-01-10\n舊詞 ㄐㄧㄡˋ-ㄘˊ\n"
        XCTAssertEqual(contents(learnedFile), first, "under today's line, after its last phrase")
        XCTAssertEqual(posixMode(learnedFile), 0o644, "her file keeps its mode")
        now = now.addingTimeInterval(2 * day)
        almostPermanent(s)  // not temporary any more: learned again, then used three times
        use(s)
        XCTAssertNil(s.entry(forTestingReading: chungchih, word: "重置"), "already in the file: not added twice")
        XCTAssertEqual(contents(learnedFile), first)
        let ling = "ㄌㄧㄥˋ-ㄘˊ"
        fix(s, ling, "另詞"); fix(s, ling, "另詞"); use(s, ling, "另詞"); use(s, ling, "另詞"); use(s, ling, "另詞")
        XCTAssertEqual(contents(learnedFile), first + "# 自動加入 2027-01-17\n另詞 ㄌㄧㄥˋ-ㄘˊ\n", "a new date gets its own line")
    }

    // Sol r61 #1: a line she deletes is gone; only learning the word from scratch (two fixes, three uses) adds it again.
    func testALineSheDeletesIsNotAddedBack() throws {
        let s = store()
        almostPermanent(s)
        use(s)
        XCTAssertEqual(contents(learnedFile), promotedToday)
        try "# 自動加入 2027-01-15\n".write(toFile: learnedFile, atomically: true, encoding: .utf8)  // her editor
        use(s); use(s); use(s)
        XCTAssertEqual(contents(learnedFile), "# 自動加入 2027-01-15\n", "uses of a word that is not temporary add nothing")
        fix(s)
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"), "one fix after her deletion: not yet")
        fix(s)
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"), "learned again from scratch")
        use(s); use(s)
        XCTAssertEqual(contents(learnedFile), "# 自動加入 2027-01-15\n")
        use(s)
        XCTAssertEqual(contents(learnedFile), promotedToday, "the third use of the new temporary phrase adds it again")
    }

    // Sol r61 #2: a write that fails part way leaves her file as it was (the temporary file is removed) and the phrase
    // temporary; the next use writes it.
    func testAFailedWriteLeavesTheFileAsItWasAndThePhraseTemporary() throws {
        let hers = "甲乙 ㄐㄧㄚˇ-ㄧˇ\n"
        try hers.write(toFile: learnedFile, atomically: true, encoding: .utf8)
        let s = store()
        s.permanentWriteLimitForTesting = 10  // inside a char of her line
        almostPermanent(s)
        use(s)
        XCTAssertEqual(contents(learnedFile), hers)
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile + ".tmp"))
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"), "not promoted: it stays temporary")
        s.permanentWriteLimitForTesting = -1
        use(s)
        XCTAssertEqual(contents(learnedFile), hers + promotedToday)
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"))
    }

    // Sol r61 #2: her editor saves between the read and the rename: her save is read again and kept.
    func testHerSaveDuringTheWriteIsKept() throws {
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n".write(toFile: learnedFile, atomically: true, encoding: .utf8)
        let s = store()
        almostPermanent(s)
        var tries = 0
        let file = learnedFile
        s.beforePermanentRenameHookForTesting = {
            tries += 1
            if tries == 1 {
                try? "甲乙 ㄐㄧㄚˇ-ㄧˇ\n她剛加的 ㄊㄚ-ㄍㄤ-ㄐㄧㄚ-ㄉㄜ˙\n".write(toFile: file, atomically: true, encoding: .utf8)
            }
        }
        use(s)
        XCTAssertEqual(tries, 2, "read and tried once more")
        XCTAssertEqual(contents(learnedFile), "甲乙 ㄐㄧㄚˇ-ㄧˇ\n她剛加的 ㄊㄚ-ㄍㄤ-ㄐㄧㄚ-ㄉㄜ˙\n" + promotedToday)
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"))
        // a file she creates while there was none is read again too
        try FileManager.default.removeItem(atPath: learnedFile)
        tries = 0
        s.beforePermanentRenameHookForTesting = {
            tries += 1
            if tries == 1 { try? "她的 ㄊㄚ-ㄉㄜ˙\n".write(toFile: file, atomically: true, encoding: .utf8) }
        }
        let ling = "ㄌㄧㄥˋ-ㄘˊ"
        fix(s, ling, "另詞"); fix(s, ling, "另詞"); use(s, ling, "另詞"); use(s, ling, "另詞"); use(s, ling, "另詞")
        XCTAssertEqual(contents(learnedFile), "她的 ㄊㄚ-ㄉㄜ˙\n# 自動加入 2027-01-15\n另詞 ㄌㄧㄥˋ-ㄘˊ\n")
    }

    // Sol r61 #2: changed again during the second try: it gives up, her file is hers, and the phrase stays temporary.
    func testTwoSavesDuringTheWriteGiveUpAndItStaysTemporary() throws {
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n".write(toFile: learnedFile, atomically: true, encoding: .utf8)
        let s = store()
        almostPermanent(s)
        var tries = 0
        let file = learnedFile
        s.beforePermanentRenameHookForTesting = {
            tries += 1
            try? ("甲乙 ㄐㄧㄚˇ-ㄧˇ\n" + String(repeating: "#\n", count: tries)).write(toFile: file, atomically: true, encoding: .utf8)
        }
        use(s)
        XCTAssertEqual(tries, 2)
        XCTAssertEqual(contents(learnedFile), "甲乙 ㄐㄧㄚˇ-ㄧˇ\n#\n#\n", "her last save")
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile + ".tmp"))
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"))
    }

    // Sol r61 #3: the switch is read again right before the rename: off meanwhile = nothing written.
    func testSwitchingOffDuringThePromotionWritesNothing() throws {
        let s = store()
        almostPermanent(s)
        let switches = defaults
        s.beforePermanentRenameHookForTesting = { switches.set(false, forKey: SlothELearnedPhrasesEnabledDefaultsKey) }
        use(s)
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile), "off: not written")
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile + ".tmp"))
        s.beforePermanentRenameHookForTesting = nil
        defaults.set(true, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"), "kept temporary")
    }

    // Sol r62 #2: off and forget take the lock the last checks and the rename hold: one that comes while the rename is
    // under way waits for it, so nothing reaches the file after it returns (forget before the checks: nothing written).
    func testOffAndForgetWaitForARenameUnderWay() throws {
        for action in ["off", "forget"] {
            try? FileManager.default.removeItem(atPath: learnedFile)
            defaults.set(true, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
            let s = store()
            almostPermanent(s)
            let switches = defaults
            let file = learnedFile
            let returned = DispatchSemaphore(value: 0)
            let flags = NSLock()
            var returnedDuringRename = false
            var fileWasThereWhenItReturned = false
            s.permanentRenameLockedHookForTesting = {
                DispatchQueue.global().async {
                    if action == "off" {
                        switches.set(false, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
                    } else {
                        s.forgetAll()
                    }
                    flags.lock()
                    fileWasThereWhenItReturned = FileManager.default.fileExists(atPath: file)
                    flags.unlock()
                    returned.signal()
                }
                if returned.wait(timeout: .now() + 0.5) == .success {
                    flags.lock()
                    returnedDuringRename = true
                    flags.unlock()
                    returned.signal()
                }
            }
            use(s)
            s.permanentRenameLockedHookForTesting = nil
            XCTAssertEqual(returned.wait(timeout: .now() + 10), .success, action)
            flags.lock()
            XCTAssertFalse(returnedDuringRename, "\(action) did not return between the checks and the rename")
            XCTAssertTrue(fileWasThereWhenItReturned, "\(action): the rename it waited for was done when it returned")
            flags.unlock()
            XCTAssertEqual(contents(learnedFile), promotedToday, action)
        }
        // forget right before the checks: nothing is written
        try FileManager.default.removeItem(atPath: learnedFile)
        defaults.set(true, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        let s = store()
        almostPermanent(s)
        s.beforePermanentRenameHookForTesting = { [unowned s] in s.forgetAll() }
        use(s)
        s.beforePermanentRenameHookForTesting = nil
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile))
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile + ".tmp"))
    }

    func testPromotionNeverWritesThroughALinkNorCreatesAFolder() throws {
        let victim = (dir as NSString).appendingPathComponent("victim.txt")
        try "keep".write(toFile: victim, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(atPath: learnedFile, withDestinationPath: victim)
        let s = store()
        almostPermanent(s)
        use(s)
        XCTAssertEqual(contents(victim), "keep")
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"), "not promoted: it stays temporary")
        let missing = (dir as NSString).appendingPathComponent("missing/learned-phrases.txt")
        s.permanentPhrasesPath = missing
        use(s)
        XCTAssertFalse(FileManager.default.fileExists(atPath: (missing as NSString).deletingLastPathComponent))
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"))
    }

    func testForgetClearsTemporaryPhrasesNotTheLearnedFile() throws {
        try promotedToday.write(toFile: learnedFile, atomically: true, encoding: .utf8)
        let s = store()
        fix(s, "ㄐㄧㄚˇ-ㄧˇ", "甲乙"); fix(s, "ㄐㄧㄚˇ-ㄧˇ", "甲乙")
        s.flush()
        XCTAssertTrue(FileManager.default.fileExists(atPath: path))
        s.forgetAll()
        XCTAssertFalse(s.isTemporaryReading("ㄐㄧㄚˇ-ㄧˇ", word: "甲乙"), "at once")
        s.waitForTesting()
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        XCTAssertEqual(contents(learnedFile), promotedToday)
    }

    func testKeptAcrossANewStoreAndOffMeansNothing() throws {
        let s = store()
        fix(s); fix(s)
        s.flush()
        XCTAssertEqual(posixMode(path), 0o600)
        XCTAssertTrue(store().isTemporaryReading(chungchih, word: "重置"), "read back by a new store")
        defaults.set(false, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"))
        XCTAssertTrue(s.temporaryPhrases().isEmpty)
        XCTAssertTrue(s.protectsUserPhrases, "the protection of her own phrases has its own switch")
        defaults.set(false, forKey: SlothEUserPhrasesProtectedDefaultsKey)
        XCTAssertFalse(s.protectsUserPhrases)
    }

    // Sol r61 #6: no change is needed for an expired phrase to go: lookups check the time, the version changes (the
    // language model drops it), and the list is pruned afterwards.
    func testAnExpiredPhraseIsGoneWithoutAnyChange() {
        let s = store()
        fix(s); fix(s)
        now = now.addingTimeInterval(20 * day)
        use(s)
        let before = s.version
        now = now.addingTimeInterval(29 * day)
        XCTAssertTrue(s.isTemporaryReading(chungchih, word: "重置"), "29 days after the last use")
        XCTAssertEqual(s.version, before)
        now = now.addingTimeInterval(2 * day)
        XCTAssertFalse(s.isTemporaryReading(chungchih, word: "重置"), "31 days after the last use, nothing else happened")
        XCTAssertTrue(s.temporaryPhrases().isEmpty)
        XCTAssertNotEqual(s.version, before)
        s.waitForTesting()
        XCTAssertNil(s.entry(forTestingReading: chungchih, word: "重置"), "pruned on the queue")
    }

    // Sol r61 #5: temporaryPhrases holds the snapshot it reads; one replaced meanwhile is not freed under it.
    func testTemporaryPhrasesHoldsTheSnapshotItReads() {
        let s = store()
        fix(s); fix(s)
        s.snapshotTakenHookForTesting = { [unowned s] in s.forgetAll() }  // replaces the snapshot mid-read
        XCTAssertEqual(s.temporaryPhrases(), [[chungchih, "重置"]], "the snapshot it took")
        s.snapshotTakenHookForTesting = nil
        XCTAssertTrue(s.temporaryPhrases().isEmpty)
        DispatchQueue.concurrentPerform(iterations: 4) { i in
            for _ in 0..<300 {
                if i == 0 {
                    s.noteFix(withReading: chungchih, word: "重置")
                    s.noteFix(withReading: chungchih, word: "重置")
                    s.forgetAll()
                } else {
                    _ = s.temporaryPhrases()
                }
            }
        }
        s.waitForTesting()
    }

    // Sol r61 #7: turning a switch off and forgetting post a release for the key handlers.
    func testOffAndForgetPostARelease() {
        let s = store()
        func released(temporary: Bool, userPhrases: Bool) -> XCTestExpectation {
            expectation(forNotification: .SlothELearnedPhrasesDidRelease, object: s) { note in
                note.userInfo?[SlothELearnedPhrasesReleaseTemporaryKey] as? Bool == temporary
                    && note.userInfo?[SlothELearnedPhrasesReleaseUserPhrasesKey] as? Bool == userPhrases
            }
        }
        var e = released(temporary: true, userPhrases: false)
        defaults.set(false, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        wait(for: [e], timeout: 2)
        e = released(temporary: false, userPhrases: true)
        defaults.set(false, forKey: SlothEUserPhrasesProtectedDefaultsKey)
        wait(for: [e], timeout: 2)
        defaults.set(true, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        e = released(temporary: true, userPhrases: false)
        s.forgetAll()
        wait(for: [e], timeout: 2)
    }
}

/// The stock walk (no models). 重製 is the plain walk's word for ㄔㄨㄥˊ-ㄓˋ; 重置 is not in the lexicon.
final class V34sPhraseKeyHandlerTests: V34rKeyHandlerCase {
    let reading = ["ㄔㄨㄥˊ", "ㄓˋ"]
    var learnedFile = ""

    override func setUpWithError() throws {
        try super.setUpWithError()
        UserDefaults.standard.set(false, forKey: "SlothELearnedPicksEnabled")  // the phrases alone
        UserDefaults.standard.removeObject(forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        UserDefaults.standard.removeObject(forKey: SlothEUserPhrasesProtectedDefaultsKey)
        learnedFile = (dir as NSString).appendingPathComponent("learned-phrases.txt")
    }

    override func tearDownWithError() throws {
        UserDefaults.standard.removeObject(forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        UserDefaults.standard.removeObject(forKey: SlothEUserPhrasesProtectedDefaultsKey)
        // the test host's own file (its dev user phrase folder), as at launch
        LanguageModelManager.loadLearnedPhrases(forTesting: LanguageModelManager.learnedPhrasesDataPathMcBopomofo)
        try super.tearDownWithError()
    }

    func phraseRuntime() -> SlothERuntime {
        let runtime = learningRuntime()
        runtime.learnedPhrases.waitForTesting()
        runtime.learnedPhrases.permanentPhrasesPath = learnedFile
        return runtime
    }

    /// Types 重製, picks 置 on its second syllable, commits; returns what was committed.
    @discardableResult
    func fixedBuffer(_ runtime: SlothERuntime) -> String? {
        let rig = Rig(runtime)
        rig.typeReadings(reading)
        XCTAssertEqual(rig.buffer, "重製")
        pick(rig, "置")
        commit(rig)
        runtime.learnedPhrases.waitForTesting()
        LanguageModelManager.resetUserOverrideModelForTesting()
        return rig.delegate.committed.last
    }

    func plainBuffer(_ runtime: SlothERuntime, change: String? = nil) -> (shown: String, pinned: [String]) {
        let rig = Rig(runtime)
        rig.typeReadings(reading)
        let shown = rig.buffer
        let pinned = rig.handler.phrasePinnedForTesting
        if let change = change {
            pick(rig, change)
        }
        commit(rig)
        runtime.learnedPhrases.waitForTesting()
        LanguageModelManager.resetUserOverrideModelForTesting()
        return (shown, pinned)
    }

    func uses(_ runtime: SlothERuntime) -> NSNumber? { runtime.learnedPhrases.entry(forTestingReading: chungchih, word: "重置")?[2] }

    func testTwoFixesLearnTheWordAndItShowsAndIsPinned() throws {
        let runtime = phraseRuntime()
        XCTAssertEqual(fixedBuffer(runtime), "重置")
        XCTAssertEqual(runtime.learnedPhrases.entry(forTestingReading: chungchih, word: "重置")?.first, 1)
        XCTAssertEqual(plainBuffer(runtime).shown, "重製", "one fix teaches nothing")
        fixedBuffer(runtime)
        XCTAssertTrue(runtime.learnedPhrases.isTemporaryReading(chungchih, word: "重置"))
        let next = plainBuffer(runtime)
        XCTAssertEqual(next.shown, "重置", "a temporary phrase is a user phrase")
        XCTAssertEqual(next.pinned, ["重置"], "and its node is fixed: the decoder gate makes no request for it")
        XCTAssertEqual(uses(runtime), 1, "a kept commit is a use")
    }

    // Sol r61 #1: three uses write learned-phrases.txt; loaded as her user phrases it shows the word and keeps it from
    // the decoder gate.
    func testThreeUsesPromoteIntoTheLearnedFileWhichIsAUserPhraseFile() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        let promoted = expectation(forNotification: .SlothELearnedPhrasesDidPromote, object: runtime.learnedPhrases)
        for _ in 0..<3 {
            XCTAssertEqual(plainBuffer(runtime).shown, "重置")
        }
        wait(for: [promoted], timeout: 5)
        let text = try XCTUnwrap(contents(learnedFile))
        XCTAssertTrue(text.hasPrefix("# 自動加入 ") && text.hasSuffix("\n重置 ㄔㄨㄥˊ-ㄓˋ\n"), text)
        XCTAssertFalse(runtime.learnedPhrases.isTemporaryReading(chungchih, word: "重置"))
        LanguageModelManager.loadLearnedPhrases(forTesting: learnedFile)  // what the reload does with her folder's file
        let rig = Rig(runtime)
        rig.typeReadings(reading)
        XCTAssertEqual(rig.buffer, "重置", "a permanent phrase is a user phrase")
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, ["重置"], "and protected like her own")
    }

    // Sol r61 #4: a phrase counts once per committed buffer, however often it is in it.
    func testAPhraseCountsOncePerBuffer() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        let rig = Rig(runtime)
        rig.typeReadings(reading + reading + reading)
        XCTAssertEqual(rig.buffer, "重置重置重置")
        XCTAssertEqual(rig.handler.phrasePinnedForTesting, ["重置", "重置", "重置"])
        commit(rig)
        runtime.learnedPhrases.waitForTesting()
        XCTAssertEqual(uses(runtime), 1, "three in one buffer are one use")
        XCTAssertTrue(runtime.learnedPhrases.isTemporaryReading(chungchih, word: "重置"), "not promoted")
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile))
    }

    // Sol r61 #4: a buffer that keeps it once and changes it once is a change, even as what would be the third use.
    func testABufferThatKeepsAndChangesItIsAChange() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        plainBuffer(runtime)
        plainBuffer(runtime)
        XCTAssertEqual(uses(runtime), 2)
        let rig = Rig(runtime)
        rig.typeReadings(reading + reading)
        XCTAssertEqual(rig.buffer, "重置重置")
        pick(rig, "重製")  // the window at the end: the second one
        XCTAssertEqual(rig.buffer, "重置重製")
        commit(rig)
        runtime.learnedPhrases.waitForTesting()
        XCTAssertFalse(runtime.learnedPhrases.isTemporaryReading(chungchih, word: "重置"), "changed: dropped")
        XCTAssertFalse(FileManager.default.fileExists(atPath: learnedFile), "never promoted")
    }

    func testChangingATemporaryPhraseAwayDropsIt() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        XCTAssertEqual(plainBuffer(runtime, change: "重製").shown, "重置")
        XCTAssertFalse(runtime.learnedPhrases.isTemporaryReading(chungchih, word: "重置"), "changed away at commit: dropped")
        XCTAssertEqual(plainBuffer(runtime).shown, "重製")
    }

    // Sol r61 #6: 30 days after its last use, with nothing else learned, it is neither shown nor fixed.
    func testAnExpiredPhraseIsNeitherShownNorFixed() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        let later = Date().addingTimeInterval(31 * day)
        runtime.learnedPhrases.clockForTesting = { later }
        let next = plainBuffer(runtime)
        XCTAssertEqual(next.shown, "重製")
        XCTAssertEqual(next.pinned, [])
    }

    // Sol r62 #3: a phrase that expires while the buffer is open loses its fixed node at the next syllable.
    func testAnExpiredPhraseIsReleasedInTheOpenBufferAtTheNextSyllable() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        let rig = Rig(runtime)
        rig.typeReadings(reading)
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, ["重置"])
        let later = Date().addingTimeInterval(31 * day)
        runtime.learnedPhrases.clockForTesting = { later }
        rig.typeReadings(["ㄧˊ"])
        XCTAssertFalse(rig.handler.walkOverriddenForTesting.contains("重置"), "\(rig.handler.walkOverriddenForTesting)")
        XCTAssertEqual(rig.handler.phrasePinnedForTesting, [])
    }

    // Sol r61 #7: switching off, forgetting, and switching the protection of her own phrases off release the nodes fixed
    // for them in the buffer on screen.
    func testOffForgetAndProtectionOffReleaseTheLivePins() throws {
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)

        var rig = Rig(runtime)
        rig.typeReadings(reading)
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, ["重置"])
        UserDefaults.standard.set(false, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, [], "switched off: released")
        XCTAssertEqual(rig.handler.phrasePinnedForTesting, [])
        UserDefaults.standard.removeObject(forKey: SlothELearnedPhrasesEnabledDefaultsKey)

        rig = Rig(runtime)
        rig.typeReadings(reading)
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, ["重置"], "still temporary: off keeps the list")
        runtime.learnedPhrases.forgetAll()
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, [], "forgotten: released")

        try "重置 ㄔㄨㄥˊ-ㄓˋ\n".write(toFile: learnedFile, atomically: true, encoding: .utf8)
        LanguageModelManager.loadLearnedPhrases(forTesting: learnedFile)
        rig = Rig(runtime)
        rig.typeReadings(reading)
        XCTAssertEqual(rig.buffer, "重置")
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, ["重置"], "her own phrase is protected")
        UserDefaults.standard.set(false, forKey: SlothEUserPhrasesProtectedDefaultsKey)
        XCTAssertEqual(rig.handler.walkOverriddenForTesting, [], "protection off: released")
    }

    func testAnErasedBufferTeachesNothing() throws {
        let runtime = phraseRuntime()
        for _ in 0..<2 {
            let rig = Rig(runtime)
            rig.typeReadings(reading)
            pick(rig, "置")
            backspace(rig); backspace(rig)
            XCTAssertEqual(rig.buffer, "")
            LanguageModelManager.resetUserOverrideModelForTesting()
        }
        runtime.learnedPhrases.waitForTesting()
        XCTAssertNil(runtime.learnedPhrases.entry(forTestingReading: chungchih, word: "重置"))
    }

    func testAPickAfterAnInBufferRetypeIsAFix() throws {
        // 重製: backspace the 製, retype ㄓˋ and pick 置 ... the retype alone shows 製 again, so the window pick is
        // what makes it 置; this checks a fix found through the delete record (the char at that position changed)
        let runtime = phraseRuntime()
        let rig = Rig(runtime)
        rig.typeReadings(reading)
        backspace(rig)
        rig.typeReadings(["ㄓˋ"])
        pick(rig, "置")
        commit(rig)
        runtime.learnedPhrases.waitForTesting()
        XCTAssertEqual(runtime.learnedPhrases.entry(forTestingReading: chungchih, word: "重置")?.first, 1)
    }

    func testOffLearnsNothing() throws {
        UserDefaults.standard.set(false, forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        let runtime = phraseRuntime()
        fixedBuffer(runtime)
        fixedBuffer(runtime)
        XCTAssertNil(runtime.learnedPhrases.entry(forTestingReading: chungchih, word: "重置"))
        XCTAssertEqual(plainBuffer(runtime).shown, "重製")
    }
}

/// Sol r61 #1: 「編輯自動加入的詞」 opens learned-phrases.txt in her user phrase folder (next to data.txt). The folder is a
/// temporary custom location here, so the test host's own folder is not touched.
final class V34sPhraseFileTests: V33OptionsTestCase {
    func testTheEditorItemOpensLearnedPhrasesNextToDataTxt() throws {
        let folder = (NSTemporaryDirectory() as NSString).appendingPathComponent("v34s-folder-" + UUID().uuidString)
        let useKey = "UseCustomUserPhraseLocation", locationKey = "CustomUserPhraseLocation"  // Preferences.swift
        let savedUse = UserDefaults.standard.object(forKey: useKey)
        let savedLocation = UserDefaults.standard.object(forKey: locationKey)
        var opened: [String] = []
        AppDelegate.userFileOpenerForTesting = { opened.append($0.path) }
        defer {
            AppDelegate.userFileOpenerForTesting = nil
            for (key, value) in [(useKey, savedUse), (locationKey, savedLocation)] {
                if let value = value {
                    UserDefaults.standard.set(value, forKey: key)
                } else {
                    UserDefaults.standard.removeObject(forKey: key)
                }
            }
            Preferences.postUserPhraseLocationNotification()
            try? FileManager.default.removeItem(atPath: folder)
        }
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        Preferences.customUserPhraseLocation = folder
        Preferences.useCustomUserPhraseLocation = true
        let learned = (folder as NSString).appendingPathComponent("learned-phrases.txt")
        XCTAssertEqual(LanguageModelManager.learnedPhrasesDataPathMcBopomofo, learned)
        XCTAssertEqual(
            (LanguageModelManager.userPhrasesDataPathMcBopomofo as NSString).deletingLastPathComponent, folder,
            "the same folder as data.txt")

        let controller = try makeController()
        let menu = try XCTUnwrap(controller.menu())
        let item = try XCTUnwrap(menu.items.first { $0.action == #selector(McBopomofoInputMethodController.openLearnedPhrases(_:)) })
        XCTAssertEqual(item.title, NSLocalizedString("Edit Auto-Added Words", comment: ""))
        XCTAssertTrue(item.target == nil || item.target === controller)
        _ = controller.perform(item.action, with: item)
        XCTAssertEqual(opened, [learned])
        XCTAssertEqual(contents(learned), "", "created empty when it was not there")
        XCTAssertEqual(posixMode(learned), 0o600)

        let userItem = try XCTUnwrap(menu.items.first { $0.action == #selector(McBopomofoInputMethodController.openUserPhrases(_:)) })
        _ = controller.perform(userItem.action, with: userItem)
        XCTAssertEqual(opened.last, (folder as NSString).appendingPathComponent("data.txt"), "「編輯使用者詞彙」 still opens data.txt")

        try "她的詞 ㄊㄚ-ㄉㄜ˙-ㄘˊ\n".write(toFile: learned, atomically: true, encoding: .utf8)
        _ = controller.perform(item.action, with: item)
        XCTAssertEqual(contents(learned), "她的詞 ㄊㄚ-ㄉㄜ˙-ㄘˊ\n", "an existing file is opened as it is")
    }
}

/// A temporary user phrase folder (the custom location), so the test host's own folder is neither read for the test
/// nor written; `restore()` puts the location back and reloads the user phrases from it.
final class TemporaryUserPhraseFolder {
    let path = (NSTemporaryDirectory() as NSString).appendingPathComponent("v34s-folder-" + UUID().uuidString)
    private let keys = ["UseCustomUserPhraseLocation", "CustomUserPhraseLocation"]  // Preferences.swift
    private let saved: [Any?]

    init() throws {
        saved = keys.map { UserDefaults.standard.object(forKey: $0) }
        try FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
    }

    func file(_ name: String) -> String { (path as NSString).appendingPathComponent(name) }

    func use() {
        Preferences.customUserPhraseLocation = path
        Preferences.useCustomUserPhraseLocation = true
    }

    func restore() {
        for (key, value) in zip(keys, saved) {
            if let value = value {
                UserDefaults.standard.set(value, forKey: key)
            } else {
                UserDefaults.standard.removeObject(forKey: key)
            }
        }
        Preferences.postUserPhraseLocationNotification()
        LanguageModelManager.loadUserPhrases(enableForPlainBopomofo: Preferences.enableUserPhrasesInPlainBopomofo)
        LanguageModelManager.loadUserPhraseReplacement()
        try? FileManager.default.removeItem(atPath: path)
    }
}

/// Sol r62 #4: the user phrase folder also holds latency.log, corrections.jsonl and the learned json files; only a
/// change of the user phrase files reloads the user phrases.
final class V34sUserPhraseWatchTests: XCTestCase {
    let names = [
        "data.txt", "data-plain-bpmf.txt", "exclude-phrases.txt", "exclude-phrases-plain-bpmf.txt",
        "phrases-replacement.txt", "learned-phrases.txt",
    ]

    func testOnlyTheUserPhraseFilesCount() throws {
        let folder = try TemporaryUserPhraseFolder()
        defer { try? FileManager.default.removeItem(atPath: folder.path) }
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n".write(toFile: folder.file("data.txt"), atomically: true, encoding: .utf8)
        try "".write(toFile: folder.file("exclude-phrases.txt"), atomically: true, encoding: .utf8)
        let watch = UserPhraseFilesWatch(paths: names.map(folder.file))
        XCTAssertFalse(watch.filesChanged())
        for name in ["latency.log", "corrections.jsonl", "learned-picks.json", "learned-phrases.json", "learned-phrases.json.tmp"] {
            try "x".write(toFile: folder.file(name), atomically: true, encoding: .utf8)
            XCTAssertFalse(watch.filesChanged(), name)
        }
        let log = try XCTUnwrap(FileHandle(forWritingAtPath: folder.file("latency.log")))
        log.seekToEndOfFile()
        log.write(Data("more\n".utf8))
        try log.close()
        XCTAssertFalse(watch.filesChanged(), "a log appended to")
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n".write(toFile: folder.file("data.txt"), atomically: true, encoding: .utf8)
        XCTAssertTrue(watch.filesChanged(), "an editor's save of data.txt (a new file in its place)")
        XCTAssertFalse(watch.filesChanged(), "once")
        try "重置 ㄔㄨㄥˊ-ㄓˋ\n".write(toFile: folder.file("learned-phrases.txt"), atomically: true, encoding: .utf8)
        XCTAssertTrue(watch.filesChanged(), "learned-phrases.txt created")
        let exclude = try XCTUnwrap(FileHandle(forWritingAtPath: folder.file("exclude-phrases.txt")))
        exclude.write(Data("乙甲 ㄧˇ-ㄐㄧㄚˇ\n".utf8))
        try exclude.close()
        XCTAssertTrue(watch.filesChanged(), "written in place")
        try "a b\n".write(toFile: folder.file("phrases-replacement.txt"), atomically: true, encoding: .utf8)
        XCTAssertTrue(watch.filesChanged())
        try FileManager.default.removeItem(atPath: folder.file("data.txt"))
        XCTAssertTrue(watch.filesChanged(), "removed")
    }

    // Sol r63: data.txt as a link (to a file in the folder or elsewhere): an edit of the file it points to counts.
    func testAnEditBehindALinkCounts() throws {
        let folder = try TemporaryUserPhraseFolder()
        let elsewhere = (NSTemporaryDirectory() as NSString).appendingPathComponent("v34s-target-" + UUID().uuidString + ".txt")
        defer {
            try? FileManager.default.removeItem(atPath: folder.path)
            try? FileManager.default.removeItem(atPath: elsewhere)
        }
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n".write(toFile: folder.file("my-data.txt"), atomically: true, encoding: .utf8)
        try "乙甲 ㄧˇ-ㄐㄧㄚˇ\n".write(toFile: elsewhere, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(atPath: folder.file("data.txt"), withDestinationPath: folder.file("my-data.txt"))
        try FileManager.default.createSymbolicLink(atPath: folder.file("learned-phrases.txt"), withDestinationPath: elsewhere)
        let watch = UserPhraseFilesWatch(paths: names.map(folder.file))
        XCTAssertFalse(watch.filesChanged())
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n丙丁 ㄅㄧㄥˇ-ㄉㄧㄥ\n".write(toFile: folder.file("my-data.txt"), atomically: true, encoding: .utf8)
        XCTAssertTrue(watch.filesChanged(), "the file data.txt points to, saved")
        XCTAssertFalse(watch.filesChanged())
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: elsewhere))
        handle.seekToEndOfFile()
        handle.write(Data("丙丁 ㄅㄧㄥˇ-ㄉㄧㄥ\n".utf8))
        try handle.close()
        XCTAssertTrue(watch.filesChanged(), "a file outside the folder behind learned-phrases.txt, written in place")
        try FileManager.default.removeItem(atPath: folder.file("data.txt"))
        try FileManager.default.createSymbolicLink(atPath: folder.file("data.txt"), withDestinationPath: elsewhere)
        XCTAssertTrue(watch.filesChanged(), "the link itself changed")
    }

    // The application's handler of the folder's events (and the real events of the folder, which arrive within ~1 s).
    func testTheFolderEventsReloadOnlyForUserPhraseFiles() throws {
        let appDelegate = try XCTUnwrap(NSApp.delegate as? AppDelegate)
        let folder = try TemporaryUserPhraseFolder()
        defer { folder.restore() }
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n".write(toFile: folder.file("data.txt"), atomically: true, encoding: .utf8)
        folder.use()
        appDelegate.updateUserPhrases()  // what the location change does
        let before = AppDelegate.userPhraseFolderReloadsForTesting
        for name in ["latency.log", "corrections.jsonl", "learned-picks.json", "learned-phrases.json"] {
            try "x".write(toFile: folder.file(name), atomically: true, encoding: .utf8)
        }
        appDelegate.userPhraseFolderDidChange()
        RunLoop.main.run(until: Date().addingTimeInterval(2.5))
        XCTAssertEqual(AppDelegate.userPhraseFolderReloadsForTesting, before, "logs and json files reload nothing")
        try "甲乙 ㄐㄧㄚˇ-ㄧˇ\n乙甲 ㄧˇ-ㄐㄧㄚˇ\n".write(toFile: folder.file("data.txt"), atomically: true, encoding: .utf8)
        appDelegate.userPhraseFolderDidChange()
        XCTAssertEqual(AppDelegate.userPhraseFolderReloadsForTesting, before + 1, "data.txt saved: reloaded")
        RunLoop.main.run(until: Date().addingTimeInterval(2.5))
        XCTAssertEqual(AppDelegate.userPhraseFolderReloadsForTesting, before + 1, "its own event finds nothing new")
    }
}

/// Sol r62 #5: her protection is decided on what the walk shows: a replaced user phrase is protected, and an excluded
/// one never protects the same text coming from another entry's replacement. The stock walk; a temporary folder.
final class V34sProtectionTransformTests: V34rKeyHandlerCase {
    var folder: TemporaryUserPhraseFolder?
    var savedReplacement = false
    var savedReplacementPreference: Any?
    let replacementKey = "PhraseReplacementEnabled"  // Preferences.swift; a key handler takes the switch from it

    override func setUpWithError() throws {
        try super.setUpWithError()
        UserDefaults.standard.set(false, forKey: "SlothELearnedPicksEnabled")
        UserDefaults.standard.removeObject(forKey: SlothEUserPhrasesProtectedDefaultsKey)
        savedReplacement = LanguageModelManager.phraseReplacementEnabled
        savedReplacementPreference = UserDefaults.standard.object(forKey: replacementKey)
        folder = try TemporaryUserPhraseFolder()
    }

    override func tearDownWithError() throws {
        if let saved = savedReplacementPreference {
            UserDefaults.standard.set(saved, forKey: replacementKey)
        } else {
            UserDefaults.standard.removeObject(forKey: replacementKey)
        }
        LanguageModelManager.phraseReplacementEnabled = savedReplacement
        folder?.restore()
        try super.tearDownWithError()
    }

    func load(data: String, exclude: String, replacement: String) throws {
        let folder = try XCTUnwrap(self.folder)
        try data.write(toFile: folder.file("data.txt"), atomically: true, encoding: .utf8)
        try exclude.write(toFile: folder.file("exclude-phrases.txt"), atomically: true, encoding: .utf8)
        try replacement.write(toFile: folder.file("phrases-replacement.txt"), atomically: true, encoding: .utf8)
        folder.use()
        LanguageModelManager.loadUserPhrases(enableForPlainBopomofo: false)
        LanguageModelManager.loadUserPhraseReplacement()
        UserDefaults.standard.set(true, forKey: replacementKey)
        LanguageModelManager.phraseReplacementEnabled = true
    }

    func typed() -> (String, [String]) {
        let rig = Rig(learningRuntime())
        rig.typeReadings(["ㄔㄨㄥˊ", "ㄓˋ"])
        return (rig.buffer, rig.handler.walkOverriddenForTesting)
    }

    func testAReplacedUserPhraseIsStillProtected() throws {
        try load(data: "重置 ㄔㄨㄥˊ-ㄓˋ\n", exclude: "", replacement: "重置 重至\n")
        let (shown, fixed) = typed()
        XCTAssertEqual(shown, "重至")
        XCTAssertEqual(fixed, ["重至"], "her phrase, as replaced, is kept from the decoder gate")
    }

    func testAnExcludedUserPhraseProtectsNothing() throws {
        try load(data: "重置 ㄔㄨㄥˊ-ㄓˋ\n", exclude: "重置 ㄔㄨㄥˊ-ㄓˋ\n", replacement: "重製 重置\n")
        let (shown, fixed) = typed()
        XCTAssertEqual(shown, "重置", "the lexicon's 重製, replaced")
        XCTAssertEqual(fixed, [], "her excluded 重置 does not make it hers")
    }
}

// MARK: - v3.4s with the real models

final class V34sPhraseModelTests: V34rKeyHandlerCase {
    override var legacyDecoderGate: Bool { false }

    override func setUpWithError() throws {
        try super.setUpWithError()
        UserDefaults.standard.removeObject(forKey: "SlothEPauseGateEnabled")
        UserDefaults.standard.set(false, forKey: "SlothELearnedPicksEnabled")
        UserDefaults.standard.removeObject(forKey: SlothELearnedPhrasesEnabledDefaultsKey)
    }

    override func tearDownWithError() throws {
        UserDefaults.standard.removeObject(forKey: SlothELearnedPhrasesEnabledDefaultsKey)
        try super.tearDownWithError()
    }

    // A made-up neutral sentence, 我想把設定重置一下. Without the phrase the lexicon only has 重製 for ㄔㄨㄥˊ-ㄓˋ and the
    // decoder keeps a lexicon word there; with 重置 temporary it is shown, its node is fixed, and the decoder pass that
    // follows does not pin it back.
    func testATemporaryPhraseSurvivesTheDecoder() throws {
        let readings = ["ㄨㄛˇ", "ㄒㄧㄤˇ", "ㄅㄚˇ", "ㄕㄜˋ", "ㄉㄧㄥˋ", "ㄔㄨㄥˊ", "ㄓˋ", "ㄧˊ", "ㄒㄧㄚˋ"]
        func typed(withPhrase: Bool) -> (String, [String]) {
            let runtime = makeRuntime(logPath: latencyLog)
            runtime.learnedPhrases.forgetAll()
            runtime.learnedPhrases.waitForTesting()
            if withPhrase {
                runtime.learnedPhrases.noteFix(withReading: "ㄔㄨㄥˊ-ㄓˋ", word: "重置")
                runtime.learnedPhrases.noteFix(withReading: "ㄔㄨㄥˊ-ㄓˋ", word: "重置")
                runtime.learnedPhrases.waitForTesting()
            }
            let rig = Rig(runtime)
            rig.typeReadings(readings)
            rig.drain()
            let out = (rig.buffer, rig.handler.phrasePinnedForTesting)
            runtime.learnedPhrases.forgetAll()
            runtime.learnedPhrases.waitForTesting()
            return out
        }
        let plain = typed(withPhrase: false)
        NSLog("V34S_MODEL without the phrase: %@", plain.0)
        XCTAssertFalse(plain.0.contains("重置"), plain.0)
        let learned = typed(withPhrase: true)
        NSLog("V34S_MODEL with 重置 temporary: %@ pinned %@", learned.0, learned.1)
        XCTAssertTrue(learned.0.contains("重置"), learned.0)
        XCTAssertEqual(learned.1, ["重置"])
    }
}
