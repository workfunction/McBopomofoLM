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
