// Copyright (c) 2022 and onwards The McBopomofo Authors.
//
// Permission is hereby granted, free of charge, to any person
// obtaining a copy of this software and associated documentation
// files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use,
// copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following
// conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
// OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
// HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
// WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
// OTHER DEALINGS IN THE SOFTWARE.

import Cocoa
import FSEventStreamHelper
import InputMethodKit

// McBopomofoLM (MCBOPOMOFO_LM_OFFLINE, set for every target of this project):
// the upstream update checker (URLSession to the UpdateInfoEndpoint in
// Info.plist) is compiled out, not just switched off, and the endpoint keys
// are removed from Info.plist. The LM build makes no network requests.
#if !MCBOPOMOFO_LM_OFFLINE
private let kCheckUpdateAutomatically = "CheckUpdateAutomatically"
private let kNextUpdateCheckDateKey = "NextUpdateCheckDate"
private let kUpdateInfoEndpointKey = "UpdateInfoEndpoint"
private let kUpdateInfoSiteKey = "UpdateInfoSite"
private let kNextCheckInterval: TimeInterval = 86400.0
private let kTimeoutInterval: TimeInterval = 60.0

struct VersionUpdateReport {
    var siteUrl: URL?
    var currentShortVersion: String = ""
    var currentVersion: String = ""
    var remoteShortVersion: String = ""
    var remoteVersion: String = ""
    var versionDescription: String = ""
}

enum VersionUpdateApiResult {
    case shouldUpdate(report: VersionUpdateReport)
    case noNeedToUpdate
    case ignored
}

enum VersionUpdateApiError: Error, LocalizedError {
    case connectionError(message: String)

    var errorDescription: String? {
        switch self {
        case .connectionError(let message):
            return String(
                format: NSLocalizedString(
                    "There may be no internet connection or the server failed to respond.\n\nError message: %@",
                    comment: ""), message)
        }
    }
}

struct VersionUpdateApi {
    static func check(
        forced: Bool, callback: @escaping (Result<VersionUpdateApiResult, Error>) -> Void
    ) -> URLSessionTask? {
        guard let infoDict = Bundle.main.infoDictionary,
            let updateInfoURLString = infoDict[kUpdateInfoEndpointKey] as? String,
            let updateInfoURL = URL(string: (updateInfoURLString + (forced ? "?manual=yes" : "")))
        else {
            return nil
        }

        let request = URLRequest(
            url: updateInfoURL, cachePolicy: .reloadIgnoringLocalCacheData,
            timeoutInterval: kTimeoutInterval)
        let task = URLSession.shared.dataTask(with: request) { data, response, error in
            if let error = error {
                DispatchQueue.main.async {
                    forced
                        ? callback(
                            .failure(
                                VersionUpdateApiError.connectionError(
                                    message: error.localizedDescription)))
                        : callback(.success(.ignored))
                }
                return
            }

            do {
                guard
                    let plist = try PropertyListSerialization.propertyList(
                        from: data ?? Data(), options: [], format: nil) as? [AnyHashable: Any],
                    let remoteVersion = plist[kCFBundleVersionKey] as? String,
                    let infoDict = Bundle.main.infoDictionary
                else {
                    DispatchQueue.main.async {
                        forced ? callback(.success(.noNeedToUpdate)) : callback(.success(.ignored))
                    }
                    return
                }

                // TODO: Validate info (e.g. bundle identifier)
                // TODO: Use HTML to display change log, need a new key like UpdateInfoChangeLogURL for this

                let currentVersion = infoDict[kCFBundleVersionKey as String] as? String ?? ""
                let result = currentVersion.compare(
                    remoteVersion, options: .numeric, range: nil, locale: nil)

                if result != .orderedAscending {
                    DispatchQueue.main.async {
                        forced ? callback(.success(.noNeedToUpdate)) : callback(.success(.ignored))
                    }
                    return
                }

                guard let siteInfoURLString = plist[kUpdateInfoSiteKey] as? String,
                    let siteInfoURL = URL(string: siteInfoURLString)
                else {
                    DispatchQueue.main.async {
                        forced ? callback(.success(.noNeedToUpdate)) : callback(.success(.ignored))
                    }
                    return
                }

                var report = VersionUpdateReport(siteUrl: siteInfoURL)
                var versionDescription = ""
                let versionDescriptions = plist["Description"] as? [AnyHashable: Any]
                if let versionDescriptions = versionDescriptions {
                    var locale = "en"
                    let supportedLocales = ["en", "zh-Hant", "zh-Hans"]
                    let preferredTags = Bundle.preferredLocalizations(from: supportedLocales)
                    if let first = preferredTags.first {
                        locale = first
                    }
                    versionDescription =
                        versionDescriptions[locale] as? String ?? versionDescriptions["en"]
                        as? String ?? ""
                    if !versionDescription.isEmpty {
                        versionDescription = "\n\n" + versionDescription
                    }
                }
                report.currentShortVersion = infoDict["CFBundleShortVersionString"] as? String ?? ""
                report.currentVersion = currentVersion
                report.remoteShortVersion = plist["CFBundleShortVersionString"] as? String ?? ""
                report.remoteVersion = remoteVersion
                report.versionDescription = versionDescription
                DispatchQueue.main.async {
                    callback(.success(.shouldUpdate(report: report)))
                }
            } catch {
                DispatchQueue.main.async {
                    forced ? callback(.success(.noNeedToUpdate)) : callback(.success(.ignored))
                }
            }
        }
        task.resume()
        return task
    }
}
#endif

@objc(AppDelegate)
class AppDelegate: NSObject, NSApplicationDelegate, NonModalAlertWindowControllerDelegate {

    @IBOutlet weak var window: NSWindow?
    private var preferencesWindowController: PreferencesWindowController?
    #if !MCBOPOMOFO_LM_OFFLINE
    private var checkTask: URLSessionTask?
    private var updateNextStepURL: URL?
    #endif
    private var fsStreamHelper: FSEventStreamHelper?
    /// McBopomofoLM v3.4s (Sol r62): what the user phrase files looked like at the last load.
    private var userPhraseFiles: UserPhraseFilesWatch?
    /// Tests: user phrase reloads done for a change in the folder.
    static var userPhraseFolderReloadsForTesting = 0
    private var serviceProvider = ServiceProvider()
    private var serviceProviderHelper = ServiceProviderInputHelper()

    func updateUserPhrases() {
        userPhraseFiles = UserPhraseFilesWatch(paths: UserPhraseFilesWatch.userPhraseFilePaths())
        LanguageModelManager.loadUserPhrases(
            enableForPlainBopomofo: Preferences.enableUserPhrasesInPlainBopomofo)
        LanguageModelManager.loadUserPhraseReplacement()

        fsStreamHelper?.delegate = nil
        fsStreamHelper?.stop()
        fsStreamHelper = FSEventStreamHelper(
            path: LanguageModelManager.dataFolderPath, queue: DispatchQueue(label: "User Phrases"))
        fsStreamHelper?.delegate = self
        _ = fsStreamHelper?.start()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        LanguageModelManager.setupDataModelValueConverter()
        updateUserPhrases()

        #if !MCBOPOMOFO_LM_OFFLINE
        if UserDefaults.standard.object(forKey: kCheckUpdateAutomatically) == nil {
            UserDefaults.standard.set(true, forKey: kCheckUpdateAutomatically)
            UserDefaults.standard.synchronize()
        }
        #endif

        if UserDefaults.standard.object(forKey: kBeepUponInputErrorKey) == nil {
            UserDefaults.standard.set(true, forKey: kBeepUponInputErrorKey)
            UserDefaults.standard.synchronize()
        }

        NotificationCenter.default.addObserver(
            forName: .userPhraseLocationDidChange, object: nil, queue: OperationQueue.main
        ) { notification in
            self.updateUserPhrases()
        }

        serviceProvider.delegate = (serviceProviderHelper as! any ServiceProviderDelegate)
        NSApp.servicesProvider = serviceProvider

        // McBopomofoLM v3.4h: selecting another input source (ABC, ...) ends English mode, so coming back is Chinese.
        if !SlothERuntime.runningUnderXCTest {
            McBopomofoInputMethodController.startWatchingInputSource()
        }

        enableBopomofoFontAnnotationSupportMenuItemIfRelevantFontsInstalled()

        // McBopomofoLM side-by-side test build: no update check at all (compiled
        // out, see MCBOPOMOFO_LM_OFFLINE above). Load SlothE-T in the
        // background; until it is loaded the input method behaves like stock.
        if Preferences.slothERerankEnabled && !SlothERuntime.runningUnderXCTest {
            SlothERuntime.shared.startLoading()
            // v3.3c: "AI model preparing" / "ready" notices, once, driven by the runtime's loaded state.
            FirstUseNotices.shared.beginWatching()
        }
    }

    @MainActor
    @objc func showPreferences() {
        if preferencesWindowController == nil {
            preferencesWindowController = PreferencesWindowController()
        }
        preferencesWindowController?.showAndActivate()
    }

    #if !MCBOPOMOFO_LM_OFFLINE
    @objc(checkForUpdate)
    func checkForUpdate() {
        checkForUpdate(forced: false)
    }

    @objc(checkForUpdateForced:)
    func checkForUpdate(forced: Bool) {
        if checkTask != nil {
            // busy
            return
        }

        // time for update?
        if !forced {
            if UserDefaults.standard.bool(forKey: kCheckUpdateAutomatically) == false {
                return
            }
            let now = Date()
            let date = UserDefaults.standard.object(forKey: kNextUpdateCheckDateKey) as? Date ?? now
            if now.compare(date) == .orderedAscending {
                return
            }
        }

        let nextUpdateDate = Date(timeInterval: kNextCheckInterval, since: Date())
        UserDefaults.standard.set(nextUpdateDate, forKey: kNextUpdateCheckDateKey)

        checkTask = VersionUpdateApi.check(forced: forced) { result in
            defer {
                self.checkTask = nil
            }
            switch result {
            case .success(let apiResult):
                switch apiResult {
                case .shouldUpdate(let report):
                    self.updateNextStepURL = report.siteUrl
                    let content = String(
                        format: NSLocalizedString(
                            "You're currently using McBopomofo %@ (%@), a new version %@ (%@) is now available. Do you want to visit McBopomofo's website to download the version?%@",
                            comment: ""),
                        report.currentShortVersion,
                        report.currentVersion,
                        report.remoteShortVersion,
                        report.remoteVersion,
                        report.versionDescription)
                    NonModalAlertWindowController.shared.show(
                        title: NSLocalizedString("New Version Available", comment: ""),
                        content: content,
                        confirmButtonTitle: NSLocalizedString("Visit Website", comment: ""),
                        cancelButtonTitle: NSLocalizedString("Not Now", comment: ""),
                        cancelAsDefault: false, delegate: self)
                case .noNeedToUpdate:
                    NonModalAlertWindowController.shared.show(
                        title: NSLocalizedString("Check for Update Completed", comment: ""),
                        content: NSLocalizedString("McBopomofo is up to date.", comment: ""),
                        confirmButtonTitle: NSLocalizedString("OK", comment: ""),
                        cancelButtonTitle: nil, cancelAsDefault: false, delegate: self)
                case .ignored:
                    break
                }
            case .failure(let error):
                switch error {
                case VersionUpdateApiError.connectionError(let message):
                    let title = NSLocalizedString("Update Check Failed", comment: "")
                    let content = String(
                        format: NSLocalizedString(
                            "There may be no internet connection or the server failed to respond.\n\nError message: %@",
                            comment: ""), message)
                    let buttonTitle = NSLocalizedString("Dismiss", comment: "")
                    NonModalAlertWindowController.shared.show(
                        title: title, content: content, confirmButtonTitle: buttonTitle,
                        cancelButtonTitle: nil, cancelAsDefault: false, delegate: nil)
                default:
                    break
                }
            }
        }
    }
    #endif

    func nonModalAlertWindowControllerDidConfirm(_ controller: NonModalAlertWindowController) {
        #if !MCBOPOMOFO_LM_OFFLINE
        if let updateNextStepURL = updateNextStepURL {
            NSWorkspace.shared.open(updateNextStepURL)
        }
        updateNextStepURL = nil
        #endif
    }

    func nonModalAlertWindowControllerDidCancel(_ controller: NonModalAlertWindowController) {
        #if !MCBOPOMOFO_LM_OFFLINE
        updateNextStepURL = nil
        #endif
    }
}

extension AppDelegate: FSEventStreamHelperDelegate {
    func helper(_ helper: FSEventStreamHelper, didReceive events: [FSEventStreamHelper.Event]) {
        DispatchQueue.main.async {
            self.userPhraseFolderDidChange()
        }
    }

    /// Main thread. McBopomofoLM v3.4s (Sol r62): the folder also holds latency.log, corrections.jsonl and the
    /// learned json files, written as she types; only a change of a file the user phrases are read from reloads them.
    func userPhraseFolderDidChange() {
        if let files = userPhraseFiles, !files.filesChanged() {
            return
        }
        Self.userPhraseFolderReloadsForTesting += 1
        LanguageModelManager.loadUserPhrases(
            enableForPlainBopomofo: Preferences.enableUserPhrasesInPlainBopomofo)
        LanguageModelManager.loadUserPhraseReplacement()
    }
}

/// McBopomofoLM v3.4s (Sol r62): the user phrase files of the folder (data.txt, learned-phrases.txt, the exclude
/// files, phrases-replacement.txt), each as lstat sees it (none, or device, inode, size and mtime) and, Sol r63, as stat
/// sees it, so a link and an edit of the file it points to both count (the loader follows the link). The folder's
/// FSEvents report only the folder, so a batch reloads the user phrases only if one of these changed since the last
/// look. An editor's save replaces the inode or changes the size or mtime; a log written next to them changes nothing
/// here.
final class UserPhraseFilesWatch {
    struct Stamp: Equatable {
        var exists = false
        var device: Int64 = 0
        var inode: UInt64 = 0
        var size: Int64 = 0
        var seconds: Int = 0
        var nanoseconds: Int = 0
    }

    static func userPhraseFilePaths() -> [String] {
        [
            LanguageModelManager.userPhrasesDataPathMcBopomofo, LanguageModelManager.userPhrasesDataPathPlainBopomofo,
            LanguageModelManager.excludedPhrasesDataPathMcBopomofo,
            LanguageModelManager.excludedPhrasesDataPathPlainBopomofo,
            LanguageModelManager.phraseReplacementDataPathMcBopomofo,
            LanguageModelManager.learnedPhrasesDataPathMcBopomofo,
        ]
    }

    let paths: [String]
    private var stamps: [[Stamp]]

    init(paths: [String]) {
        self.paths = paths
        stamps = paths.map(Self.stamps)
    }

    /// Whether a file changed since the last call (or since init); the new state is remembered.
    func filesChanged() -> Bool {
        let now = paths.map(Self.stamps)
        defer { stamps = now }
        return now != stamps
    }

    /// The path itself (lstat) and what it leads to (stat).
    private static func stamps(_ path: String) -> [Stamp] {
        [stamp(path, followingLinks: false), stamp(path, followingLinks: true)]
    }

    private static func stamp(_ path: String, followingLinks: Bool) -> Stamp {
        var st = stat()
        guard (followingLinks ? stat(path, &st) : lstat(path, &st)) == 0 else {
            return Stamp()
        }
        return Stamp(
            exists: true, device: Int64(st.st_dev), inode: UInt64(st.st_ino), size: Int64(st.st_size),
            seconds: Int(st.st_mtimespec.tv_sec), nanoseconds: Int(st.st_mtimespec.tv_nsec))
    }
}

extension AppDelegate {
    /// Tests: called with the file instead of opening it in the editor.
    static var userFileOpenerForTesting: ((URL) -> Void)?

    private func open(userFileAt path: String) {
        func checkIfUserFilesExist() -> Bool {
            if !LanguageModelManager.checkIfUserLanguageModelFilesExist() {
                let content = String(
                    format: NSLocalizedString(
                        "Please check the permission of the path at \"%@\".", comment: ""),
                    LanguageModelManager.dataFolderPath)
                NonModalAlertWindowController.shared.show(
                    title: NSLocalizedString("Failed to Create the User Phrase File", comment: ""),
                    content: content, confirmButtonTitle: NSLocalizedString("OK", comment: ""),
                    cancelButtonTitle: nil, cancelAsDefault: false, delegate: nil)
                return false
            }
            return true
        }

        if !checkIfUserFilesExist() {
            return
        }
        let url = URL(fileURLWithPath: path)
        if let opener = Self.userFileOpenerForTesting {
            opener(url)
            return
        }
        NSWorkspace.shared.open(url)
    }

    @objc func openUserPhrases(_ sender: Any?) {
        open(userFileAt: LanguageModelManager.userPhrasesDataPathMcBopomofo)
    }

    @objc func openUserPhrasesPlainBopomofo(_ sender: Any?) {
        open(userFileAt: LanguageModelManager.userPhrasesDataPathPlainBopomofo)
    }

    /// v3.4s: learned-phrases.txt, created (empty) if it is not there yet; a change reloads it with data.txt.
    @objc func openLearnedPhrases(_ sender: Any?) {
        guard LanguageModelManager.ensureLearnedPhrasesFileExists() else {
            return
        }
        open(userFileAt: LanguageModelManager.learnedPhrasesDataPathMcBopomofo)
    }

    @objc func openExcludedPhrasesPlainBopomofo(_ sender: Any?) {
        open(userFileAt: LanguageModelManager.excludedPhrasesDataPathPlainBopomofo)
    }

    @objc func openExcludedPhrasesMcBopomofo(_ sender: Any?) {
        open(userFileAt: LanguageModelManager.excludedPhrasesDataPathMcBopomofo)
    }

    @objc func openPhraseReplacementMcBopomofo(_ sender: Any?) {
        open(userFileAt: LanguageModelManager.phraseReplacementDataPathMcBopomofo)
    }
}

extension AppDelegate {
    private func enableBopomofoFontAnnotationSupportMenuItemIfRelevantFontsInstalled() {
        guard !Preferences.bopomofoFontAnnotationSupportMenuItemEnabledByInstalledFontsCheck_V1
        else {
            return
        }

        Preferences.bopomofoFontAnnotationSupportMenuItemEnabledByInstalledFontsCheck_V1 = true

        let supportedFontNames = [
            "BpmfGenRyuMin-B",
            "BpmfGenRyuMin-EL",
            "BpmfGenRyuMin-H",
            "BpmfGenRyuMin-L",
            "BpmfGenRyuMin-M",
            "BpmfGenRyuMin-R",
            "BpmfGenRyuMin-SB",
            "BpmfGenSekiGothic-B",
            "BpmfGenSekiGothic-H",
            "BpmfGenSekiGothic-L",
            "BpmfGenSekiGothic-M",
            "BpmfGenSekiGothic-R",
            "BpmfGenSenRounded-B",
            "BpmfGenSenRounded-EL",
            "BpmfGenSenRounded-H",
            "BpmfGenSenRounded-L",
            "BpmfGenSenRounded-M",
            "BpmfGenSenRounded-R",
            "BpmfGenWanMin-EL",
            "BpmfGenWanMin-L",
            "BpmfGenWanMin-M",
            "BpmfGenWanMin-R",
            "BpmfGenWanMin-SB",
            "BpmfGenYoGothic-B",
            "BpmfGenYoGothic-EL",
            "BpmfGenYoGothic-H",
            "BpmfGenYoGothic-L",
            "BpmfGenYoGothic-M",
            "BpmfGenYoGothic-N",
            "BpmfGenYoGothic-R",
            "BpmfGenYoMin-B",
            "BpmfGenYoMin-EL",
            "BpmfGenYoMin-H",
            "BpmfGenYoMin-L",
            "BpmfGenYoMin-M",
            "BpmfGenYoMin-R",
            "BpmfGenYoMin-SB",
            "BpmfHuninn-Regular",
            "BpmfIansui-Regular",
            "BpmfZihiBox-R",
            "BpmfZihiKaiStd-Regular",
            "BpmfZihiOnly-R",
            "BpmfZihiSans-Bold",
            "BpmfZihiSans-ExtraLight",
            "BpmfZihiSans-Heavy",
            "BpmfZihiSans-Light",
            "BpmfZihiSans-Medium",
            "BpmfZihiSans-Regular",
            "BpmfZihiSerif-Bold",
            "BpmfZihiSerif-ExtraLight",
            "BpmfZihiSerif-Heavy",
            "BpmfZihiSerif-Light",
            "BpmfZihiSerif-Medium",
            "BpmfZihiSerif-Regular",
            "BpmfZihiSerif-SemiBold",
        ]

        var hasSupportingFont = false
        let allFonts = Set(NSFontManager.shared.availableFonts)
        for fontName in supportedFontNames {
            if allFonts.contains(fontName) {
                hasSupportingFont = true
                break
            }
        }

        if hasSupportingFont {
            Preferences.showBopomofoFontAnnotationSupportItemInInputMenu = true
        }
    }
}
