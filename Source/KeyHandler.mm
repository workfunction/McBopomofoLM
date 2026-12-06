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

#import "KeyHandler.h"
#import "LanguageModelManager+Privates.h"
#import "Mandarin.h"
#import "McBopomofo-Swift.h"
#import "McBopomofoLM.h"
#import "UTF8Helper.h"
#import "UserOverrideModel.h"
#import "reading_grid.h"
#import "SlothECorrection.h"
#import "SlothERuntime.h"
#import "SlothETypo.h"
#import "SlothEWalk.h"

#import <algorithm>
#import <atomic>
#import <chrono>
#import <condition_variable>
#import <mutex>
#import <map>
#import <memory>
#import <numeric>
#import <optional>
#import <set>
#import <sstream>
#import <string>
#import <unordered_map>
#import <utility>
#import <vector>

@import CandidateUI;
@import NSStringUtils;
@import OpenCCBridge;
@import ChineseNumbers;
@import RomanNumbers;
@import BopomofoBraille;

// Input mode IDs = Info.plist's $(LM_INPUT_SOURCE_ID).Bopomofo / .PlainBopomofo:
// the Debug build (unit-test host) has its own IDs so it can never collide
// with an installed McBopomofoLM.
#if MCBOPOMOFO_LM_DEV_IDS
InputMode InputModeBopomofo = @"org.openvanilla.inputmethod.McBopomofoLM.dev.Bopomofo";
InputMode InputModePlainBopomofo = @"org.openvanilla.inputmethod.McBopomofoLM.dev.PlainBopomofo";
#else
InputMode InputModeBopomofo = @"org.openvanilla.inputmethod.McBopomofoLM.Bopomofo";
InputMode InputModePlainBopomofo = @"org.openvanilla.inputmethod.McBopomofoLM.PlainBopomofo";
#endif

// McBopomofoLM v3.1b: the correction scores of one illegal reading, computed
// on the runtime's compute queue (encoder per candidate, one next-token call).
struct SlothETypoJob {
    // v3.1b.1: the scores depend on all three, so a job is reused only when all match
    std::string typed;
    std::string left;                  // decoder: carried text + shown text left of the reading
    std::vector<std::string> context;  // encoder: carried + buffer syllables left of the reading
    std::atomic<bool> cancelled{false};  // Esc / reading change / pick / context reset / clear
    std::vector<McBopomofoSlothE::TypoCandidate> cands;  // made on the main thread (language model)
    std::chrono::steady_clock::time_point start;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::vector<McBopomofoSlothE::TypoEntry> entries;
    std::string source;
    double readyMs = -1;
};

// McBopomofoLM v3.2b: the correction entry of one syllable of the buffer
// (reports/typo.md §8), scored on the compute queue.
struct SlothELegalJob {
    size_t pos = 0;
    std::vector<std::string> readings;   // the buffer it was made for
    std::string left;                    // decoder: carried text + shown text left of pos
    std::vector<std::string> context;    // encoder: carried syllables
    std::string trigger;                 // pause / arrow / open
    std::atomic<bool> cancelled{false};
    McBopomofoSlothE::LegalTypoPlan plan;                    // made on the main thread (language model)
    std::shared_ptr<McBopomofoSlothE::SlothEGrid> base;      // the buffer's grid, copied
    std::chrono::steady_clock::time_point start;
    std::mutex mu;
    bool done = false;
    McBopomofoSlothE::LegalTypoResult result;
    double readyMs = -1;
};

// v3.4r: a node on screen that the remembered picks set.
namespace McBopomofoSlothE {
struct LearnedSpan {
    size_t start = 0;
    size_t len = 0;
    std::string reading;
    std::string value;
    std::weak_ptr<Formosa::Gramambular2::ReadingGrid::Node> node;
    bool owned = true;  // the store's until she picks on that node (Sol r54): only owned nodes are released
    bool temporary = false;  // v3.4s phrases: a temporary learned phrase (else her own user phrase)
};

// v3.4s: what a committed buffer reports to the learned phrases (kind: 0 a word she fixed, 1 a temporary phrase kept,
// 2 a temporary phrase changed away), with where its text was in the walk.
struct PhraseNote {
    int kind = 0;
    std::string reading;
    std::string word;
    size_t charStart = 0;
    size_t charLen = 0;
};

// v3.4r: what a buffer teaches if it is committed: a pick of `value` on `reading`, where the text was in the walk.
struct LearnedNote {
    std::string reading;
    std::string value;
    size_t charStart = 0;  // in the walk text, in chars
    size_t charLen = 0;
};
}  // namespace McBopomofoSlothE

// v3.4r: the text of a walk at positions [start, start + len); "" when a node there is not one char per reading.
static std::string LearnedWalkText(const Formosa::Gramambular2::ReadingGrid::WalkResult &walk, size_t start, size_t len)
{
    std::vector<std::string> chars(walk.totalReadings);
    size_t pos = 0;
    for (const auto &node : walk.nodes) {
        size_t n = node->spanningLength();
        std::vector<std::string> cs = McBopomofoSlothE::Utf8Chars(node->value());
        for (size_t k = 0; cs.size() == n && k < n && pos + k < chars.size(); ++k) {
            chars[pos + k] = cs[k];
        }
        pos += n;
    }
    std::string out;
    for (size_t i = start; i < start + len; ++i) {
        if (i >= chars.size() || chars[i].empty()) {
            return std::string();
        }
        out += chars[i];
    }
    return out;
}

// v3.4r: where each reading position starts in the walk text, in chars (npos inside a node whose text is not one char
// per reading).
static std::vector<size_t> LearnedCharStarts(const Formosa::Gramambular2::ReadingGrid::WalkResult &walk)
{
    std::vector<size_t> starts(walk.totalReadings + 1, std::string::npos);
    size_t pos = 0;
    size_t c = 0;
    for (const auto &node : walk.nodes) {
        size_t n = node->spanningLength();
        size_t chars = McBopomofoSlothE::Utf8Length(node->value());
        for (size_t k = 0; k < (chars == n ? n : 1) && pos + k < starts.size(); ++k) {
            starts[pos + k] = c + k;
        }
        pos += n;
        c += chars;
    }
    if (pos < starts.size()) {
        starts[pos] = c;
    }
    return starts;
}

@implementation KeyHandler {
    std::shared_ptr<Formosa::Gramambular2::LanguageModel> _emptySharedPtr;

    // the reading buffer that takes user input
    Formosa::Mandarin::BopomofoReadingBuffer *_bpmfReadingBuffer;

    // language model
    McBopomofo::McBopomofoLM *_languageModel;

    // user override model
    McBopomofo::UserOverrideModel *_userOverrideModel;

    // McBopomofoLM: a ReadingGrid subclass that adds the in-walk rescoring
    // (SlothEWalk.h); its own walk() is the unchanged stock walk.
    McBopomofoSlothE::SlothEGrid *_grid;
    Formosa::Gramambular2::ReadingGrid::WalkResult _latestWalk;

    NSString *_inputMode;

    // McBopomofoLM in-walk rescoring state (main thread). Every grid change
    // bumps _slothGeneration; an asynchronous SlothE-T pass is tagged with it
    // and its result is used only if the generation is still current.
    uint64_t _slothGeneration;
    uint64_t _slothAppliedGeneration;   // generation whose pipeline result is in _latestWalk
    BOOL _slothAppliedDecoderDone;      // ... including its decoder stage
    std::shared_ptr<McBopomofoSlothE::PipelineSlot> _slothSlot;
    // last pass applied (for the provisional re-pick after the next grid change)
    std::vector<std::string> _slothLastReadings;
    std::shared_ptr<const McBopomofoSlothE::ForwardResult> _slothLastEncoder;
    std::vector<McBopomofoSlothE::WalkPin> _slothLastPins;
    std::chrono::steady_clock::time_point _slothKeyStart;
    // Inside handleInput the pass is submitted only after the handler returns,
    // so the model's threads never compete with the key handling itself.
    BOOL _slothInKeystroke;
    BOOL _slothSubmitPending;

    // v3.1a carried context (reports/w7.md Ce1), memory only: what was
    // committed before the current buffer. See slothENoteCommittedText etc.
    McBopomofoSlothE::CarriedContext _slothCarried;
    std::vector<McBopomofoSlothE::CarriedChar> _slothClearedChars;  // the walk last cleared, as pairs
    std::string _slothClearedText;
    NSInteger _slothExpectedLocation;  // client selection after our last insert (UTF-16); NSNotFound = unknown
    NSString *_slothPendingReset;        // reset since the last new buffer (C line); nil = none
    NSString *_slothLastReset;           // the most recent reset (tests)
    NSString *_slothSelection;           // ok / mismatch / na, for the next new buffer's C line
    NSUInteger _slothPassThrough;        // v3.2e: printable keys left to the app in the Empty state since the last C line
    BOOL _slothContextHasGaps;           // v3.2g: the app inserted chars the context does not hold (unconfirmed keys, line breaks)

    // v3.1b correction window
    std::shared_ptr<SlothETypoJob> _slothTypoJob;       // the latest illegal reading's scores
    std::shared_ptr<SlothETypoJob> _slothTypoShownJob;  // the job whose window is up (nullptr: none)
    NSUInteger _slothTypoShownCount;
    NSUInteger _slothTypoJobsStarted;                   // tests
    NSString *_slothTypoShownSource;

    // v3.2a typing-pause gate (PLAN.md §18), main thread. Every key event bumps
    // _slothPauseKeySeq (a pause timer fires only if no key came after it was
    // armed) and cancels the running pass. The last applied pass's decisions are
    // sticky (D7): merged over the per-key left-context gate's pins for the
    // readings it covered, until the next pause pass or a pick on that word.
    uint64_t _slothPauseKeySeq;
    uint64_t _slothPauseGenerationDone;  // grid generation whose pause pass was applied
    std::shared_ptr<std::atomic<bool>> _slothPauseCancel;
    std::vector<McBopomofoSlothE::WalkPin> _slothPausePins;   // sticky = true
    std::vector<std::string> _slothPauseReadings;             // the buffer that pass covered
    size_t _slothPauseCoverage;                               // leading readings it still covers

    // v3.2b correction entry (main thread): the latest job, and the job whose entry the open window shows
    std::shared_ptr<SlothELegalJob> _slothLegalJob;
    std::shared_ptr<SlothELegalJob> _slothLegalShownJob;
    NSUInteger _slothLegalJobsStarted;

    // v3.4q correction log (opt-in: hidden preference SlothECorrectionLogEnabled), main thread. Nothing below is
    // touched while the log is off except the cached switch (`_corrOn`) and a few emptiness checks.
    BOOL _corrDirty;                          // some log state has been kept (dropped at a buffer start with the log off)
    uint64_t _corrBuf;                        // this composing buffer's id (0 = no event yet)
    size_t _corrPicks;                        // events of this buffer
    size_t _corrDeletes;
    std::vector<McBopomofoSlothE::WalkPin> _corrShownPins;  // the pins the walk on screen applied
    std::vector<std::weak_ptr<Formosa::Gramambular2::ReadingGrid::Node>> _corrOverrideNodes;  // fixed by the user-override model
    // v3.4r remembered picks (SlothELearnedPicks), this buffer only; reported at commit (Sol r53)
    std::vector<McBopomofoSlothE::LearnedSpan> _learnedApplied;  // nodes the store set (where, reading, value)
    std::vector<McBopomofoSlothE::LearnedSpan> _learnedPending;  // her candidate-window picks (node, reading, value)
    // Sol r54: taken at the commit point (clear(), or before a commit that comes first), checked by span against the
    // text the controller commits; dropped at the next key
    std::vector<McBopomofoSlothE::LearnedNote> _learnedCommitNotes;
    std::vector<std::string> _learnedCommitChars;  // the walk text they refer to, as chars
    BOOL _learnedCaptured;                         // this buffer's notes were taken already
    // v3.4s learned phrases (SlothELearnedPhrases), this buffer only
    std::vector<McBopomofoSlothE::LearnedSpan> _phraseApplied;   // nodes fixed as a user or temporary phrase
    std::vector<std::weak_ptr<Formosa::Gramambular2::ReadingGrid::Node>> _phrasePicked;  // one-char nodes she picked
    std::vector<std::pair<size_t, std::pair<std::string, std::string>>> _phraseDeleted;  // backspace: (pos, (reading, char))
    std::vector<McBopomofoSlothE::PhraseNote> _phraseCommitNotes;
    uint64_t _phraseLMVersion;                     // the phrases store version the language model has (0 = none)
    std::shared_ptr<const McBopomofoSlothE::DecoderTrace> _corrTrace;  // the decoder requests of the last applied pass ...
    std::vector<std::string> _corrTraceReadings;                        // ... for these readings
    NSString *_corrPickWindow;                // the selection being applied (nil = candidate window)
    BOOL _corrSuppressPick;                   // a pick applied through fixNode that its caller logs itself
    BOOL _learnedSkipPick;                    // v3.4r: a fixNode that is not a candidate-window pick (Tab, typo window)
    std::vector<std::pair<std::string, std::string>> _corrWindow;  // (reading, value) of the window on screen, in order
    uint64_t _corrPendingPick;                // the pick whose pick_result is due (0 = none)
    uint64_t _corrPendingGeneration;
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> _corrPendingShown;  // the buffer right after that pick (provisional)
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> _corrCleared;       // the buffer clear() emptied, until its commit
    size_t _corrClearedPicks;
    size_t _corrClearedDeletes;
    std::vector<McBopomofoSlothE::CorrTailChar> _corrTail;  // the last committed chars, with who chose them
    BOOL _corrHasCommit;
    double _corrLastCommitAt;                 // _slothEClock() of the last buffer commit
    std::string _corrLastCommitText;
    McBopomofoSlothE::CorrRetypeState _corrRetype;  // Backspaces on the empty buffer after a commit
}

@synthesize delegate = _delegate;
@synthesize slothERuntime = _slothERuntime;
@synthesize slothEClock = _slothEClock;
@synthesize slothEClientID = _slothEClientID;
@synthesize slothETypoWaitMilliseconds = _slothETypoWaitMilliseconds;
@synthesize slothEPauseDelayMilliseconds = _slothEPauseDelayMilliseconds;
@synthesize slothEPauseScheduler = _slothEPauseScheduler;
@synthesize slothEEnglishMode = _slothEnglishMode;

- (NSString *)inputMode
{
    return _inputMode;
}

- (void)setInputMode:(NSString *)value
{
    NSString *newInputMode;
    McBopomofo::McBopomofoLM *newLanguageModel;

    if ([value isKindOfClass:[NSString class]] && [value isEqual:InputModePlainBopomofo]) {
        newInputMode = InputModePlainBopomofo;
        newLanguageModel = [LanguageModelManager languageModelPlainBopomofo];
        newLanguageModel->setPhraseReplacementEnabled(false);
    } else {
        newInputMode = InputModeBopomofo;
        newLanguageModel = [LanguageModelManager languageModelMcBopomofo];
        newLanguageModel->setPhraseReplacementEnabled(Preferences.phraseReplacementEnabled);
    }
    newLanguageModel->setExternalConverterEnabled(Preferences.chineseConversionStyle == ChineseConversionStyleModel);

    // Only apply the changes if the value is changed
    if (![_inputMode isEqualToString:newInputMode]) {
        _inputMode = newInputMode;
        _languageModel = newLanguageModel;

        if (_grid == nullptr) {
            NSLog(@"warning: _grid used after release");
        }

        if (_grid != nullptr) {
            delete _grid;
            // This returns a shared_ptr that in turn points to an unmanaged object.
            std::shared_ptr<Formosa::Gramambular2::LanguageModel> lm(_emptySharedPtr, _languageModel);
            _grid = new McBopomofoSlothE::SlothEGrid(lm);
            _grid->setReadingSeparator("-");
        }
        ++_slothGeneration;
        [self _slothEResetPauseGate];

        if (!_bpmfReadingBuffer->isEmpty()) {
            _bpmfReadingBuffer->clear();
        }
    }
}

- (void)dealloc
{
    [NSNotificationCenter.defaultCenter removeObserver:self];
    delete _bpmfReadingBuffer;
    delete _grid;
}

- (instancetype)init
{
    self = [super init];
    if (self) {
        [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(_learnedReleaseOverrides:) name:SlothELearnedPicksDidReleaseNotification object:nil];  // v3.4r
        [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(_phrasesDidPromote:) name:SlothELearnedPhrasesDidPromoteNotification object:nil];  // v3.4s
        [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(_phrasesReleaseOverrides:) name:SlothELearnedPhrasesDidReleaseNotification object:nil];  // v3.4s (Sol r61)
        _bpmfReadingBuffer = new Formosa::Mandarin::BopomofoReadingBuffer(Formosa::Mandarin::BopomofoKeyboardLayout::StandardLayout());

        // create the lattice builder
        _languageModel = [LanguageModelManager languageModelMcBopomofo];
        _languageModel->setPhraseReplacementEnabled(Preferences.phraseReplacementEnabled);
        _userOverrideModel = [LanguageModelManager userOverrideModel];

        // This returns a shared_ptr that in turn points to an unmanaged object.
        std::shared_ptr<Formosa::Gramambular2::LanguageModel> lm(_emptySharedPtr, _languageModel);
        _grid = new McBopomofoSlothE::SlothEGrid(lm);
        _grid->setReadingSeparator("-");

        _inputMode = InputModeBopomofo;
        _slothERuntime = [SlothERuntime sharedRuntime];
        _slothGeneration = 1;
        _slothAppliedGeneration = 0;
        _slothSlot = std::make_shared<McBopomofoSlothE::PipelineSlot>();
        _slothExpectedLocation = NSNotFound;
        _slothSelection = @"na";
        _slothETypoWaitMilliseconds = 50;
        _slothEPauseDelayMilliseconds = 150;
        _slothEClock = ^NSTimeInterval {
            return NSProcessInfo.processInfo.systemUptime;
        };
        [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(_slothEPreferencesDidChange:) name:SlothEPreferencesDidChangeNotification object:nil];
    }
    return self;
}

- (void)syncWithPreferences
{
    KeyboardLayout layout = Preferences.keyboardLayout;
    switch (layout) {
    case KeyboardLayoutStandard:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::StandardLayout());
        break;
    case KeyboardLayoutEten:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::ETenLayout());
        break;
    case KeyboardLayoutHsu:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::HsuLayout());
        break;
    case KeyboardLayoutEten26:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::ETen26Layout());
        break;
    case KeyboardLayoutHanyuPinyin:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::HanyuPinyinLayout());
        break;
    case KeyboardLayoutIBM:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::IBMLayout());
        break;
    default:
        _bpmfReadingBuffer->setKeyboardLayout(Formosa::Mandarin::BopomofoKeyboardLayout::StandardLayout());
        Preferences.keyboardLayout = KeyboardLayoutStandard;
    }
    _languageModel->setExternalConverterEnabled(Preferences.chineseConversionStyle == ChineseConversionStyleModel);
}

- (void)fixNodeWithReading:(NSString *)reading value:(NSString *)value originalCursorIndex:(size_t)originalCursorIndex useMoveCursorAfterSelectionSetting:(BOOL)flag
{
    // Since WalkResult makes references to the current nodes, we must make a
    // copy of the walk that *has a copy* of the current nodes to capture the
    // current state. ReadingGrid::overrideCandidate() changes the state, and
    // so having a simple copy of latestWalk_ (auto prevWalk = _latestWalk;)
    // is NOT enough.
    Formosa::Gramambular2::ReadingGrid::WalkResult prevWalk = _latestWalk.copyWithFixedNodes();

    size_t actualCursor = self.actualCandidateCursorIndex;
    Formosa::Gramambular2::ReadingGrid::Candidate candidate(reading.UTF8String, value.UTF8String);
    // v3.4q: the buffer as it stood (with who chose each char) before the pick
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> corrBefore;
    BOOL corr = [self _corrOn];
    if (corr) {
        corrBefore = std::make_shared<McBopomofoSlothE::CorrSnapshot>([self _corrSnapshot:NO]);
    }
    if (!_grid->overrideCandidate(actualCursor, candidate)) {
        return;
    }
    [self _slothEDropStickyPinsForPickAt:actualCursor reading:reading];

    [self _walk];
    [self _learnedDisownNodeAt:actualCursor];  // v3.4r: before the correction log sees the node (Sol r55: it is hers)
    if (corr) {
        [self _corrNotePickBefore:corrBefore reading:reading value:value actualCursor:actualCursor];
    }
    [self _learnedNotePickWithValue:value previousWalk:prevWalk actualCursor:actualCursor];
    [self _phrasesNotePickAt:actualCursor];  // v3.4s

    // Update the user override model if warranted.
    size_t accumulatedCursor = 0;
    auto nodeIter = _latestWalk.findNodeAt(actualCursor, &accumulatedCursor);
    if (nodeIter == _latestWalk.nodes.cend()) {
        return;
    }
    Formosa::Gramambular2::ReadingGrid::NodePtr currentNode = *nodeIter;
    if (currentNode != nullptr && currentNode->currentUnigram().score() > -8) {
        _userOverrideModel->observe(prevWalk, _latestWalk, self.actualCandidateCursorIndex, [NSDate date].timeIntervalSince1970);
    }

    if (currentNode != nullptr && flag && Preferences.moveCursorAfterSelectingCandidate) {
        _grid->setCursor(accumulatedCursor);
    } else {
        _grid->setCursor(originalCursorIndex);
    }
    [self _slothESchedulePauseGate];  // a click on a candidate is not a key event
}

- (void)fixNodeForAssociatedPhraseWithPrefixAt:(size_t)prefixCursorIndex prefixReading:(NSString *)pfxReading prefixValue:(NSString *)pfxValue associatedPhraseReading:(NSString *)phraseReading associatedPhraseValue:(NSString *)phraseValue
{

    if (_grid->length() == 0) {
        return;
    }
    [self _slothEDropStickyPinsFrom:0];  // v3.2a: a phrase pick rewrites the words around the prefix

    // Unlike actualCandidateCursorIndex() which takes the Hanyin/MS IME cursor
    // modes into consideration, prefixCursorIndex is *already* the actual node
    // position in the grid. The only boundary condition is when prefixCursorIndex
    // is at the end. That's when we should decrement by one.
    size_t actualPrefixCursorIndex = (prefixCursorIndex == _grid->length())
        ? prefixCursorIndex - 1
        : prefixCursorIndex;
    // First of all, let's find the target node where the prefix is found. The
    // node may not be exactly the same as the prefix.
    size_t accumulatedCursor = 0;
    auto nodeIter = _latestWalk.findNodeAt(actualPrefixCursorIndex, &accumulatedCursor);

    // Should not happen. The end location must be >= the node's spanning length.
    if (accumulatedCursor < (*nodeIter)->spanningLength()) {
        return;
    }

    // Let's do a split override. If a node is now ABCD, let's make four overrides
    // A-B-C-D, essentially splitting the node. Why? Because we're inserting an
    // associated phrase. Say the phrase is BCEF with the prefix BC. If we don't
    // do the override, the nodes that represent A and D may not carry the same
    // values after the next walk, since the underlying reading is now a-bcef-d
    // and that does not necessary guarantee that A and D will be there.
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> corrBefore;  // v3.4q
    if ([self _corrOn]) {
        corrBefore = std::make_shared<McBopomofoSlothE::CorrSnapshot>([self _corrSnapshot:NO]);
    }
    std::vector<std::string> originalNodeValues = McBopomofo::Split((*nodeIter)->value());
    if (originalNodeValues.size() == (*nodeIter)->spanningLength()) {
        // Only performs this if the condition is satisfied.
        size_t overrideIndex = accumulatedCursor - (*nodeIter)->spanningLength();
        for (const auto& value : originalNodeValues) {
            _grid->overrideCandidate(overrideIndex, value);
            ++overrideIndex;
        }
    }

    std::string prefixReading(pfxReading.UTF8String);
    std::string prefixValue(pfxValue.UTF8String);

    // Now, we override the prefix candidate again. This provides us with
    // information for how many more we need to fill in to complete the
    // associated phrase.
    Formosa::Gramambular2::ReadingGrid::Candidate prefixCandidate { prefixReading,
        prefixValue };
    if (!_grid->overrideCandidate(actualPrefixCursorIndex, prefixCandidate)) {
        return;
    }
    [self _walk];

    // Now we've set ourselves up. Because associated phrases require the strict
    // one-reading-for-one-value rule, we can comfortably count how many readings
    // we'll need to insert. First, let's move to the end of the newly overridden
    // phrase.
    nodeIter = _latestWalk.findNodeAt(actualPrefixCursorIndex, &accumulatedCursor);
    _grid->setCursor(accumulatedCursor);

    std::string associatedPhraseReading(phraseReading.UTF8String);
    std::string associatedPhraseValue(phraseValue.UTF8String);
    std::vector<std::string> associatedPhraseValues = McBopomofo::Split(associatedPhraseValue);

    // Compute how many more reading do we have to insert.
    size_t nodeSpanningLength = (*nodeIter)->spanningLength();
    std::vector<std::string> splitReadings = McBopomofo::AssociatedPhrasesV2::SplitReadings(associatedPhraseReading);
    size_t splitReadingsSize = splitReadings.size();
    if (nodeSpanningLength >= splitReadingsSize) {
        // Shouldn't happen
        return;
    }

    for (size_t i = nodeSpanningLength; i < splitReadingsSize; i++) {
        _grid->insertReading(splitReadings[i]);
        ++accumulatedCursor;
        if (i < associatedPhraseValues.size()) {
            _grid->overrideCandidate(accumulatedCursor, associatedPhraseValues[i]);
        }
        _grid->setCursor(accumulatedCursor);
    }

    // Finally, let's override with the full associated phrase's value.
    if (!_grid->overrideCandidate(actualPrefixCursorIndex,
            associatedPhraseValue)) {
        // Shouldn't happen
    }

    [self _walk];
    if (corrBefore != nullptr) {
        [self _corrNoteAssociatedPickBefore:corrBefore start:actualPrefixCursorIndex phrase:associatedPhraseValue];
    }
    // Cursor is already at accumulatedCursor, so no more work here.
}

- (void)clear
{
    // v3.1a: every commit of the buffer clears it first; keep what was shown
    // so slothENoteCommittedText can carry its (reading, char) pairs.
    _slothClearedChars = McBopomofoSlothE::CommittedChars(_latestWalk, _grid->readingSeparator());
    _slothClearedText = McBopomofoSlothE::WalkText(_latestWalk);
    [self _learnedCaptureCommitNotes];  // v3.4r: reported only if this buffer is committed
    [self _corrBufferCleared];  // v3.4q: before the grid goes
    [self _slothECancelTypoJob:YES];  // v3.1b.1: a cleared grid (commit, field switch) ends its scores
    _bpmfReadingBuffer->clear();
    _grid->clear();
    _learnedApplied.clear();
    _learnedPending.clear();
    _phraseApplied.clear();
    _phrasePicked.clear();
    _phraseDeleted.clear();
    _learnedCaptured = NO;
    _latestWalk = Formosa::Gramambular2::ReadingGrid::WalkResult {};
    ++_slothGeneration;
    [self _slothEResetPauseGate];
}

- (void)handleForceCommitWithStateCallback:(void (^)(InputState *))stateCallback
{
    if (_bpmfReadingBuffer->isEmpty() && _grid->length() == 0) {
        // No-op if both are empty.
        return;
    }

    // McBopomofoLM: commit the in-walk result if it arrives within the commit wait.
    [self _slothESettleWaiting:YES];

    // Upon force-commit, clear the BPMF reading, then "steal" the composing buffer text from the built inputting state.
    _bpmfReadingBuffer->clear();
    InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
    [self clear];

    InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:inputting.composingBuffer];
    stateCallback(committing);
}

- (std::string)_currentLayout
{
    NSString *keyboardLayoutName = Preferences.keyboardLayoutName;
    std::string layout = std::string(keyboardLayoutName.UTF8String) + "_";
    return layout;
}

// Empty-state conditions of _handleInputUntimed, shared with the v3.1a
// buffer-start predicate (_slothEKeyMayStartBuffer) so the two cannot drift.
// A function key combination (Command, Option, numeric keypad, Control hot
// key) is ignored with an empty buffer.
static BOOL SlothEIsFunctionKey(KeyHandlerInput *input)
{
    return (input.isCommandHold || input.isOptionHold || input.isNumericPad) || input.isControlHotKey;
}

// With Caps Lock on, a key other than Backspace / Return / the arrows the
// handler ignores is committed as is (no buffer).
static BOOL SlothECapsLockCommitsDirectly(KeyHandlerInput *input)
{
    UniChar charCode = input.charCode;
    if (charCode == 8 || charCode == 13 || input.isAbsorbedArrowKey || input.isExtraChooseCandidateKey || input.isCursorForward || input.isCursorBackward) {
        return NO;  // do nothing if backspace is pressed -- we ignore the key
    }
    return input.isCapsLockOn;
}

// v3.2e F1: the characters of the numeric keypad that become literals in the composing buffer:
// the digits and the operators + - * / . =.
static BOOL SlothEIsKeypadLiteral(UniChar c)
{
    return (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '*' || c == '/' || c == '.' || c == '=';
}

// McBopomofoLM: times every key event (handler ms, SlothE-T forward/rerank ms,
// buffer length) for latency.log; the actual handling is unchanged.
- (BOOL)handleInput:(KeyHandlerInput *)input state:(InputState *)inState stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    SlothERuntime *runtime = _slothERuntime;
    [runtime beginKeystroke];
    auto start = std::chrono::steady_clock::now();
    _slothKeyStart = start;
    _learnedCommitNotes.clear();  // v3.4r: notes of a buffer cleared without a commit (Esc) end with that key
    _learnedCommitChars.clear();
    _phraseCommitNotes.clear();
    [self _slothEPauseKeyArrived];
    InputState *state = inState;
    // McBopomofoLM: in the plain composing state, bring the in-walk result for
    // the current buffer in first. Keys that commit or open the candidate
    // window wait up to commitWaitMilliseconds for a pending result; every
    // other key only takes a result that is already there (no waiting).
    // Bopomofo keys are skipped: they compose a syllable, and a completed
    // syllable replaces the walk anyway, so settling first would be wasted work
    // on the typing path.
    if ([inState isMemberOfClass:[InputStateInputting class]] && [self _activeSlothEEngine] != nullptr) {
        BOOL needsWait = [self _slothEKeyNeedsSettledWalk:input];
        BOOL composingKey = _bpmfReadingBuffer->isValidKey((char)input.charCode) && !input.isControlHold && !input.isCommandHold && !input.isOptionHold;
        if ((needsWait || !composingKey) && [self _slothESettleWaiting:needsWait]) {
            state = [self buildInputtingState];
        }
    }
    BOOL bufferWasEmpty = _grid->length() == 0 && _bpmfReadingBuffer->isEmpty();
    if (bufferWasEmpty && _corrBuf != 0) {
        [self _corrBufferAbandoned];  // v3.4q: a buffer that was deleted away, not committed
    }
    if (bufferWasEmpty && ([inState isKindOfClass:[InputStateEmpty class]] || [inState isKindOfClass:[InputStateEmptyIgnoringPreviousState class]])) {
        [self _slothECarriedContextKey:input];
    }
    _slothInKeystroke = YES;
    BOOL handled = [self _handleInputUntimed:input state:state stateCallback:stateCallback errorCallback:errorCallback];
    _slothInKeystroke = NO;
    if (!handled && bufferWasEmpty && ([inState isKindOfClass:[InputStateEmpty class]] || [inState isKindOfClass:[InputStateEmptyIgnoringPreviousState class]])) {
        [self _slothENotePassedThroughKey:input];  // v3.2e F2
    }
    // v3.1b.1: the illegal reading changed (a slot overwritten, composed, cleared): its scores are obsolete
    if (_slothTypoJob != nullptr && (_bpmfReadingBuffer->isEmpty() || _bpmfReadingBuffer->syllable().composedString() != _slothTypoJob->typed)) {
        [self _slothECancelTypoJob:YES];
    }
    // McBopomofoLM: the first key of a new buffer wakes the Neural Engine
    // (one dummy call per model, off the main thread) if the models idled.
    if (bufferWasEmpty && (_grid->length() > 0 || !_bpmfReadingBuffer->isEmpty())) {
        if ([self _activeSlothEEngine] != nullptr) {
            [runtime prewarmIfIdle];
        }
        [self _corrBufferStarted];  // v3.4q: follow the hidden switch
        [runtime noteBufferStartWithContextLength:_slothCarried.size() reset:(_slothPendingReset != nil ? _slothPendingReset : @"none") selection:_slothSelection client:_slothEClientID passThrough:_slothPassThrough];
        _slothPendingReset = nil;
        _slothSelection = @"na";
        _slothPassThrough = 0;
    }
    double handlerMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (handled) {
        [runtime endKeystrokeWithBufferLength:_grid->length() handlerMilliseconds:handlerMs state:[self _slothEStateName]];
    }
    if (_slothSubmitPending) {
        _slothSubmitPending = NO;
        [self _slothESubmitPipelineFromKey:YES];
    }
    [self _slothESchedulePauseGate];
    // v3.2b: the cursor moved onto another syllable: score its correction entry now
    if (handled && [inState isMemberOfClass:[InputStateInputting class]] && !input.isShiftHold && !input.isControlHold && (input.isCursorBackward || input.isCursorForward || input.isHome || input.isEnd || input.emacsKey == McBopomofoEmacsKeyBackward || input.emacsKey == McBopomofoEmacsKeyForward || input.emacsKey == McBopomofoEmacsKeyHome || input.emacsKey == McBopomofoEmacsKeyEnd)) {
        [self _slothEStartLegalJobAtCursor:@"arrow"];
    }
    return handled;
}

- (BOOL)_handleInputUntimed:(KeyHandlerInput *)input state:(InputState *)inState stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    InputState *state = inState;
    UniChar charCode = input.charCode;
    McBopomofoEmacsKey emacsKey = input.emacsKey;

    // MARK: Handle Selecting Feature
    if ([state isKindOfClass:[InputStateSelectingFeature class]] ||
        [state isKindOfClass:[InputStateSelectingDateMacro class]]) {
        return [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Handle Big5 Input
    if ([state isKindOfClass:[InputStateBig5 class]]) {
        return [self _handleBig5State:state input:input stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Handle Chinese Number Input
    if ([state isKindOfClass:[InputStateNumber class]]) {
        BOOL result = [self _handleNumberState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
        if (!result) {
            InputStateNumber *numberState = (InputStateNumber *)state;
            if (!numberState.candidates.count) {
                return YES;
            }
            [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
        }
        return YES;
    }

    if ([state isKindOfClass:[InputStateIcuTransform class]]) {
        BOOL result = [self _handleIcuTansformState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
        if (!result) {
            InputStateIcuTransform *icuTransformState = (InputStateIcuTransform *)state;
            if (!icuTransformState.candidates.count) {
                return YES;
            }
            [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
        }
        return YES;
    }

    // if the inputText is empty, it's a function key combination, we ignore it
    if (!input.inputText.length) {
        return NO;
    }

    // if the composing buffer is empty and there's no reading, and there is some function key combination, we ignore it
    BOOL isFunctionKey = SlothEIsFunctionKey(input);
    if (![state isKindOfClass:[InputStateNotEmpty class]] && ![state isKindOfClass:[InputStateAssociatedPhrasesPlain class]] && !([state isKindOfClass:[InputStateAssociatedPhrases class]] && [(InputStateAssociatedPhrases *)state autoTriggered]) && isFunctionKey) {
        return NO;
    }

    // Caps Lock processing : if Caps Lock is on, temporarily disable bopomofo.
    // (McBopomofoLM: the condition is shared with _slothEKeyMayStartBuffer.)
    if (![self _slothEEnglishModeActive] && SlothECapsLockCommitsDirectly(input)) {  // v3.2c D3: English mode keeps the event's case
        // process all possible combination, we hope.
        [self clear];
        InputStateEmpty *emptyState = [[InputStateEmpty alloc] init];
        stateCallback(emptyState);

        // first commit everything in the buffer.
        if (input.isShiftHold) {
            return NO;
        }

        // if ASCII but not printable, don't use insertText:replacementRange: as many apps don't handle non-ASCII char insertions.
        if (charCode < 0x80 && !isprint(charCode)) {
            return NO;
        }

        // when shift is pressed, don't do further processing, since it outputs capital letter anyway.
        InputStateCommitting *committingState = [[InputStateCommitting alloc] initWithPoppedText:input.inputText.lowercaseString];
        stateCallback(committingState);
        stateCallback(emptyState);
        return YES;
    }

    if (input.isNumericPad && !Preferences.selectCandidateWithNumericKeypad) {
        if (!input.isLeft && !input.isRight && !input.isDown && !input.isUp && charCode != 32 && isprint(charCode)) {
            // v3.2e F1: with a plain composing buffer (no window, no marking), a keypad digit or operator is a
            // literal node in it (reading "_lit_x", as in English mode, in both modes) instead of a commit of
            // the buffer. An unfinished Zhuyin reading is kept: beep, insert nothing, commit nothing (like the
            // upstream "`" key). The v3.2c switch off = the upstream branch below.
            if ([self _slothEShiftFeatureActive] && [state isMemberOfClass:[InputStateInputting class]] && SlothEIsKeypadLiteral(charCode)) {
                if (!_bpmfReadingBuffer->isEmpty()) {
                    errorCallback();
                    return YES;
                }
                if ([self _slothEInsertLiteral:charCode]) {
                    stateCallback([self buildInputtingState]);
                    return YES;
                }
            }
            [self clear];
            InputStateEmpty *emptyState = [[InputStateEmpty alloc] init];
            stateCallback(emptyState);
            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:input.inputText.lowercaseString];
            stateCallback(committing);
            stateCallback(emptyState);
            return YES;
        }
    }

    // MARK: Handle Associated Phrases
    if ([state isKindOfClass:[InputStateAssociatedPhrasesPlain class]]) {
        BOOL result = [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
        if (result) {
            return YES;
        }
        state = [[InputStateEmpty alloc] init];
        stateCallback(state);
    }

    if ([state isKindOfClass:[InputStateAssociatedPhrases class]]) {
        BOOL result = [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
        if (result) {
            return YES;
        }
        if ([(InputStateAssociatedPhrases *)state autoTriggered]) {
            state = [self buildInputtingState];
            stateCallback(state);
        } else {
            return YES;
        }
    }

    // MARK: Handle Candidates
    if ([state isKindOfClass:[InputStateChoosingCandidate class]]) {
        return [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Handle Other States with Menu
    if ([state isKindOfClass:[InputStateSelectingDictionary class]] ||
        [state isKindOfClass:[InputStateShowingCharInfo class]] ||
        [state isKindOfClass:[InputStateCustomMenu class]]) {
        return [self _handleCandidateState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Handle Marking
    if ([state isKindOfClass:[InputStateMarking class]]) {
        InputStateMarking *marking = (InputStateMarking *)state;
        if ([self _handleMarkingState:(InputStateMarking *)state input:input stateCallback:stateCallback errorCallback:errorCallback]) {
            return YES;
        }
        state = [marking convertToInputting];
        stateCallback(state);
    }

    BOOL keyConsumedByReading = NO;
    BOOL skipBpmfHandling = input.isReservedKey || input.isControlHold;

    // McBopomofoLM v3.2c: English mode, and Shift + letter in Chinese mode: a literal in the composing buffer.
    if ([self _slothEHandleLiteralInput:input state:state stateCallback:stateCallback errorCallback:errorCallback]) {
        return YES;
    }

    // McBopomofoLM v3.1b: Space or Down on an illegal reading kept in the
    // composer opens the correction window instead of beeping.
    if ([state isKindOfClass:[InputStateInputting class]] && !_bpmfReadingBuffer->isEmpty() && !input.isShiftHold && (charCode == 32 || input.isExtraChooseCandidateKey || (input.useVerticalMode && input.isVerticalModeOnlyChooseCandidateKey)) && [self _slothEOpenTypoWindowForInput:input stateCallback:stateCallback]) {
        return YES;
    }

    // MARK: Handle BPMF Keys

    // see if it's valid BPMF reading
    bool isValidKey = _bpmfReadingBuffer->isValidKey((char)charCode);
    if (!skipBpmfHandling && isValidKey) {
        _bpmfReadingBuffer->combineKey((char)charCode);
        keyConsumedByReading = YES;

        // if we have a tone marker, we have to insert the reading to the
        // builder in other words, if we don't have a tone marker, we just
        // update the composing buffer
        if (!_bpmfReadingBuffer->hasToneMarker()) {
            stateCallback([self buildInputtingState]);
            return YES;
        }
    }

    // Issue 753
    //
    // This allows users to use tone key to change an existing reading before
    // the current cursor.
    if (_bpmfReadingBuffer->hasToneMarkerOnly() && _grid->readings().size() > 0 && _grid->cursor() > 0 && Preferences.allowChangingPriorTone) {
        size_t cursor = _grid->cursor() - 1;
        const std::string& reading = _grid->readings()[cursor];
        if (!reading.empty() && reading[0] != '_') {
            Formosa::Mandarin::BopomofoReadingBuffer tmpBuffer(_bpmfReadingBuffer->keyboardLayout());
            Formosa::Mandarin::BopomofoSyllable syllable = Formosa::Mandarin::BopomofoSyllable::FromComposedString(reading);
            std::string keys = _bpmfReadingBuffer->keyboardLayout()->keySequenceFromSyllable(syllable);
            for (char k : keys) {
                tmpBuffer.combineKey(k);
            }
            tmpBuffer.combineKey((char)charCode);
            std::string newReading = tmpBuffer.syllable().composedString();
            if (_languageModel->hasUnigrams(newReading)) {
                _bpmfReadingBuffer->clear();
                _grid->deleteReadingBeforeCursor();
                _grid->insertReading(newReading);
                [self _walk];
                InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
                stateCallback(inputting);
                return YES;
            }
        }
    }

    BOOL composeReading = isValidKey && _bpmfReadingBuffer->hasToneMarker() && !_bpmfReadingBuffer->hasToneMarkerOnly();

    // see if we have composition if Enter/Space is hit and buffer is not empty
    // this is bit-OR'ed so that the tone marker key is also taken into account
    composeReading |= (!_bpmfReadingBuffer->isEmpty() && (charCode == 32 || charCode == 13));
    if (composeReading) {
        // combine the reading
        std::string reading = _bpmfReadingBuffer->syllable().composedString();

        // see if we have a unigram for this
        if (!_languageModel->hasUnigrams(reading)) {
            errorCallback();

            if (Preferences.keepReadingUponCompositionError) {
                [self _slothEStartTypoJob:reading];  // v3.1b: score the correction window now, in the background
                stateCallback([self buildInputtingState]);
                return YES;
            }

            _bpmfReadingBuffer->clear();
            if (!_grid->length()) {
                stateCallback([[InputStateEmptyIgnoringPreviousState alloc] init]);
            } else {
                stateCallback([self buildInputtingState]);
            }
            return YES;
        }

        [self _phrasesSyncLanguageModel];  // v3.4s
        _grid->insertReading(reading);
        [self _walk];

        // get user override model suggestion
        if (_inputMode != InputModePlainBopomofo) {
            McBopomofo::UserOverrideModel::Suggestion suggestion = _userOverrideModel->suggest(_latestWalk, self.actualCandidateCursorIndex, [NSDate date].timeIntervalSince1970);
            if (!suggestion.empty()) {
                Formosa::Gramambular2::ReadingGrid::Node::OverrideType type = suggestion.forceHighScoreOverride ? Formosa::Gramambular2::ReadingGrid::Node::OverrideType::kOverrideValueWithHighScore : Formosa::Gramambular2::ReadingGrid::Node::OverrideType::kOverrideValueWithScoreFromTopUnigram;
                BOOL suggested = _grid->overrideCandidate(self.actualCandidateCursorIndex, suggestion.candidate, type);
                if (suggested) {
                    [self _corrNoteOverrideSuggestion];  // v3.4q: who chose this node
                }
                [self _walk];
            }
            if ([self _learnedApply]) {  // v3.4r: remembered picks, after the user-override model
                [self _walk];
            }
            if ([self _phrasesApply]) {  // v3.4s: user and temporary phrases kept from the decoder gate
                [self _walk];
            }
        }

        // then update the text
        _bpmfReadingBuffer->clear();

        InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
        stateCallback(inputting);

        if (_inputMode == InputModeBopomofo && Preferences.associatedPhrasesEnabled) {
            [self handleAssociatedPhraseWithState:(InputStateInputting *)inputting useVerticalMode:input.useVerticalMode stateCallback:stateCallback errorCallback:errorCallback autoTriggered:YES maxCandidateCount:2];
        } else if (_inputMode == InputModePlainBopomofo) {
            InputStateChoosingCandidate *choosingCandidates = [self _buildCandidateStateFromInputtingState:inputting useVerticalMode:input.useVerticalMode];

            if (choosingCandidates.candidates.count == 1) {
                [self clear];
                NSString *text = choosingCandidates.candidates.firstObject.value;
                NSString *candidateReading = choosingCandidates.candidates.firstObject.reading;
                InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:text];
                stateCallback(committing);

                if (!Preferences.associatedPhrasesEnabled) {
                    InputStateEmpty *empty = [[InputStateEmpty alloc] init];
                    stateCallback(empty);
                } else {
                    InputStateAssociatedPhrasesPlain *associatedPhrases = (InputStateAssociatedPhrasesPlain *)[self buildAssociatedPhrasePlainStateWithReading:candidateReading value:text useVerticalMode:input.useVerticalMode];
                    if (associatedPhrases) {
                        stateCallback(associatedPhrases);
                    } else {
                        InputStateEmpty *empty = [[InputStateEmpty alloc] init];
                        stateCallback(empty);
                    }
                }
            } else {
                stateCallback(choosingCandidates);
            }
        }

        // and tells the client that the key is consumed
        return YES;
    }

    // Indicates that the Bopomofo reading is not-empty but also not composed.
    // The only possibility for this to be true is that when the reading only
    // contains tone markers.
    if (keyConsumedByReading) {
        stateCallback([self buildInputtingState]);
        return true;
    }

    // MARK: Space and Down
    // keyCode 125 = Down, charCode 32 = Space
    if (_bpmfReadingBuffer->isEmpty() &&
        [state isKindOfClass:[InputStateNotEmpty class]] && (input.isExtraChooseCandidateKey || charCode == 32 || (input.useVerticalMode && (input.isVerticalModeOnlyChooseCandidateKey)))) {
        if (charCode == 32) {
            // if the spacebar is NOT set to be a selection key
            if (input.isShiftHold || !Preferences.chooseCandidateUsingSpace) {
                if (_grid->cursor() >= _grid->length()) {
                    NSString *composingBuffer = ((InputStateNotEmpty *)state).composingBuffer;
                    [self _learnedCaptureCommitNotes];  // v3.4r (Sol r54): committed before clear() runs
                    if (composingBuffer.length) {
                        InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:composingBuffer];
                        stateCallback(committing);
                    }
                    [self clear];
                    InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:@" "];
                    stateCallback(committing);
                    InputStateEmpty *empty = [[InputStateEmpty alloc] init];
                    stateCallback(empty);
                } else if (_languageModel->hasUnigrams(" ")) {
                    _grid->insertReading(" ");
                    [self _walk];
                    InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
                    stateCallback(inputting);
                }
                return YES;
            }
        }

        size_t originalCursorIndex = _grid->cursor();

        // Note: When the cursor is at the end of the composing buffer and the
        // preference that make McBopomofo be like MS Bopomofo are on, the
        // cursor should be moved to the begin of the last character.
        if (originalCursorIndex == _grid->length() && Preferences.selectPhraseAfterCursorAsCandidate && Preferences.moveCursorAfterSelectingCandidate) {
            _grid->setCursor(originalCursorIndex - 1);
        }
        InputStateChoosingCandidate *choosingCandidates = [self _buildCandidateStateFromInputtingState:(InputStateInputting *)[self buildInputtingState] useVerticalMode:input.useVerticalMode withCorrectionEntry:YES];
        choosingCandidates.originalCursorIndex = originalCursorIndex;
        stateCallback(choosingCandidates);
        return YES;
    }

    // MARK: Esc
    if (charCode == 27) {
        return [self _handleEscWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Tab
    if (input.isTab) {
        return [self _handleTabState:state shiftIsHold:input.isShiftHold stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Cursor backward
    if (input.isCursorBackward || emacsKey == McBopomofoEmacsKeyBackward) {
        return [self _handleBackwardWithState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK:  Cursor forward
    if (input.isCursorForward || emacsKey == McBopomofoEmacsKeyForward) {
        return [self _handleForwardWithState:state input:input stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Home
    if (input.isHome || emacsKey == McBopomofoEmacsKeyHome) {
        return [self _handleHomeWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: End
    if (input.isEnd || emacsKey == McBopomofoEmacsKeyEnd) {
        return [self _handleEndWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: AbsorbedArrowKey
    if (input.isAbsorbedArrowKey || input.isExtraChooseCandidateKey) {
        return [self _handleAbsorbedArrowKeyWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Backspace
    if (charCode == 8) {
        return [self _handleBackspaceWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Delete
    if (input.isDelete || emacsKey == McBopomofoEmacsKeyDelete) {
        return [self _handleDeleteWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Enter
    if (charCode == 13) {
        if (_inputMode == InputModeBopomofo && input.isControlHold) {
            NSString *string = @"";
            if (Preferences.controlEnterOutput == ControlEnterOutputOff) {
                errorCallback();
                return YES;
            }
            switch (Preferences.controlEnterOutput) {
            case ControlEnterOutputBpmfReading:
                string = [self _currentBpmfReading];
                break;
            case ControlEnterOutputHtmlRuby:
                string = [self _currentHtmlRuby];
                break;
            case ControlEnterOutputBrailleUnicode:
                string = [self _currentBraille:BrailleTypeUnicode];
                break;
            case ControlEnterOutputBrailleAscii:
                string = [self _currentBraille:BrailleTypeAscii];
                break;
            case ControlEnterOutputHanyuPinyin:
                string = [self _currentHanyuPinyin];
                break;
            default:
                break;
            }
            [self clear];

            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:string];
            stateCallback(committing);
            InputStateEmpty *empty = [[InputStateEmpty alloc] init];
            stateCallback(empty);
            return YES;
        }
        if (Preferences.shiftEnterEnabled && _inputMode == InputModeBopomofo && input.isShiftHold && ![self _slothEEnglishModeActive] &&
            [state isKindOfClass:[InputStateInputting class]]) {
            return [self handleAssociatedPhraseWithState:(InputStateInputting *)state useVerticalMode:input.useVerticalMode stateCallback:stateCallback errorCallback:errorCallback autoTriggered:NO maxCandidateCount:0];
        }
        return [self _handleEnterWithState:state stateCallback:stateCallback errorCallback:errorCallback];
    }

    // MARK: Enter Big5 code mode
    if (input.isControlHold && (charCode == '`')) {
        if (Preferences.big5InputEnabled) {
            [self clear];
            if ([state isKindOfClass:[InputStateInputting class]]) {
                InputStateInputting *current = (InputStateInputting *)state;
                NSString *composingBuffer = current.composingBuffer;
                InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:composingBuffer];
                stateCallback(committing);
            }
            InputStateBig5 *big5 = [[InputStateBig5 alloc] initWithCode:@""];
            stateCallback(big5);
            return YES;
        }
    }

    if (input.isControlHold && (input.keyCode == 42)) {
        [self clear];
        if ([state isKindOfClass:[InputStateInputting class]]) {
            InputStateInputting *current = (InputStateInputting *)state;
            NSString *composingBuffer = current.composingBuffer;
            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:composingBuffer];
            stateCallback(committing);
        }
        InputStateSelectingFeature *selecting = [[InputStateSelectingFeature alloc] init];
        stateCallback(selecting);
        return YES;
    }

    // MARK: Punctuation list
    if ((char)charCode == '`' && !(input.isControlHold || input.isCommandHold || input.isOptionHold)) {
        if (_languageModel->hasUnigrams("_punctuation_list")) {
            if (_bpmfReadingBuffer->isEmpty()) {
                _grid->insertReading("_punctuation_list");
                [self _walk];
                size_t originalCursorIndex = _grid->cursor();
                if (Preferences.selectPhraseAfterCursorAsCandidate) {
                    _grid->setCursor(originalCursorIndex - 1);
                }
                InputStateChoosingCandidate *choosingCandidate = [self _buildCandidateStateFromInputtingState:(InputStateInputting *)[self buildInputtingState] useVerticalMode:input.useVerticalMode];
                InputChoosingPunctuationList *choosingPunctuationList = [[InputChoosingPunctuationList alloc] initWithChoosingCandidate:choosingCandidate];
                choosingPunctuationList.originalCursorIndex = originalCursorIndex;
                stateCallback(choosingPunctuationList);
            } else { // If there is still unfinished bpmf reading, ignore the punctuation
                errorCallback();
            }
            return YES;
        }
    }

    // MARK: Punctuation
    // if nothing is matched, see if it's a punctuation key for current layout.

    std::string punctuationNamePrefix;
    if (input.isControlHold) {
        punctuationNamePrefix = "_ctrl_punctuation_";
    } else if (Preferences.halfWidthPunctuationEnabled) {
        punctuationNamePrefix = "_half_punctuation_";
    } else {
        punctuationNamePrefix = "_punctuation_";
    }
    std::string layout = [self _currentLayout];
    std::string customPunctuation = punctuationNamePrefix + layout + std::string(1, (char)charCode);
    if ([self _handlePunctuation:customPunctuation state:state usingVerticalMode:input.useVerticalMode stateCallback:stateCallback errorCallback:errorCallback]) {
        return YES;
    }

    // if nothing is matched, see if it's a punctuation key.
    std::string punctuation = punctuationNamePrefix + std::string(1, (char)charCode);
    if ([self _handlePunctuation:punctuation state:state usingVerticalMode:input.useVerticalMode stateCallback:stateCallback errorCallback:errorCallback]) {
        return YES;
    }

    if ((char)charCode >= 'A' && (char)charCode <= 'Z') {
        if (Preferences.letterBehavior == 1) {
            std::string letter = std::string("_letter_") + std::string(1, (char)charCode);
            if ([self _handlePunctuation:letter state:state usingVerticalMode:input.useVerticalMode stateCallback:stateCallback errorCallback:errorCallback]) {
                return YES;
            }
        } else {
            if ([state isKindOfClass:[InputStateNotEmpty class]]) {
                [self clear];
                InputStateEmpty *empty = [[InputStateEmpty alloc] init];
                stateCallback(empty);
                state = empty;
            }
        }
    }

    // still nothing, then we update the composing buffer (some app has
    // strange behavior if we don't do this, "thinking" the key is not
    // actually consumed)
    if ([state isKindOfClass:[InputStateNotEmpty class]] || !_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
        stateCallback(state);
        return YES;
    }

    return NO;
}

- (BOOL)_handleTabState:(InputState *)state shiftIsHold:(BOOL)shiftIsHold stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (!_grid->length()) {
        return NO;
    }

    if (![state isKindOfClass:[InputStateInputting class]]) {
        errorCallback();
        return YES;
    }

    if (!_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
        return YES;
    }

    InputStateChoosingCandidate *candidateState = [self _buildCandidateStateFromInputtingState:(InputStateInputting *)[self buildInputtingState] useVerticalMode:NO];
    NSArray *candidates = candidateState.candidates;
    if (candidates.count == 0) {
        errorCallback();
        return YES;
    }

    auto nodeIter = _latestWalk.findNodeAt(self.actualCandidateCursorIndex);
    if (nodeIter == _latestWalk.nodes.cend()) {
        // Shouldn't happen.
        errorCallback();
        return true;
    }
    Formosa::Gramambular2::ReadingGrid::NodePtr currentNode = *nodeIter;

    size_t currentIndex = 0;
    if (!currentNode->isOverridden()) {
        // If the user never selects a candidate for the node, we start from the
        // first candidate, so the user has a chance to use the unigram with two or
        // more characters when type the tab key for the first time.
        //
        // In other words, if a user type two BPMF readings, but the score of seeing
        // them as two unigrams is higher than a phrase with two characters, the
        // user can just use the longer phrase by typing the tab key.
        InputStateCandidate *candidate = candidates[0];
        if (currentNode->reading() == candidate.reading.UTF8String && currentNode->value() == candidate.value.UTF8String) {
            // If the first candidate is the value of the current node, we use next
            // one.
            if (shiftIsHold) {
                currentIndex = candidates.count - 1;
            } else {
                currentIndex = 1;
            }
        }
    } else {
        for (InputStateCandidate *candidate : candidates) {
            if (currentNode->reading() == candidate.reading.UTF8String && currentNode->value() == candidate.value.UTF8String) {
                if (shiftIsHold) {
                    currentIndex == 0 ? currentIndex = candidates.count - 1 : currentIndex--;
                } else {
                    currentIndex++;
                }
                break;
            }
            currentIndex++;
        }
    }

    if (currentIndex >= candidates.count) {
        currentIndex = 0;
    }

    InputStateCandidate *candidate = candidates[currentIndex];
    size_t originalCursorIndex = _grid->cursor();
    _corrPickWindow = @"tab";  // v3.4q
    _learnedSkipPick = YES;    // v3.4r: Tab steps through candidates; only window picks are remembered
    [self fixNodeWithReading:candidate.reading value:candidate.value originalCursorIndex:originalCursorIndex useMoveCursorAfterSelectionSetting:NO];
    _learnedSkipPick = NO;
    _corrPickWindow = nil;
    InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
    stateCallback(inputting);
    return YES;
}

- (BOOL)_handleEscWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    BOOL escToClearInputBufferEnabled = Preferences.escToCleanInputBuffer;

    if (escToClearInputBufferEnabled) {
        // if the option is enabled, we clear everything including the composing
        // buffer, walked nodes and the reading.
        [self clear];
        InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
        stateCallback(empty);
    } else {
        // if reading is not empty, we cancel the reading; Apple's built-in
        // Zhuyin (and the erstwhile Hanin) has a default option that Esc
        // "cancels" the current composed character and revert it to
        // Bopomofo reading, in odds with the expectation of users from
        // other platforms

        if (!_bpmfReadingBuffer->isEmpty()) {
            _bpmfReadingBuffer->clear();
            if (!_grid->length()) {
                InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
                stateCallback(empty);
            } else {
                InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
                stateCallback(inputting);
            }
        }
    }
    return YES;
}

- (BOOL)_handleBackwardWithState:(InputState *)state input:(KeyHandlerInput *)input stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (!_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
        stateCallback(state);
        return YES;
    }

    InputStateInputting *currentState = (InputStateInputting *)state;

    if (input.isShiftHold) {
        // Shift + left
        if (currentState.cursorIndex > 0) {
            if (Preferences.bopomofoFontAnnotationSupportEnabled) {
                currentState = [self _inputtingStateWithMarkingStateUnsupportedTooltip:currentState];
                errorCallback();
                stateCallback(currentState);
            } else {
                NSInteger previousPosition = [currentState.composingBuffer previousUtf16PositionFor:currentState.cursorIndex];
                InputStateMarking *marking = [[InputStateMarking alloc] initWithComposingBuffer:currentState.composingBuffer cursorIndex:currentState.cursorIndex markerIndex:previousPosition readings:[self _currentReadings]];
                marking.tooltipForInputting = currentState.tooltip;
                stateCallback(marking);
            }
        } else {
            errorCallback();
            stateCallback(state);
        }
    } else {
        if (_grid->cursor() > 0) {
            _grid->setCursor(_grid->cursor() - 1);
            InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
            stateCallback(inputting);
        } else {
            errorCallback();
            stateCallback(state);
        }
    }
    return YES;
}

- (BOOL)_handleForwardWithState:(InputState *)state input:(KeyHandlerInput *)input stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (!_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
        stateCallback(state);
        return YES;
    }

    InputStateInputting *currentState = (InputStateInputting *)state;

    if (input.isShiftHold) {
        // Shift + Right
        if (currentState.cursorIndex < currentState.composingBuffer.length) {
            if (Preferences.bopomofoFontAnnotationSupportEnabled) {
                currentState = [self _inputtingStateWithMarkingStateUnsupportedTooltip:currentState];
                errorCallback();
                stateCallback(currentState);
            } else {
                NSInteger nextPosition = [currentState.composingBuffer nextUtf16PositionFor:currentState.cursorIndex];
                InputStateMarking *marking = [[InputStateMarking alloc] initWithComposingBuffer:currentState.composingBuffer cursorIndex:currentState.cursorIndex markerIndex:nextPosition readings:[self _currentReadings]];
                marking.tooltipForInputting = currentState.tooltip;
                stateCallback(marking);
            }
        } else {
            errorCallback();
            stateCallback(state);
        }
    } else {
        if (_grid->cursor() < _grid->length()) {
            _grid->setCursor(_grid->cursor() + 1);
            InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
            stateCallback(inputting);
        } else {
            errorCallback();
            stateCallback(state);
        }
    }

    return YES;
}

- (BOOL)_handleHomeWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (!_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
        stateCallback(state);
        return YES;
    }

    if (_grid->cursor()) {
        _grid->setCursor(0);
        InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
        stateCallback(inputting);
    } else {
        errorCallback();
        stateCallback(state);
    }

    return YES;
}

- (BOOL)_handleEndWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (!_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
        stateCallback(state);
        return YES;
    }

    if (_grid->cursor() != _grid->length()) {
        _grid->setCursor(_grid->length());
        InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
        stateCallback(inputting);
    } else {
        errorCallback();
        stateCallback(state);
    }

    return YES;
}

- (BOOL)_handleAbsorbedArrowKeyWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (!_bpmfReadingBuffer->isEmpty()) {
        errorCallback();
    }
    stateCallback(state);
    return YES;
}

- (BOOL)_handleBackspaceWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (_bpmfReadingBuffer->hasToneMarkerOnly()) {
        _bpmfReadingBuffer->clear();
    } else if (_bpmfReadingBuffer->isEmpty()) {
        if (_grid->cursor()) {
            [self _corrNoteDeleteKey:@"backspace" position:_grid->cursor() - 1];  // v3.4q
            [self _phrasesNoteBackspaceAt:_grid->cursor() - 1];  // v3.4s
            _grid->deleteReadingBeforeCursor();
            [self _walk];
        } else {
            errorCallback();
            stateCallback(state);
            return YES;
        }
    } else {
        _bpmfReadingBuffer->backspace();
    }

    if (_bpmfReadingBuffer->isEmpty() && !_grid->length()) {
        InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
        stateCallback(empty);
    } else {
        InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
        stateCallback(inputting);
    }
    return YES;
}

- (BOOL)_handleDeleteWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    if (_bpmfReadingBuffer->isEmpty()) {
        if (_grid->cursor() != _grid->length()) {
            [self _corrNoteDeleteKey:@"delete" position:_grid->cursor()];  // v3.4q
            _grid->deleteReadingAfterCursor();
            [self _walk];
            InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
            if (!inputting.composingBuffer.length) {
                InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
                stateCallback(empty);
            } else {
                stateCallback(inputting);
            }
        } else {
            errorCallback();
            stateCallback(state);
        }
    } else {
        errorCallback();
        stateCallback(state);
    }

    return YES;
}

- (NSString *)_currentBpmfReading
{
    NSArray *readings = [self _currentReadings];
    NSString *composingBuffer = [readings componentsJoinedByString:@"-"];
    return composingBuffer;
}

- (NSString *)_currentHtmlRuby
{
    std::string composed;
    for (const auto& node : _latestWalk.nodes) {
        std::string key = node->reading();
        std::replace(key.begin(), key.end(), '-', ' ');
        std::string value = node->value();

        // If a key starts with underscore, it is usually for a punctuation or a
        // symbol but not a Bopomofo reading, so we just ignore such case.
        if (key.rfind(std::string("_"), 0) == 0) {
            composed += value;
        } else {
            composed += "<ruby>";
            composed += value;
            composed += "<rp>(</rp><rt>" + key + "</rt><rp>)</rp>";
            composed += "</ruby>";
        }
    }
    return [NSString stringWithUTF8String:composed.c_str()];
}

- (NSString *)_currentBraille:(BrailleType)type
{
    NSMutableString *composingBuffer = [[NSMutableString alloc] init];
    for (const auto& node : _latestWalk.nodes) {
        std::string value = node->currentUnigram().value();
        std::string reading = node->reading();
        if (reading[0] == '_') {
            NSString *punctuation = [[NSString alloc] initWithUTF8String:value.c_str()];
            NSString *converted = [BopomofoBrailleConverter convertFromBopomofo:punctuation type:type];
            [composingBuffer appendString:converted];
        } else {
            std::string delimiter = "-";
            size_t pos = 0;
            std::string token;
            while ((pos = reading.find(delimiter)) != std::string::npos) {
                token = reading.substr(0, pos);
                NSString *tokenString = [[NSString alloc] initWithUTF8String:token.c_str()];
                NSString *converted = [BopomofoBrailleConverter convertFromBopomofo:tokenString type:type];
                [composingBuffer appendString:converted];
                reading.erase(0, pos + delimiter.length());
            }
            NSString *tokenString = [[NSString alloc] initWithUTF8String:reading.c_str()];
            NSString *converted = [BopomofoBrailleConverter convertFromBopomofo:tokenString type:type];
            [composingBuffer appendString:converted];
        }
    }
    return composingBuffer;
}

- (NSString *)_currentHanyuPinyin
{
    NSMutableArray *array = [[NSMutableArray alloc] init];
    for (const auto& node : _latestWalk.nodes) {
        std::string key = node->reading();
        std::string value = node->value();

        if (key.rfind(std::string("_"), 0) == 0) {
            [array addObject:[NSString stringWithUTF8String:value.c_str()]];
        } else {
            size_t start = 0, end;
            std::string delimiter = "-";
            while ((end = key.find(delimiter, start)) != std::string::npos) {
                auto component = key.substr(start, end - start);
                Formosa::Mandarin::BopomofoSyllable syllable = Formosa::Mandarin::BopomofoSyllable::FromComposedString(component);
                std::string hanyuPinyin = syllable.HanyuPinyinString(false, false);
                [array addObject:[NSString stringWithUTF8String:hanyuPinyin.c_str()]];
                start = end + 1;
            }
            auto component = key.substr(start);
            Formosa::Mandarin::BopomofoSyllable syllable = Formosa::Mandarin::BopomofoSyllable::FromComposedString(component);
            std::string hanyuPinyin = syllable.HanyuPinyinString(false, false);
            [array addObject:[NSString stringWithUTF8String:hanyuPinyin.c_str()]];
        }
    }
    return [array componentsJoinedByString:@""];
}

- (BOOL)_handleEnterWithState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![state isKindOfClass:[InputStateInputting class]]) {
        return NO;
    }

    [self clear];

    InputStateInputting *current = (InputStateInputting *)state;
    NSString *composingBuffer = current.composingBuffer;
    InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:composingBuffer];
    stateCallback(committing);
    InputStateEmpty *empty = [[InputStateEmpty alloc] init];
    stateCallback(empty);
    return YES;
}

- (BOOL)_handlePunctuation:(std::string)customPunctuation state:(InputState *)state usingVerticalMode:(BOOL)useVerticalMode stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (!_languageModel->hasUnigrams(customPunctuation)) {
        return NO;
    }

    if (Preferences.repeatedPunctuationToSelectCandidateEnabled) {
        size_t prefixCursorIndex = _grid->cursor();
        size_t actualPrefixCursorIndex = prefixCursorIndex > 0 ? prefixCursorIndex - 1 : 0;
        size_t accumulatedCursor = 0;
        auto nodeIter = _latestWalk.findNodeAt(actualPrefixCursorIndex, &accumulatedCursor);
        if (nodeIter != _latestWalk.nodes.cend()) {
            Formosa::Gramambular2::ReadingGrid::NodePtr currentNode = *nodeIter;
            if (currentNode != nullptr && currentNode->reading() == customPunctuation) {
                auto candidates = _grid->candidatesAt(actualPrefixCursorIndex);
                if (candidates.size() > 1) {
                    if (Preferences.selectPhraseAfterCursorAsCandidate) {
                        _grid->setCursor(actualPrefixCursorIndex);
                    }
                    [self _handleTabState:state shiftIsHold:NO stateCallback:stateCallback errorCallback:errorCallback];
                    _grid->setCursor(prefixCursorIndex);
                    stateCallback([self buildInputtingState]);
                    return YES;
                }
            }
        }
    }

    if (_bpmfReadingBuffer->isEmpty()) {
        _grid->insertReading(customPunctuation);
        [self _walk];
    } else { // If there is still unfinished bpmf reading, ignore the punctuation
        errorCallback();
        stateCallback(state);
        return YES;
    }

    InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
    stateCallback(inputting);

    if (_inputMode == InputModeBopomofo && Preferences.associatedPhrasesEnabled) {
        [self handleAssociatedPhraseWithState:(InputStateInputting *)inputting useVerticalMode:useVerticalMode stateCallback:stateCallback errorCallback:errorCallback autoTriggered:YES maxCandidateCount:0];
    } else if (_inputMode == InputModePlainBopomofo && _bpmfReadingBuffer->isEmpty()) {
        InputStateChoosingCandidate *candidateState = [self _buildCandidateStateFromInputtingState:(InputStateInputting *)[self buildInputtingState] useVerticalMode:useVerticalMode];

        if (candidateState.candidates.count == 1) {
            [self clear];
            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:candidateState.candidates.firstObject.value];
            stateCallback(committing);
            InputStateEmpty *empty = [[InputStateEmpty alloc] init];
            stateCallback(empty);
        } else {
            stateCallback(candidateState);
        }
    }
    return YES;
}

- (BOOL)_handleMarkingState:(InputStateMarking *)state
                      input:(KeyHandlerInput *)input
              stateCallback:(void (^)(InputState *))stateCallback
              errorCallback:(void (^)(void))errorCallback
{
    UniChar charCode = input.charCode;

    if (charCode == 27) {
        InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
        stateCallback(inputting);
        return YES;
    }

    // Enter
    if (charCode == 13) {
        if (![self.delegate keyHandler:self didRequestWriteUserPhraseWithState:state]) {
            errorCallback();
            return YES;
        }
        InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
        stateCallback(inputting);
        return YES;
    }

    // Dictionary look up
    if ([input.inputText isEqualToString:@"?"]) {
        if (state.markedRange.length > 0) {
            InputStateSelectingDictionary *newState = [[InputStateSelectingDictionary alloc] initWithPreviousState:state selectedString:state.selectedText selectedIndex:0];
            stateCallback(newState);
            return YES;
        }
    }

    // Shift + left
    if ((input.isCursorBackward || input.emacsKey == McBopomofoEmacsKeyBackward)
        && (input.isShiftHold)) {
        NSUInteger index = state.markerIndex;
        if (index > 0) {
            index = [state.composingBuffer previousUtf16PositionFor:index];
            InputStateMarking *marking = [[InputStateMarking alloc] initWithComposingBuffer:state.composingBuffer cursorIndex:state.cursorIndex markerIndex:index readings:state.readings];
            marking.tooltipForInputting = state.tooltipForInputting;

            if (marking.markedRange.length == 0) {
                InputState *inputting = [marking convertToInputting];
                stateCallback(inputting);
            } else {
                stateCallback(marking);
            }
        } else {
            errorCallback();
            stateCallback(state);
        }
        return YES;
    }

    // Shift + Right
    if ((input.isCursorForward || input.emacsKey == McBopomofoEmacsKeyForward)
        && (input.isShiftHold)) {
        NSUInteger index = state.markerIndex;
        if (index < state.composingBuffer.length) {
            index = [state.composingBuffer nextUtf16PositionFor:index];
            InputStateMarking *marking = [[InputStateMarking alloc] initWithComposingBuffer:state.composingBuffer cursorIndex:state.cursorIndex markerIndex:index readings:state.readings];
            marking.tooltipForInputting = state.tooltipForInputting;
            if (marking.markedRange.length == 0) {
                InputState *inputting = [marking convertToInputting];
                stateCallback(inputting);
            } else {
                stateCallback(marking);
            }
        } else {
            errorCallback();
            stateCallback(state);
        }
        return YES;
    }
    return NO;
}

- (BOOL)_handleCandidateState:(InputState *)state
                        input:(KeyHandlerInput *)input
                stateCallback:(void (^)(InputState *))stateCallback
                errorCallback:(void (^)(void))errorCallback;
{
    NSString *inputText = input.inputText;
    UniChar charCode = input.charCode;
    VTCandidateController *gCurrentCandidateController = [self.delegate candidateControllerForKeyHandler:self];

    // McBopomofoLM v3.1b correction window: Esc / Backspace / Delete close it
    // and keep the illegal reading; cursor moves, +/- and ? do not apply.
    BOOL typoWindow = [state isKindOfClass:[InputStateChoosingTypoCorrection class]];
    if (typoWindow && (charCode == 27 || charCode == 8 || input.isDelete)) {
        [self _slothENoteTypoClosed:@"esc"];
        [self _slothECancelTypoJob:NO];
        stateCallback([self buildInputtingState]);
        return YES;
    }

    if ([state isKindOfClass:[InputStateAssociatedPhrases class]] &&
        [(InputStateAssociatedPhrases *)state autoTriggered]
        ) {
        if (input.isTab) {
            InputStateAssociatedPhrases *exapneded = [(InputStateAssociatedPhrases *)state toggleWithAutoTriggered:NO];
            stateCallback(exapneded);
            return YES;
        }
        if (input.isShiftHold && (charCode == 13 || input.isEnter)) {
            [self.delegate keyHandler:self didSelectCandidateAtIndex:gCurrentCandidateController.selectedCandidateIndex candidateController:gCurrentCandidateController];
            return YES;
        }
        return NO;
    }


    if ([state isKindOfClass:[InputChoosingPunctuationList class]]) {
        if ([input.inputText isEqualToString:@"`"]) {
            if (Preferences.selectPhraseAfterCursorAsCandidate) {
                _grid->deleteReadingAfterCursor();
            } else {
                _grid->deleteReadingBeforeCursor();
            }
            [self _walk];
            if (_grid->length()) {
                [self handleForceCommitWithStateCallback:stateCallback];
            } else {
                InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
                stateCallback(empty);
            }
            InputStateSelectingFeature *selectingFeature = [[InputStateSelectingFeature alloc] init];
            stateCallback(selectingFeature);
            return YES;
        }

        std::string key = "_punctuation_list_" + std::string(input.inputText.UTF8String);
        if (_languageModel->hasUnigrams(key)) {
            if (Preferences.selectPhraseAfterCursorAsCandidate) {
                _grid->deleteReadingAfterCursor();
            } else {
                _grid->deleteReadingBeforeCursor();
            }
            _grid->insertReading(key);
            [self _walk];
            if (_inputMode == InputModePlainBopomofo) {
                InputStateChoosingCandidate *candidateState = [self _buildCandidateStateFromInputtingState:(InputStateInputting *)[self buildInputtingState] useVerticalMode:input.useVerticalMode];
                if (candidateState.candidates.count == 1) {
                    [self clear];
                    InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:candidateState.candidates.firstObject.value];
                    stateCallback(committing);
                    InputStateEmpty *empty = [[InputStateEmpty alloc] init];
                    stateCallback(empty);
                } else {
                    stateCallback(candidateState);
                }
            } else {
                InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
                stateCallback(inputting);
            }
            return YES;
        }
    }

    BOOL cancelCandidateKey = (charCode == 27) || (charCode == 8) || input.isDelete;

    BOOL isCursorMovingLeft = NO;
    BOOL isCursorMovingRight = NO;

    if ([state isKindOfClass:[InputChoosingPunctuationList class]] || typoWindow) {
        // Not allowed to move the cursor in the punctuation list mode.
        isCursorMovingLeft = NO;
        isCursorMovingRight = NO;
    } else if (input.isShiftHold) {
        isCursorMovingLeft = input.isLeft;
        isCursorMovingRight = input.isRight;
    } else {
        switch (Preferences.allowMovingCursorWhenChoosingCandidates) {
        case MovingCursorKeyUseJK:
            isCursorMovingLeft = [input.inputText isEqualToString:@"j"];
            isCursorMovingRight = [input.inputText isEqualToString:@"k"];
            break;
        case MovingCursorKeyUseHL:
            isCursorMovingLeft = [input.inputText isEqualToString:@"h"];
            isCursorMovingRight = [input.inputText isEqualToString:@"l"];
            break;
        default:
            break;
        }
    }

    if ([state isKindOfClass:[InputStateChoosingCandidate class]] && (isCursorMovingLeft || isCursorMovingRight)) {
        if (isCursorMovingLeft) {
            size_t cursor = _grid->cursor();
            if (cursor > 0) {
                cursor--;
                _grid->setCursor(cursor);
            } else {
                errorCallback();
                return YES;
            }
        } else if (isCursorMovingRight) {
            size_t cursor = _grid->cursor();
            if (cursor < _grid->length()) {
                cursor++;
                _grid->setCursor(cursor);
            } else {
                errorCallback();
                return YES;
            }
        }
        InputState *newState = [self _buildCandidateStateFromInputtingState:(InputStateInputting *)[self buildInputtingState] useVerticalMode:[(InputStateChoosingCandidate *)state useVerticalMode] withCorrectionEntry:YES];
        stateCallback(newState);
        return YES;
    }

    NSArray *invalidPrefixArray = @[
        @"_half_punctuation_",
        @"_ctrl_punctuation_",
        @"_letter_",
        @"_number_",
        @"_punctuation_",
    ];

    if (_inputMode == InputModeBopomofo && [state isKindOfClass:[InputStateChoosingCandidate class]] && !typoWindow) {
        BOOL isPlusKey = [input.inputText isEqualToString:@"="] || [input.inputText isEqualToString:@"+"];
        BOOL isMinusKey = [input.inputText isEqualToString:@"-"] || [input.inputText isEqualToString:@"_"];
        if (isPlusKey || isMinusKey) {
            InputStateChoosingCandidate *currentState = (InputStateChoosingCandidate *)state;
            NSInteger index = gCurrentCandidateController.selectedCandidateIndex;
            InputStateCandidate *candidate = currentState.candidates[index];
            NSString *reading = candidate.reading;
            if (candidate.isLegalTypoEntry) {  // v3.2b: not a phrase of the language model
                errorCallback();
                return YES;
            }

            // The vlalue of a candidate might be an expanced input macro, and
            // we should not let the users to boost or exclude such candidates.
            //
            // In other words, we should forbid the candidates whose value
            // is not equal to the raw value.
            if (![candidate.value isEqualToString:candidate.rawValue]) {
                return YES;
            }

            for (NSString *invalidPrefix in invalidPrefixArray) {
                if ([reading hasPrefix:invalidPrefix]) {
                    errorCallback();
                    return YES;
                }
            }
            if ([reading containsString:@"-"] == NO) {
                errorCallback();
                return YES;
            }

            __weak __typeof__(self) weakSelf = self;
            NSMutableArray *entries = [[NSMutableArray alloc] init];
            NSString *title = @"";
            if (isPlusKey) {
                void (^callback)(void) = ^{
                    __strong __typeof(weakSelf) strongSelf = weakSelf;
                    if (!strongSelf) {
                        return;
                    }
                    [strongSelf.delegate keyHandler:strongSelf didRequestBoostScoreForPhrase:candidate.value reading:reading];
                    [strongSelf.delegate keyHandlerDidRequestReloadLanguageModel:strongSelf];
                    [strongSelf _walk];
                    InputStateInputting *inputting = (InputStateInputting *)[strongSelf buildInputtingState];
                    stateCallback(inputting);
                };
                InputStateCustomMenuEntry *boost = [[InputStateCustomMenuEntry alloc] initWithTitle:NSLocalizedString(@"Boost", @"") callback: callback];
                [entries addObject:boost];
                title = [NSString stringWithFormat:NSLocalizedString(@"Do you want to boost the score of the phrase \"%@\"?", @""), candidate.value];
            } else if (isMinusKey) {
                void (^callback)(void) = ^{
                    __strong __typeof(weakSelf) strongSelf = weakSelf;
                    if (!strongSelf) {
                        return;
                    }
                    [strongSelf.delegate keyHandler:strongSelf didRequestExcludePhrase:candidate.value reading:reading];
                    [strongSelf.delegate keyHandlerDidRequestReloadLanguageModel:strongSelf];
                    [strongSelf _walk];
                    InputStateInputting *inputting = (InputStateInputting *)[strongSelf buildInputtingState];
                    stateCallback(inputting);
                };
                InputStateCustomMenuEntry *exclude = [[InputStateCustomMenuEntry alloc] initWithTitle:NSLocalizedString(@"Exclude", @"") callback:callback];
                [entries addObject:exclude];
                title = [NSString stringWithFormat:NSLocalizedString(@"Do you want to exclude the phrase \"%@\"?", @""), candidate.value];
            }
            void (^cancalCallback)(void) = ^{
                stateCallback(currentState);
                gCurrentCandidateController.selectedCandidateIndex = index;
            };
            InputStateCustomMenuEntry *cancel = [[InputStateCustomMenuEntry alloc] initWithTitle:NSLocalizedString(@"Cancel", @"") callback:cancalCallback];
            [entries addObject:cancel];

            InputStateCustomMenu *confirm = [[InputStateCustomMenu alloc] initWithComposingBuffer:[currentState composingBuffer] cursorIndex:[currentState cursorIndex] title:title entries:entries previousState:currentState selectedIndex:index];
            stateCallback(confirm);
            return YES;
        }
    }

    // Handle "?" question mark
    if (_inputMode == InputModeBopomofo && [input.inputText isEqualToString:@"?"]) {
        if ([state isKindOfClass:[InputStateShowingCharInfo class]] ||
            [state isKindOfClass:[InputStateSelectingDictionary class]]) {
            cancelCandidateKey = YES;
        } else if ([state isKindOfClass:[InputStateChoosingCandidate class]] && !typoWindow) {
            InputStateChoosingCandidate *currentState = (InputStateChoosingCandidate *)state;
            NSInteger index = gCurrentCandidateController.selectedCandidateIndex;
            InputStateCandidate *candidate = currentState.candidates[index];
            NSString *reading = candidate.reading;
            if (candidate.isLegalTypoEntry) {  // v3.2b
                errorCallback();
                return YES;
            }
            for (NSString *invalidPrefix in invalidPrefixArray) {
                if ([reading hasPrefix:invalidPrefix]) {
                    errorCallback();
                    return YES;
                }
            }

            NSString *selectedPhrase = candidate.displayText;
            InputStateSelectingDictionary *newState = [[InputStateSelectingDictionary alloc] initWithPreviousState:currentState selectedString:selectedPhrase selectedIndex:index];
            stateCallback(newState);
            return YES;
        } else if ([state isKindOfClass:[InputStateAssociatedPhrases class]]) {
            if ([(InputStateAssociatedPhrases *)state autoTriggered]) {
                return NO;
            }
        }
    }

    if (cancelCandidateKey) {
        if ([state isKindOfClass:[InputStateShowingCharInfo class]]) {
            InputStateShowingCharInfo *current = (InputStateShowingCharInfo *)state;
            NSInteger selectedIndex = current.previousState.selectedIndex;
            InputStateNotEmpty *newState = current.previousState.previousState;
            stateCallback(newState);
            gCurrentCandidateController = [self.delegate candidateControllerForKeyHandler:self];
            gCurrentCandidateController.selectedCandidateIndex = selectedIndex;
        } else if ([state isKindOfClass:[InputStateSelectingDictionary class]]) {
            InputStateSelectingDictionary *current = (InputStateSelectingDictionary *)state;
            NSInteger selectedIndex = current.selectedIndex;
            InputStateNotEmpty *newState = current.previousState;
            stateCallback(newState);
            gCurrentCandidateController = [self.delegate candidateControllerForKeyHandler:self];
            gCurrentCandidateController.selectedCandidateIndex = selectedIndex;
        } else if ([state isKindOfClass:[InputStateCustomMenu class]]) {
            InputStateCustomMenu *current = (InputStateCustomMenu *)state;
            NSInteger selectedIndex = current.selectedIndex;
            InputStateNotEmpty *newState = current.previousState;
            stateCallback(newState);
            gCurrentCandidateController = [self.delegate candidateControllerForKeyHandler:self];
            gCurrentCandidateController.selectedCandidateIndex = selectedIndex;
        } else if ([state isKindOfClass:[InputStateSelectingFeature class]]) {
            [self clear];
            InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
            stateCallback(empty);
        } else if ([state isKindOfClass:[InputStateAssociatedPhrases class]]) {
            if ([(InputStateAssociatedPhrases *)state autoTriggered]) {
                return NO;
            }

            InputStateAssociatedPhrases *current = (InputStateAssociatedPhrases *)state;
            NSInteger selectedIndex = current.selectedIndex;
            InputStateNotEmpty *newState = current.previousState;
            stateCallback(newState);
            gCurrentCandidateController = [self.delegate candidateControllerForKeyHandler:self];
            gCurrentCandidateController.selectedCandidateIndex = selectedIndex;
        } else if ([state isKindOfClass:[InputStateAssociatedPhrasesPlain class]]) {
            [self clear];
            InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
            stateCallback(empty);
        } else if (_inputMode == InputModePlainBopomofo) {
            [self clear];
            InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
            stateCallback(empty);
        } else if ([state isKindOfClass:[InputChoosingPunctuationList class]]) {
            if (Preferences.selectPhraseAfterCursorAsCandidate) {
                _grid->deleteReadingAfterCursor();
            } else {
                _grid->deleteReadingBeforeCursor();
            }

            if (_grid->length() == 0) {
                [self clear];
                InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
                stateCallback(empty);
            } else {
                [self _walk];
                InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
                stateCallback(inputting);
            }
        } else if ([state isKindOfClass:[InputStateChoosingCandidate class]]) {
            size_t originalCursorIndex = ((InputStateChoosingCandidate *)state).originalCursorIndex;
            _grid->setCursor(originalCursorIndex);
            InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
            stateCallback(inputting);
        } else {
            InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
            stateCallback(inputting);
        }
        // Note:  We do not need to handle cancel key for Number Input state here.
        return YES;
    }

    if (charCode == 13 || input.isEnter) {

        if ([state isKindOfClass:[InputStateNumber class]]) {
            InputStateNumber *numberState = (InputStateNumber *)state;
            NSUInteger index = gCurrentCandidateController ? gCurrentCandidateController.selectedCandidateIndex : 0;
            NSString *candidate = [numberState.candidates objectAtIndex:index];
            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:candidate];
            stateCallback(committing);
            InputStateEmpty *empty = [[InputStateEmpty alloc] init];
            stateCallback(empty);
            return YES;
        }

        if ([state isKindOfClass:[InputStateIcuTransform class]]) {
            InputStateIcuTransform *transformState = (InputStateIcuTransform *)state;
            NSUInteger index = gCurrentCandidateController ? gCurrentCandidateController.selectedCandidateIndex : 0;
            NSString *candidate = [transformState.candidates objectAtIndex:index];
            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:candidate];
            stateCallback(committing);
            InputStateEmpty *empty = [[InputStateEmpty alloc] init];
            stateCallback(empty);
            return YES;
        }

        // Find associated phrases from the chosen candidate.

        if (Preferences.shiftEnterEnabled &&
            _inputMode == InputModeBopomofo &&
            input.isShiftHold &&
            [state isKindOfClass:[InputStateChoosingCandidate class]]) {
            InputStateChoosingCandidate *current = (InputStateChoosingCandidate *)state;
            NSInteger selectedCandidateIndex = gCurrentCandidateController.selectedCandidateIndex;
            InputStateCandidate *candidate = current.candidates[selectedCandidateIndex];
            if (candidate.isLegalTypoEntry) {  // v3.2b: no associated phrases for a reading correction
                errorCallback();
                return YES;
            }
            NSString *prefixReading = candidate.reading;
            NSString *prefixValue = candidate.value;

            BuildAssociatedPhraseParams *params = [[BuildAssociatedPhraseParams alloc] init];
            params.previousState = current;
            params.prefixCursorIndex = [self computeActualCursorIndex:current.originalCursorIndex];
            params.reading = prefixReading;
            params.value = prefixValue;
            params.candidateIndex = 0;
            params.useVerticalMode = current.useVerticalMode;
            params.autoTriggered = NO;
            InputState *newState = [self buildAssociatedPhraseStateWithParams:params];
            if (newState) {
                stateCallback(newState);
            } else {
                errorCallback();
            }
            return YES;
        }
        if ([state isKindOfClass:[InputStateAssociatedPhrasesPlain class]]) {
            [self clear];
            InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
            stateCallback(empty);
            return YES;
        }

        [self.delegate keyHandler:self didSelectCandidateAtIndex:gCurrentCandidateController.selectedCandidateIndex candidateController:gCurrentCandidateController];
        return YES;
    }

    // Handle space key
    if (charCode == 32 && [state isKindOfClass:[InputStateAssociatedPhrases class]]) {
        if ([(InputStateAssociatedPhrases *)state autoTriggered]) {
            return NO;
        }
    }

    BOOL isPageDown = NO;
    BOOL isPageUp = NO;
    isPageDown = charCode == 32 || input.isPageDown || input.emacsKey == McBopomofoEmacsKeyNextPage;
    isPageUp = input.isPageUp;
    switch (Preferences.allowMovingCursorWhenChoosingCandidates) {
    case MovingCursorKeyUseJK:
        isPageDown = isPageDown || [input.inputText isEqualToString:@"l"];
        isPageUp = isPageUp || [input.inputText isEqualToString:@"h"];
        break;
    case MovingCursorKeyUseHL:
        isPageDown = isPageDown || [input.inputText isEqualToString:@"k"];
        isPageUp = isPageUp || [input.inputText isEqualToString:@"j"];
        break;
    default:
        break;
    }

    if (isPageDown) {
        if ([state isKindOfClass:[InputStateAssociatedPhrases class]] && [(InputStateAssociatedPhrases *)state autoTriggered]) {
            return NO;
        }

        BOOL updated = [gCurrentCandidateController showNextPage];
        if (!updated) {
            errorCallback();
        }
        return YES;
    }

    if (isPageUp) {
        if ([state isKindOfClass:[InputStateAssociatedPhrases class]] && [(InputStateAssociatedPhrases *)state autoTriggered]) {
            return NO;
        }

        BOOL updated = [gCurrentCandidateController showPreviousPage];
        if (!updated) {
            errorCallback();
        }
        return YES;
    }

    NSInteger candidateCount = 0;
    if ([state conformsToProtocol:@protocol(CandidateProvider)]) {
        candidateCount = ((id<CandidateProvider>)state).candidateCount;
    }


    if (input.isLeft) {
        if ([state isKindOfClass:[InputStateAssociatedPhrases class]]) {
            if ([(InputStateAssociatedPhrases *)state autoTriggered] ) {
                if ([gCurrentCandidateController isKindOfClass:[VTHorizontalCandidateController class]]) {
                    if (gCurrentCandidateController.selectedCandidateIndex == 0) {
                        return NO;
                    }
                } else {
                    return NO;
                }
                if (input.isShiftHold) {
                    return NO;
                }
            }
        }

        if ([gCurrentCandidateController isKindOfClass:[VTHorizontalCandidateController class]]) {
            BOOL updated = [gCurrentCandidateController highlightPreviousCandidate];
            if (!updated) {
                errorCallback();
            }
        } else {
            BOOL updated = [gCurrentCandidateController showPreviousPage];
            if (!updated) {
                errorCallback();
            }
        }
        return YES;
    }

    if (input.emacsKey == McBopomofoEmacsKeyBackward) {
        BOOL updated = [gCurrentCandidateController highlightPreviousCandidate];
        if (!updated) {
            errorCallback();
        }
        return YES;
    }

    if (input.isRight) {
        if ([state isKindOfClass:[InputStateAssociatedPhrases class]]) {
            if ([(InputStateAssociatedPhrases *)state autoTriggered] ) {
                if ([gCurrentCandidateController isKindOfClass:[VTHorizontalCandidateController class]]) {
                    if (gCurrentCandidateController.selectedCandidateIndex == candidateCount - 1) {
                        return NO;
                    }
                } else {
                    return NO;
                }
                if (input.isShiftHold) {
                    return NO;
                }
            }
        }

        if ([gCurrentCandidateController isKindOfClass:[VTHorizontalCandidateController class]]) {
            BOOL updated = [gCurrentCandidateController highlightNextCandidate];
            if (!updated) {
                errorCallback();
            }
        } else {
            BOOL updated = [gCurrentCandidateController showNextPage];
            if (!updated) {
                errorCallback();
            }
        }
        return YES;
    }

    if (input.emacsKey == McBopomofoEmacsKeyForward) {
        BOOL updated = [gCurrentCandidateController highlightNextCandidate];
        if (!updated) {
            errorCallback();
        }
        return YES;
    }

    if (input.isUp) {
        if ([gCurrentCandidateController isKindOfClass:[VTHorizontalCandidateController class]]) {
            BOOL updated = [gCurrentCandidateController showPreviousPage];
            if (!updated) {
                errorCallback();
            }
        } else {
            BOOL updated = [gCurrentCandidateController highlightPreviousCandidate];
            if (!updated) {
                errorCallback();
            }
        }
        return YES;
    }

    if (input.isDown) {
        if ([gCurrentCandidateController isKindOfClass:[VTHorizontalCandidateController class]]) {
            BOOL updated = [gCurrentCandidateController showNextPage];
            if (!updated) {
                errorCallback();
            }
        } else {
            BOOL updated = [gCurrentCandidateController highlightNextCandidate];
            if (!updated) {
                errorCallback();
            }
        }
        return YES;
    }

    if (input.isHome || input.emacsKey == McBopomofoEmacsKeyHome) {
        if (gCurrentCandidateController.selectedCandidateIndex == 0) {
            errorCallback();
        } else {
            gCurrentCandidateController.selectedCandidateIndex = 0;
        }

        return YES;
    }

    if (!candidateCount) {
        return NO;
    }

    if ((input.isEnd || input.emacsKey == McBopomofoEmacsKeyEnd) && candidateCount > 0) {
        if (gCurrentCandidateController.selectedCandidateIndex == candidateCount - 1) {
            errorCallback();
        } else {
            gCurrentCandidateController.selectedCandidateIndex = candidateCount - 1;
        }
        return YES;
    }

    BOOL useInputTextIgnoringModifiers = NO;
    if ([state isKindOfClass:[InputStateAssociatedPhrasesPlain class]] ||
        [state isKindOfClass:[InputStateNumber class]] ||
        [state isKindOfClass:[InputStateIcuTransform class]]) {
        useInputTextIgnoringModifiers = YES;
    } else if ([state isKindOfClass:[InputStateAssociatedPhrases class]]) {
        useInputTextIgnoringModifiers = [(InputStateAssociatedPhrases *)state autoTriggered];
    }

    if (useInputTextIgnoringModifiers) {
        if (!input.isShiftHold) {
            return NO;
        }
    }

    NSInteger index = NSNotFound;
    NSString *match;

    if (useInputTextIgnoringModifiers) {
        match = input.inputTextIgnoringModifiers;
    } else {
        match = inputText;
    }

    for (NSUInteger j = 0, c = gCurrentCandidateController.keyLabels.count; j < c; j++) {
        VTCandidateKeyLabel *label = gCurrentCandidateController.keyLabels[j];
        if ([match compare:label.key options:NSCaseInsensitiveSearch] == NSOrderedSame) {
            index = j;
            break;
        }
    }

    if (index != NSNotFound) {
        NSUInteger candidateIndex = [gCurrentCandidateController candidateIndexAtKeyLabelIndex:index];

        if (candidateIndex != NSUIntegerMax) {
            [self.delegate keyHandler:self didSelectCandidateAtIndex:candidateIndex candidateController:gCurrentCandidateController];
            return YES;
        }
    }

    if (useInputTextIgnoringModifiers) {
        return NO;
    }

    if (_inputMode == InputModePlainBopomofo) {
        std::string layout = [self _currentLayout];
        std::string punctuationNamePrefix;
        if (input.isControlHold) {
            punctuationNamePrefix = "_ctrl_punctuation_";
        } else if (Preferences.halfWidthPunctuationEnabled) {
            punctuationNamePrefix = "_half_punctuation_";
        } else {
            punctuationNamePrefix = "_punctuation_";
        }
        std::string customPunctuation = punctuationNamePrefix + layout + std::string(1, (char)charCode);
        std::string punctuation = punctuationNamePrefix + std::string(1, (char)charCode);

        BOOL shouldAutoSelectCandidate = _bpmfReadingBuffer->isValidKey((char)charCode) || _languageModel->hasUnigrams(customPunctuation) || _languageModel->hasUnigrams(punctuation);

        if (!shouldAutoSelectCandidate && (char)charCode >= 'A' && (char)charCode <= 'Z') {
            std::string letter = std::string("_letter_") + std::string(1, (char)charCode);
            if (_languageModel->hasUnigrams(letter)) {
                shouldAutoSelectCandidate = YES;
            }
        }

        if (shouldAutoSelectCandidate) {
            NSUInteger candidateIndex = [gCurrentCandidateController candidateIndexAtKeyLabelIndex:0];
            if (candidateIndex != NSUIntegerMax) {
                [self.delegate keyHandler:self didSelectCandidateAtIndex:candidateIndex candidateController:gCurrentCandidateController];
                [self clear];
                InputStateEmptyIgnoringPreviousState *empty = [[InputStateEmptyIgnoringPreviousState alloc] init];
                stateCallback(empty);
                [self handleInput:input state:empty stateCallback:stateCallback errorCallback:errorCallback];
            }
            return YES;
        }
    }

    errorCallback();
    return YES;
}

- (NSArray<NSString *> *)_candidatesForNumberString:(NSString *)number
{
    if (number.length == 0) {
        return @[];
    }
    NSMutableArray *array = [[NSMutableArray alloc] init];
    NSArray *composedCandidateArray = [NumberInputHelper candidateForNumberString:number];
    [array addObjectsFromArray:composedCandidateArray];
    std::string key = std::string("_number_") + std::string([number UTF8String]);
    if (_languageModel->hasUnigrams(key)) {
        auto unigrams = _languageModel->getUnigrams(key);
        for (auto unigram : unigrams) {
            NSString *candidate = [[NSString alloc] initWithUTF8String:unigram.value().c_str()];
            if (![array containsObject:candidate]) {
                /// Note: Roman numbers may conflict..
                [array addObject:candidate];
            }
        }
    }
    NSArray *components = [NumberInputHelper splitWithNumberString:number];
    NSString *intPart = components[0];
    NSString *decPart = components[1];
    NSString *suzhouNumber = [SuzhouNumbers generateWithIntPart:intPart decPart:decPart unit:@"[單位]" preferInitialVertical:YES];
    [array addObject:suzhouNumber];
    return array;
}


- (NSArray<NSString *> *)_candidatesForIcuTransformString:(NSString *)string
{
    if (string.length == 0) {
        return @[];
    }

    NSArray *transforms = @[
        NSStringTransformLatinToHiragana,
        NSStringTransformLatinToKatakana,
        NSStringTransformLatinToHangul,
        NSStringTransformLatinToThai,
        NSStringTransformLatinToGreek,
        @"Latin-Cyrillic",
        NSStringTransformLatinToArabic,
        NSStringTransformLatinToHebrew,
        @"Latin-Devanagari",
    ];

    NSMutableArray *array = [[NSMutableArray alloc] init];
    for (NSString *transform in transforms) {
        NSString *transformed = [string stringByApplyingTransform:transform reverse:NO];
        if (transformed && ![transformed isEqualToString:string] && ![array containsObject:transformed ]) {
            [array addObject:transformed];
        }
    }

    return array;
}


- (BOOL)_handleNumberState:(InputState *)state
                     input:(KeyHandlerInput *)input
             stateCallback:(void (^)(InputState *))stateCallback
             errorCallback:(void (^)(void))errorCallback;
{
    InputStateNumber *numberState = (InputStateNumber *)state;
    UniChar charCode = input.charCode;
    BOOL cancelKey = (charCode == 27);
    if (cancelKey) {
        InputStateEmpty *empty = [[InputStateEmpty alloc] init];
        stateCallback(empty);
        return YES;
    }
    if ((charCode == 8) || input.isDelete) {
        NSString *number = numberState.number;
        if (number.length > 0) {
            number = [number substringToIndex:number.length - 1];
        } else {
            errorCallback();
            return YES;
        }

        NSArray *candidates = [self _candidatesForNumberString:number];
        InputStateNumber *newState = [[InputStateNumber alloc] initWithNumber:number candidates:candidates];
        stateCallback(newState);
        return YES;
    }

    if (charCode >= '0' && charCode <= '9') {
        if (numberState.number.length > 20) {
            errorCallback();
            return YES;
        }

        NSString *appended = [NSString stringWithFormat:@"%@%c",
            numberState.number,
            charCode];
        NSArray *candidates = [self _candidatesForNumberString:appended];
        InputStateNumber *newState = [[InputStateNumber alloc] initWithNumber:appended candidates:candidates];
        stateCallback(newState);
        return YES;
    } else if (charCode == '.') {
        if ([numberState.number containsString:@"."]) {
            errorCallback();
            return YES;
        }
        if (numberState.number.length == 0 || numberState.number.length > 20) {
            errorCallback();
            return YES;
        }

        NSString *appended = [NSString stringWithFormat:@"%@%c",
            numberState.number,
            charCode];
        NSArray *candidates = [self _candidatesForNumberString:appended];
        InputStateNumber *newState = [[InputStateNumber alloc] initWithNumber:appended candidates:candidates];
        stateCallback(newState);
        return YES;
    }
    return NO;
}

- (BOOL)_handleIcuTansformState:(InputState *)state
                     input:(KeyHandlerInput *)input
             stateCallback:(void (^)(InputState *))stateCallback
             errorCallback:(void (^)(void))errorCallback
{
    InputStateIcuTransform *icuTransformState = (InputStateIcuTransform *)state;
    UniChar charCode = input.charCode;
    BOOL cancelKey = (charCode == 27);
    if (cancelKey) {
        InputStateEmpty *empty = [[InputStateEmpty alloc] init];
        stateCallback(empty);
        return YES;
    }
    if ((charCode == 8) || input.isDelete) {
        NSString *string = icuTransformState.string;
        if (string.length > 0) {
            string = [string substringToIndex:string.length - 1];
        } else {
            errorCallback();
            return YES;
        }

        NSArray *candidates = [self _candidatesForIcuTransformString:string];
        InputStateIcuTransform *newState = [[InputStateIcuTransform alloc] initWithString:string candidates:candidates];
        stateCallback(newState);
        return YES;
    }

    // We are determining whether the input is a candidate selection key. For
    // instance, when a user is inputting "RAMEN", the candidate window may
    // display:
    //
    // - Shift + 1: らねぶ
    // - Shift + 2: ラマン...
    //
    // If the user triggers "Shift + 1" in this context, the method should
    // return NO and defer handling to
    // `_handleCandidateState:input:stateCallback:errorCallback:`.

    if (input.isShiftHold) {
        NSString* match = input.inputTextIgnoringModifiers;
        VTCandidateController *gCurrentCandidateController = [self.delegate candidateControllerForKeyHandler:self];
        NSInteger index = NSNotFound;

        for (NSUInteger j = 0, c = gCurrentCandidateController.keyLabels.count; j < c; j++) {
            VTCandidateKeyLabel *label = gCurrentCandidateController.keyLabels[j];
            if ([match compare:label.key options:NSCaseInsensitiveSearch] == NSOrderedSame) {
                index = j;
                break;
            }
        }
        if (index != NSNotFound) {
            return NO;
        }
    }

    // This handler is expected to process ASCII characters only.
    if (charCode < 128 && isprint(charCode)) {
        if (icuTransformState.string.length > 100) {
            errorCallback();
            return YES;
        }
        NSString *appended = [NSString stringWithFormat:@"%@%c",
                              icuTransformState.string,
                              charCode];
        NSArray *candidates = [self _candidatesForIcuTransformString:appended];
        InputStateIcuTransform *newState = [[InputStateIcuTransform alloc] initWithString:appended candidates:candidates];
        stateCallback(newState);
        return YES;
    }
    return NO;
}

- (BOOL)_handleBig5State:(InputState *)state
                   input:(KeyHandlerInput *)input
           stateCallback:(void (^)(InputState *))stateCallback
           errorCallback:(void (^)(void))errorCallback;
{
    InputStateBig5 *bigs = (InputStateBig5 *)state;
    UniChar charCode = input.charCode;
    BOOL cancelKey = (charCode == 27);
    if (cancelKey) {
        InputStateEmpty *empty = [[InputStateEmpty alloc] init];
        stateCallback(empty);
        return YES;
    }

    if ((charCode == 8) || input.isDelete) {
        NSString *code = bigs.code;
        if (code.length > 0) {
            code = [code substringToIndex:code.length - 1];
        }
        InputStateBig5 *newState = [[InputStateBig5 alloc] initWithCode:code];
        stateCallback(newState);
        return YES;
    }

    if ((charCode >= '0' && charCode <= '9') || (charCode >= 'a' && charCode <= 'f')) {
        NSString *appended = [NSString stringWithFormat:@"%@%c", bigs.code, toupper(charCode)];
        if (appended.length == 4) {
            long big5Code = (long)strtol(appended.UTF8String, NULL, 16);
            char bytes[3] = { 0 };
            bytes[0] = (big5Code >> CHAR_BIT) & 0xff;
            bytes[1] = big5Code & 0xff;
            CFStringRef string = CFStringCreateWithCString(NULL, bytes, kCFStringEncodingBig5_HKSCS_1999);
            if (string == NULL) {
                errorCallback();
                InputStateEmpty *empty = [[InputStateEmpty alloc] init];
                stateCallback(empty);
                return YES;
            }

            InputStateCommitting *committing = [[InputStateCommitting alloc] initWithPoppedText:(__bridge NSString *)string];
            CFRelease(string);
            stateCallback(committing);
            InputStateEmpty *empty = [[InputStateEmpty alloc] init];
            stateCallback(empty);
        } else {
            InputStateBig5 *newState = [[InputStateBig5 alloc] initWithCode:appended];
            stateCallback(newState);
        }
        return YES;
    }

    errorCallback();
    return YES;
}

- (BOOL)handleAssociatedPhraseWithState:(InputStateInputting *)state
                        useVerticalMode:(BOOL)useVerticalMode
                          stateCallback:(void (^)(InputState *))stateCallback
                          errorCallback:(void (^)(void))errorCallback
                          autoTriggered:(BOOL)autoTriggered
                      maxCandidateCount:(size_t)maxCandidateCount
{
    size_t cursor = _grid->cursor();

    // We need to find the node *before* the cursor, so cursor must be >= 1.
    if (cursor < 1) {
        errorCallback();
        return YES;
    }

    // Find the selected node *before* the cursor.
    size_t prefixCursorIndex = cursor - 1;

    size_t endCursorIndex = 0;
    auto nodePtrIt = _latestWalk.findNodeAt(prefixCursorIndex, &endCursorIndex);
    if (nodePtrIt == _latestWalk.nodes.cend() || endCursorIndex == 0) {
        // Shouldn't happen.
        errorCallback();
        return YES;
    }

    // Validate that the value's codepoint count is the same as the number
    // of readings. This is a strict requirement for the associated phrases.
    std::vector<std::string> codepoints = McBopomofo::Split((*nodePtrIt)->value());
    std::vector<std::string> readings = McBopomofo::AssociatedPhrasesV2::SplitReadings((*nodePtrIt)->reading());
    if (codepoints.size() != readings.size()) {
        errorCallback();
        return YES;
    }

    if (endCursorIndex < readings.size()) {
        // Shouldn't happen.
        errorCallback();
        return YES;
    }

    // Try to find the longest associated phrase prefix. Suppose we have
    // a walk A-B-CD-EFGH and the cursor is between EFG and H. Our job is
    // to try the prefixes EFG, EF, and G to see which one yields a list
    // of possible associated phrases.
    //
    //             grid_->cursor()
    //                 |
    //                 v
    //     A-B-C-D-|EFG|H|
    //             ^     ^
    //             |     |
    //             |    endCursorIndex
    //           startCursorIndex
    //
    // In this case, the max prefix length is 3. This works because our
    // association phrases mechanism require that the node's codepoint
    // length and reading length (i.e. the spanning length) must be equal.
    //
    // And say if the prefix "FG" has associated phrases FGPQ, FGRST, and
    // the user later chooses FGRST, we will first override the FG node
    // again, essentially breaking that from E and H (the vertical bar
    // represents the cursor):
    //
    //     A-B-C-D-E'-FG|-H'
    //
    // And then we add the readings for the RST to the grid, and override
    // the grid at the cursor position with the value FGRST (and its
    // corresponding reading) again, so that the process is complete:
    //
    //     A-B-C-D-E'-FGRST|-H'
    //
    // Notice that after breaking FG from EFGH, the values E and H may
    // change due to a new walk, hence the notation E' and H'. We address
    // issue in pinNodeWithAssociatedPhrase() by making sure that the nodes
    // will be overridden with the values E and H.
    size_t startCursorIndex = endCursorIndex - readings.size();
    size_t prefixLength = cursor - startCursorIndex;
    size_t maxPrefixLength = prefixLength;
    for (; prefixLength > 0; --prefixLength) {
        size_t startIndex = maxPrefixLength - prefixLength;
        auto cpBegin = codepoints.cbegin();
        auto cpEnd = codepoints.cbegin();
        std::advance(cpBegin, startIndex);
        std::advance(cpEnd, maxPrefixLength);
        auto cpSlice = std::vector<std::string>(cpBegin, cpEnd);

        auto rdBegin = readings.cbegin();
        auto rdEnd = readings.cbegin();
        std::advance(rdBegin, startIndex);
        std::advance(rdEnd, maxPrefixLength);
        auto rdSlice = std::vector<std::string>(rdBegin, rdEnd);

        std::stringstream value;
        for (const std::string& cp : cpSlice) {
            value << cp;
        }

        NSString *combinedReading = @(McBopomofo::AssociatedPhrasesV2::CombineReadings(rdSlice).c_str());
        NSString *actualValue = @(value.str().c_str());
        BuildAssociatedPhraseParams *params = [[BuildAssociatedPhraseParams alloc] init];
        params.previousState = state;
        params.prefixCursorIndex = prefixCursorIndex;
        params.reading = combinedReading;
        params.value = actualValue;
        params.candidateIndex = 0;
        params.useVerticalMode = useVerticalMode;
        params.autoTriggered = autoTriggered;
        InputState *newState = [self buildAssociatedPhraseStateWithParams:params];
        if (newState) {
            stateCallback(newState);
            return YES;
        }
    }
    if (!autoTriggered) {
        errorCallback();
    }
    return YES;
}

#pragma mark - States Building

- (InputStateInputting *)buildInputtingState
{
    // To construct an Inputting state, we need to first retrieve the entire
    // composing buffer from the current grid, then split the composed string
    // into head and tail, so that we can insert the current reading (if
    // not-empty) between them.
    //
    // We'll also need to compute the UTF-8 cursor index. The idea here is we
    // use a "running" index that will eventually catch the cursor index in the
    // builder. The tricky part is that if the spanning length of the node that
    // the cursor is at does not agree with the actual codepoint count of the
    // node's value, we'll need to move the cursor at the end of the node to
    // avoid confusions.
    size_t runningCursor = 0; // spanning-length-based, like the builder cursor

    std::string composed;
    size_t builderCursor = _grid->cursor();
    size_t composedCursor = 0; // UTF-8 (so "byte") cursor per fcitx5 requirement.
    NSString *tooltip = @"";

    bool bopomofoAnnotationUsed = false;
    bool bopomofoAnnotationHasPUAs = false;
    bool bopomofoAnnotationHasVariants = false;

    for (const auto& node : _latestWalk.nodes) {
        std::string value = node->value();
        size_t composedValueLength = value.length();

        bool nodeHasBopomofoAnnotation = false;
        McBopomofo::VariantAnnotator::CombinedResult nodeAnnotationResult;
        if (!Preferences.bopomofoFontAnnotationSupportEnabled || _inputMode == InputModePlainBopomofo) {
            composed += value;
        } else if (!LanguageModelManager.variantAnnotator->loaded()) {
            composed += value;
        } else {
            size_t cpLen = McBopomofo::CodePointCount(value);
            if (cpLen != node->spanningLength()) {
                composed += value;
            } else {
                std::vector<std::string> characters = McBopomofo::Split(value);
                std::vector<std::string> readings = McBopomofo::AssociatedPhrasesV2::SplitReadings(node->reading());
                if (readings.size() != cpLen) {
                    composed += value;
                } else {
                    nodeAnnotationResult = LanguageModelManager.variantAnnotator->annotate(characters, readings);
                    nodeHasBopomofoAnnotation = true;
                    bopomofoAnnotationUsed = true;
                    bopomofoAnnotationHasPUAs |= nodeAnnotationResult.hasPUACodePoints;
                    bopomofoAnnotationHasVariants |= nodeAnnotationResult.hasVariantSelectors;
                    composed += nodeAnnotationResult.annotatedString;
                    composedValueLength = nodeAnnotationResult.annotatedString.length();
                }
            }
        }

        // No work if runningCursor has already caught up with builderCursor.
        if (runningCursor == builderCursor) {
            continue;
        }
        size_t readingLength = node->spanningLength();

        // Simple case: if the running cursor is behind, add the spanning length.
        if (runningCursor + readingLength <= builderCursor) {
            composedCursor += composedValueLength;
            runningCursor += readingLength;
            continue;
        }

        // The builder cursor is in the middle of the node.
        size_t distance = builderCursor - runningCursor;
        size_t valueCodePointCount = McBopomofo::CodePointCount(value);

        // The actual partial value's code point length is the shorter of the
        // distance and the value's code point count.
        size_t cpLen = std::min(distance, valueCodePointCount);
        std::string actualValue = McBopomofo::SubstringToCodePoints(value, cpLen);

        if (nodeHasBopomofoAnnotation) {
            composedCursor += nodeAnnotationResult.accumulatedStringLength[cpLen];
        } else {
            composedCursor += actualValue.length();
        }
        runningCursor += distance;

        // Create a tooltip to warn the user that their cursor is between two
        // readings (syllables) even if the cursor is not in the middle of a
        // composed string due to its being shorter than the number of readings.
        if (valueCodePointCount != readingLength) {
            // builderCursor is guaranteed to be > 0. If it was 0, we wouldn't even
            // reach here due to runningCursor having already "caught up" with
            // builderCursor. It is also guaranteed to be less than the size of the
            // builder's readings for the same reason: runningCursor would have
            // already caught up.
            const std::string& prevReading = _grid->readings()[builderCursor - 1];
            const std::string& nextReading = _grid->readings()[builderCursor];

            tooltip = [NSString stringWithFormat:NSLocalizedString(@"Cursor is between \"%@\" and \"%@\".", @""),
                @(prevReading.c_str()),
                @(nextReading.c_str())];
        }
    }

    if (bopomofoAnnotationUsed) {
        NSString *annotationTooltip = NSLocalizedString(@"Bopomofo annotation support on", @"");
        if (bopomofoAnnotationHasVariants && bopomofoAnnotationHasPUAs) {
            annotationTooltip = NSLocalizedString(@"Bopomofo annotation: variant selectors and PUA blocks in text", @"");
        } else if (bopomofoAnnotationHasVariants) {
            annotationTooltip = NSLocalizedString(@"Bopomofo annotation: variant selectors in text", @"");
        } else if (bopomofoAnnotationHasPUAs) {
            annotationTooltip = NSLocalizedString(@"Bopomofo annotation: PUA blocks in text", @"");
        }

        if ([tooltip length] > 0) {
            tooltip = [NSString stringWithFormat:@"%@ / %@", tooltip, annotationTooltip];
        } else {
            tooltip = annotationTooltip;
        }
    }

    std::string headStr = composed.substr(0, composedCursor);
    std::string tailStr = composed.substr(composedCursor, composed.length() - composedCursor);

    NSString *head = @(headStr.c_str());
    NSString *reading = @(_bpmfReadingBuffer->composedString().c_str());
    NSString *tail = @(tailStr.c_str());
    NSString *composedText = [head stringByAppendingString:[reading stringByAppendingString:tail]];
    NSInteger cursorIndex = head.length + reading.length;
    InputStateInputting *newState = [[InputStateInputting alloc] initWithComposingBuffer:composedText cursorIndex:cursorIndex];
    newState.tooltip = tooltip;
    newState.englishMode = [self _slothEEnglishModeActive];
    return newState;
}

- (void)_walk
{
    if (_corrPendingPick != 0) {
        [self _corrResolvePending:@"stale" usingPickShown:YES];  // the grid changed before the pick's pass came back
    }
    _corrShownPins.clear();  // v3.4q: the plain walk applies no pins
    auto start = std::chrono::steady_clock::now();
    _latestWalk = _grid->walk();
    [_slothERuntime noteStockWalkMilliseconds:std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()];
    ++_slothGeneration;
    [self _slothEUpdateForCurrentGrid];
}

#pragma mark - SlothE-T (McBopomofoLM)

// Non-null only in Bopomofo mode, with the preference on and the model loaded.
// In every other case the key handler behaves exactly like stock McBopomofo.
- (McBopomofoSlothE::Engine *)_activeSlothEEngine
{
    if (![_inputMode isEqualToString:InputModeBopomofo] || !Preferences.slothERerankEnabled) {
        return nullptr;
    }
    return [_slothERuntime engine];
}

- (NSString *)_slothEStateName
{
    if (![_inputMode isEqualToString:InputModeBopomofo]) {
        return @"plain";
    }
    if (!Preferences.slothERerankEnabled || _slothERuntime == nil) {
        return @"off";
    }
    if (_slothERuntime.loaded) {
        return @"on";
    }
    return _slothERuntime.loadFailed ? @"none" : @"loading";
}

#pragma mark - SlothE correction window (v3.1b)

// The composing text left of the grid cursor, as shown (walk values).
- (std::string)_slothEDisplayedTextBeforeCursor
{
    return [self _slothEDisplayedTextBefore:_grid->cursor()];
}

// ... left of reading position `cursor`.
- (std::string)_slothEDisplayedTextBefore:(size_t)cursor
{
    std::string left;
    size_t pos = 0;
    for (const auto &node : _latestWalk.nodes) {
        size_t len = node->spanningLength();
        if (pos + len <= cursor) {
            left += node->value();
        } else if (pos < cursor) {
            std::vector<std::string> chars = McBopomofoSlothE::Utf8Chars(node->value());
            for (size_t k = 0; chars.size() == len && k < cursor - pos; ++k) {
                left += chars[k];
            }
        }
        pos += len;
    }
    return left;
}

// Scores the correction window of an illegal reading on the compute queue
// (reports/typo.md §8.4-8.5, §9): E for every candidate (encoder: carried +
// buffer syllables left of the reading, then the candidate), then D (one
// next-token call on carried + shown text left of the reading). A job for the
// same reading is not repeated.
- (void)_slothEStartTypoJob:(const std::string &)typed
{
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    if (engine == nullptr) {
        return;
    }
    std::vector<std::string> context = _slothCarried.encoderReadings();
    const std::vector<std::string> &readings = _grid->readings();
    for (size_t i = 0; i < _grid->cursor() && i < readings.size(); ++i) {
        if (McBopomofoSlothE::IsZhuyinReading(readings[i])) {
            context.push_back(readings[i]);
        } else {
            context.clear();  // as the carried context: the encoder context stops at a non-Zhuyin char
        }
    }
    std::string left = _slothCarried.decoderText() + [self _slothEDisplayedTextBeforeCursor];
    if (_slothTypoJob != nullptr && _slothTypoJob->typed == typed && _slothTypoJob->left == left && _slothTypoJob->context == context && !_slothTypoJob->cancelled.load()) {
        return;  // the same reading in the same context: reuse its scores
    }
    [self _slothECancelTypoJob:YES];
    auto job = std::make_shared<SlothETypoJob>();
    job->typed = typed;
    job->left = left;
    job->context = context;
    job->cands = McBopomofoSlothE::TypoCandidates(typed, *_languageModel);
    job->start = std::chrono::steady_clock::now();
    _slothTypoJob = job;
    ++_slothTypoJobsStarted;
    McBopomofoSlothE::Decoder *decoder = [self _slothEDecoderActive] ? [_slothERuntime decoder] : nullptr;
    [_slothERuntime submitSideComputeJob:^{
        std::vector<McBopomofoSlothE::TypoEntry> entries;
        std::string source;
        bool finished = McBopomofoSlothE::ScoreTypoWindow(engine, decoder, job->cands, job->context, job->left, job->cancelled, &entries, &source);
        {
            std::lock_guard<std::mutex> lock(job->mu);
            if (finished) {
                job->entries = std::move(entries);
                job->source = source;
                job->readyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->start).count();
            }
            job->done = true;
        }
        job->cv.notify_all();
    }];
}

// v3.1b.1: stops the current job before its next model call. always = NO
// (Esc) keeps a finished job, so reopening the window reuses its scores.
- (void)_slothECancelTypoJob:(BOOL)always
{
    std::shared_ptr<SlothETypoJob> job = _slothTypoJob;
    if (job == nullptr) {
        return;
    }
    bool done = false;
    {
        std::lock_guard<std::mutex> lock(job->mu);
        done = job->done;
    }
    if (always || !done) {
        job->cancelled.store(true);
        _slothTypoJob.reset();
    }
}

- (NSUInteger)slothETypoJobsStarted
{
    return _slothTypoJobsStarted;
}

- (InputStateChoosingTypoCorrection *)_slothETypoStateWithEntries:(const std::vector<McBopomofoSlothE::TypoEntry> &)entries source:(const std::string &)source typed:(const std::string &)typed useVerticalMode:(BOOL)useVerticalMode
{
    NSMutableArray<InputStateCandidate *> *candidates = [NSMutableArray array];
    BOOL corr = [self _corrOn];
    if (corr) {
        _corrWindow.clear();
    }
    for (const auto &e : entries) {
        NSString *value = @(e.value.c_str());
        [candidates addObject:[[InputStateCandidate alloc] initWithReading:@(e.reading.c_str()) value:value displayText:value rawValue:value]];
        if (corr) {
            _corrWindow.emplace_back(e.reading, e.value);
        }
    }
    InputStateInputting *inputting = (InputStateInputting *)[self buildInputtingState];
    return [[InputStateChoosingTypoCorrection alloc] initWithComposingBuffer:inputting.composingBuffer cursorIndex:inputting.cursorIndex candidates:candidates useVerticalMode:useVerticalMode typedReading:@(typed.c_str()) source:@(source.c_str())];
}

- (BOOL)_slothEOpenTypoWindowForInput:(KeyHandlerInput *)input stateCallback:(void (^)(InputState *))stateCallback
{
    if ([self _activeSlothEEngine] == nullptr || !Preferences.keepReadingUponCompositionError) {
        return NO;
    }
    Formosa::Mandarin::BopomofoSyllable syllable = _bpmfReadingBuffer->syllable();
    if (!(syllable.hasConsonant() || syllable.hasMiddleVowel() || syllable.hasVowel())) {
        return NO;
    }
    std::string typed = syllable.composedString();
    if (_languageModel->hasUnigrams(typed)) {
        return NO;  // a legal reading: Space / Down as today
    }
    [self _slothEStartTypoJob:typed];
    std::shared_ptr<SlothETypoJob> job = _slothTypoJob;
    if (job == nullptr || job->typed != typed) {
        return NO;
    }
    // v3.1b.1: an open window is never refreshed; scores that land later are
    // used when the window is opened again for the same reading and context.
    std::vector<McBopomofoSlothE::TypoEntry> entries;
    std::string source;
    bool ready = false;
    {
        std::unique_lock<std::mutex> lock(job->mu);
        ready = job->cv.wait_for(lock, std::chrono::duration<double, std::milli>(_slothETypoWaitMilliseconds), [&job] { return job->done; }) && job->readyMs >= 0;
        if (ready) {
            entries = job->entries;
            source = job->source;
        }
    }
    if (!ready) {  // not ready: the synchronous LM+prior list for this window
        entries = McBopomofoSlothE::TypoWindowOrder(job->cands, false, true, nullptr, &source);
    }
    if (entries.empty()) {
        return NO;
    }
    _slothTypoShownJob = job;
    _slothTypoShownCount = entries.size();
    _slothTypoShownSource = @(source.c_str());
    stateCallback([self _slothETypoStateWithEntries:entries source:source typed:typed useVerticalMode:input.useVerticalMode]);
    return YES;
}

- (void)_slothENoteTypoClosed:(NSString *)chosen
{
    std::shared_ptr<SlothETypoJob> job = _slothTypoShownJob;
    if (job == nullptr) {
        return;
    }
    double ready = -1;
    {
        std::lock_guard<std::mutex> lock(job->mu);
        if (job->done) {
            ready = job->readyMs;
        }
    }
    [_slothERuntime noteTypoWindowWithCandidates:_slothTypoShownCount chosen:chosen readyMilliseconds:ready source:_slothTypoShownSource];
    _slothTypoShownJob.reset();
}

- (void)slothEApplyTypoCorrectionWithReading:(NSString *)reading value:(NSString *)value rank:(NSInteger)rank
{
    [self _slothENoteTypoClosed:[NSString stringWithFormat:@"%ld", (long)rank + 1]];
    [self _slothECancelTypoJob:YES];
    // v3.4q: the buffer before the corrected syllable goes in, and the illegal reading that was typed
    BOOL corr = [self _corrOn];
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> corrBefore;
    std::string typed;
    if (corr) {
        corrBefore = std::make_shared<McBopomofoSlothE::CorrSnapshot>([self _corrSnapshot:NO]);
        typed = _bpmfReadingBuffer->syllable().composedString();
    }
    _bpmfReadingBuffer->clear();
    _grid->insertReading(reading.UTF8String);
    [self _walk];
    size_t node = _grid->cursor() - 1;  // the syllable just inserted
    if (static_cast<size_t>(self.actualCandidateCursorIndex) == node) {
        // as a user pick of that char (override + user override model)
        _corrSuppressPick = corr;  // logged below as a typo-window pick
        _learnedSkipPick = YES;    // v3.4r: a reading correction, not a word pick
        [self fixNodeWithReading:reading value:value originalCursorIndex:_grid->cursor() useMoveCursorAfterSelectionSetting:NO];
        _learnedSkipPick = NO;
        _corrSuppressPick = NO;
    } else {
        Formosa::Gramambular2::ReadingGrid::Candidate candidate(reading.UTF8String, value.UTF8String);
        _grid->overrideCandidate(node, candidate);
        [self _walk];
    }
    if (corr) {
        [self _corrNoteTypoPickBefore:corrBefore typed:typed reading:reading value:value rank:rank node:node];
    }
}

- (BOOL)slothEWaitForTypoScores:(double)milliseconds
{
    std::shared_ptr<SlothETypoJob> job = _slothTypoJob;
    if (job == nullptr) {
        return NO;
    }
    std::unique_lock<std::mutex> lock(job->mu);
    return job->cv.wait_for(lock, std::chrono::duration<double, std::milli>(milliseconds), [&job] { return job->done; }) && job->readyMs >= 0;
}

#pragma mark - SlothE carried context (v3.1a)

static const NSTimeInterval kSlothESelectionTimeoutSeconds = 0.020;
static const NSInteger kSlothESelectionMaxLocation = 1 << 30;  // larger = bogus

- (NSUInteger)slothECarriedLength
{
    return _slothCarried.size();
}

- (nullable NSString *)slothELastResetReason
{
    return _slothLastReset;
}

- (void)_slothEDropProvisionalBase
{
    // The previous buffer's pass was made with a different carried context.
    _slothLastEncoder.reset();
    _slothLastReadings.clear();
    _slothLastPins.clear();
}

- (void)slothENoteCommittedText:(NSString *)text insertedLength:(NSInteger)insertedLength
{
    std::string t = text.UTF8String != nullptr ? text.UTF8String : "";
    [self _corrNoteCommittedText:t];  // v3.4q
    [self _learnedReportNotesCommittedAs:t];  // v3.4r
    std::vector<McBopomofoSlothE::CarriedChar> chars = (!t.empty() && t == _slothClearedText) ? _slothClearedChars : McBopomofoSlothE::TextChars(t);
    _slothClearedChars.clear();
    _slothClearedText.clear();
    _slothCarried.commit(chars, _slothEClock());
    // v3.1a.1: no client call here; the cursor moves by what the client got
    // (after any Simplified conversion), from where the buffer started.
    if (_slothExpectedLocation != NSNotFound) {
        _slothExpectedLocation += insertedLength;
    }
    [self _slothEDropProvisionalBase];
}

- (void)slothEResetCarriedContext:(NSString *)reason
{
    if (!_slothCarried.empty()) {
        _slothPendingReset = reason;
        _slothLastReset = reason;
    }
    _slothCarried.clear();
    [self _corrCarriedContextReset:reason];  // v3.4q
    _slothContextHasGaps = NO;  // any reset: the context starts again, whole
    _slothExpectedLocation = NSNotFound;
    [self _slothEDropProvisionalBase];
    [self _slothECancelTypoJob:YES];
}

// Clients whose selectedRange was slow (> 20 ms), NSNotFound or bogus once:
// not asked again for the life of the process (15 s fallback rule instead).
static NSMutableSet<NSString *> *SlothESelectionOffClients(void)
{
    static NSMutableSet<NSString *> *clients;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        clients = [NSMutableSet set];
    });
    return clients;
}

+ (void)slothEResetSelectionOffClientsForTesting
{
    [SlothESelectionOffClients() removeAllObjects];
}

- (BOOL)slothESelectionOffForClient
{
    return _slothEClientID != nil && [SlothESelectionOffClients() containsObject:_slothEClientID];
}

// A key that can start a buffer. First the handler's own empty-state exits
// (_handleInputUntimed: no text, a function key combination, Caps Lock
// commits directly); then keys that pass through or only reset / pop:
// Control, Space / Return / Tab / Esc / Backspace, arrows and function keys.
- (BOOL)_slothEKeyMayStartBuffer:(KeyHandlerInput *)input
{
    if (input.inputText.length == 0 || SlothEIsFunctionKey(input) || (![self _slothEEnglishModeActive] && SlothECapsLockCommitsDirectly(input))) {
        return NO;
    }
    UniChar c = input.charCode;
    return !input.isControlHold && c > 0x20 && c != 0x7f && !(c >= 0xf700 && c <= 0xf8ff) && !input.isLeft && !input.isRight && !input.isUp && !input.isDown && !input.isHome && !input.isEnd && !input.isPageUp && !input.isPageDown && !input.isTab && !input.isEnter;
}

- (void)slothEPrepareKey:(KeyHandlerInput *)input inEmptyStateWithSelection:(NSInteger (^)(void))selection
{
    if (![self _slothEKeyMayStartBuffer:input]) {
        return;  // never asks the client for a key it will not keep
    }
    NSString *client = _slothEClientID;
    NSInteger location = NSNotFound;
    BOOL slow = NO;
    if (![self slothESelectionOffForClient]) {
        NSTimeInterval t0 = _slothEClock();
        location = selection();
        slow = _slothEClock() - t0 > kSlothESelectionTimeoutSeconds;
        if (slow || location == NSNotFound || location < 0 || location > kSlothESelectionMaxLocation) {
            if (client != nil) {
                [SlothESelectionOffClients() addObject:client];  // this client only
            }
            location = NSNotFound;  // no bundle id: only this buffer falls back to the 15 s rule
        }
    }
    McBopomofoSlothE::SelectionCheck check = McBopomofoSlothE::SelectionCheck::kUnavailable;
    if (location != NSNotFound && _slothExpectedLocation != NSNotFound) {
        check = location == _slothExpectedLocation ? McBopomofoSlothE::SelectionCheck::kOk : McBopomofoSlothE::SelectionCheck::kMismatch;
    }
    _slothSelection = slow ? @"slow" : (check == McBopomofoSlothE::SelectionCheck::kOk ? @"ok" : (check == McBopomofoSlothE::SelectionCheck::kMismatch ? @"mismatch" : @"na"));
    std::string reason = McBopomofoSlothE::NewBufferResetReason(_slothCarried, _slothEClock(), check);
    if (!reason.empty()) {
        [self slothEResetCarriedContext:@(reason.c_str())];
    }
    if (location != NSNotFound) {
        _slothExpectedLocation = location;  // L0: where this buffer will be inserted
    }
}

// A key with an empty buffer (Empty state): navigation, Tab, Esc and any
// Command / Control / Option combination clear the carried context;
// Backspace drops its last char (v3.2g: all of the context when it has gaps, see
// _slothContextHasGaps); Return keeps it (the client inserts a line break: one
// UTF-16 unit, which the context does not hold: a gap); every other key leaves it alone.
- (void)_slothECarriedContextKey:(KeyHandlerInput *)input
{
    UniChar charCode = input.charCode;
    if (input.isCommandHold || input.isControlHold || input.isOptionHold) {
        [self slothEResetCarriedContext:@"key"];
    } else if (charCode == 8 && _slothContextHasGaps) {
        [self _corrNoteBackspaceInEmptyBuffer];  // v3.4q: the app deletes a char we cannot name; the log notes it first
        // v3.2g: the context holds gaps (chars the app inserted that it does not have, in an order we do not
        // track), so we cannot tell which char this Backspace deletes: popping the last carried char could drop
        // a char the app still has. Drop the whole context instead (empty is always correct).
        [self slothEResetCarriedContext:@"unverified_backspace"];
    } else if (charCode == 8) {
        [self _corrNoteBackspaceInEmptyBuffer];  // v3.4q
        NSString *popped = @(_slothCarried.popLast().c_str());
        NSInteger units = static_cast<NSInteger>(popped.length);
        if (_slothExpectedLocation != NSNotFound && _slothExpectedLocation >= units) {
            _slothExpectedLocation -= units;
        }
    } else if (charCode == 13 || input.isEnter) {
        if (_slothExpectedLocation != NSNotFound) {
            _slothExpectedLocation += 1;
        }
        _slothContextHasGaps = YES;  // v3.2g: the line break is in the app's text, not in the context
    } else if (charCode == 27 || input.isTab || input.isLeft || input.isRight || input.isUp || input.isDown || input.isHome || input.isEnd || input.isPageUp || input.isPageDown) {
        [self slothEResetCarriedContext:@"key"];
    }
}

// v3.2e F2 (a caret-model fix, not gated by any switch): a printable key the handler did not take in the
// Empty state (Space, a keypad character) goes to the app, which inserts it. It belongs to the carried
// context and moves the expected caret by one, or the next buffer would see "moved" and drop the context.
// Only one char of 0x20-0x7e without Command / Control / Option. Counted for the C line (a count, no text).
// v3.2f: the key is carried ONLY when its insertion can be checked later, i.e. the client answers
// selectedRange (it is not turned off and we know where the caret should be): if the app did not insert the
// key (a control that ignores Space), the next buffer's selection check does not match and drops the context
// ("moved"), so no phantom char survives. For a client whose selection cannot be checked the char is NOT
// carried and the expected caret is NOT moved; the context keeps what it had (the v3.2d behaviour; dropping
// it would lose the context at every Space for such clients), but it now has a gap: _slothContextHasGaps
// (v3.2g) makes a later Backspace in the Empty state drop the whole context, because with gaps in unknown
// places we cannot tell which char the app deletes. Any reset clears the flag.
- (void)_slothENotePassedThroughKey:(KeyHandlerInput *)input
{
    UniChar c = input.charCode;
    if (input.isCommandHold || input.isControlHold || input.isOptionHold || c < 0x20 || c > 0x7e || input.inputText.length != 1) {
        return;
    }
    ++_slothPassThrough;
    if (_slothExpectedLocation == NSNotFound || [self slothESelectionOffForClient]) {
        _slothContextHasGaps = YES;
        return;
    }
    _slothCarried.commit(McBopomofoSlothE::TextChars(input.inputText.UTF8String), _slothEClock());
    [self _corrPushTailText:input.inputText.UTF8String src:"literal" buf:0];  // v3.4q
    _slothExpectedLocation += 1;
    [self _slothEDropProvisionalBase];
}

- (NSString *)slothECarriedTextForTesting
{
    return @(_slothCarried.decoderText().c_str());
}

- (NSInteger)slothEExpectedLocationForTesting
{
    return _slothExpectedLocation;
}

- (NSUInteger)slothEPassThroughCount
{
    return _slothPassThrough;
}

- (BOOL)_slothEDecoderActive
{
    return Preferences.slothEDecoderEnabled && [_slothERuntime decoder] != nullptr;
}

// The SlothE-T or decoder switch changed: it takes effect now, not at the next
// key. Every queued or running pass becomes stale (its result is dropped),
// model-derived state (last encoder result, decoder pins) is cleared, and the
// buffer is re-walked: stock when SlothE-T is off; encoder-only in-walk (the
// previous encoder result, no decoder pins) when only the decoder is off. The
// composing buffer on screen is refreshed, so the next Return commits exactly
// what the switch now asks for. User picks are grid state and stay.
- (void)_slothEPreferencesDidChange:(NSNotification *)notification
{
    if (_slothEnglishMode && !Preferences.slothEShiftToggleEnabled) {  // v3.2c: off = the upstream Shift behaviour
        _slothEnglishMode = NO;
        [_slothERuntime noteInputModeChange:@"zh" source:@"reset"];
    }
    _slothLastPins.clear();
    [self _slothEResetPauseGate];
    if ([self _activeSlothEEngine] == nullptr) {
        _slothLastEncoder.reset();
        _slothLastReadings.clear();
    }
    _slothAppliedGeneration = 0;
    _slothAppliedDecoderDone = NO;
    _slothSubmitPending = NO;
    if (_grid->length() == 0) {
        ++_slothGeneration;
        _slothSlot->latestRequested.store(_slothGeneration);
        return;
    }
    [self _walk];
    _slothSlot->latestRequested.store(_slothGeneration);
    id<KeyHandlerDelegate> delegate = _delegate;
    if ([delegate respondsToSelector:@selector(keyHandlerCanRefreshComposingBuffer:)] && [delegate keyHandlerCanRefreshComposingBuffer:self] && [delegate respondsToSelector:@selector(keyHandler:didRefreshComposingBufferWithState:)]) {
        [delegate keyHandler:self didRefreshComposingBufferWithState:[self buildInputtingState]];
    }
}

// Replaces _latestWalk with the in-walk walk for the current grid: encoder
// scores (possibly a provisional view) plus decoder pins.
- (double)_slothEWalkWithEncoder:(const std::shared_ptr<const McBopomofoSlothE::ForwardResult> &)encoder pins:(const std::vector<McBopomofoSlothE::WalkPin> &)pins engine:(McBopomofoSlothE::Engine *)engine
{
    auto start = std::chrono::steady_clock::now();
    McBopomofoSlothE::InWalkStats stats;
    std::vector<size_t> appliedPins;  // v3.4q: which pins the walk applied, only while the correction log is on
    BOOL corr = !pins.empty() && [self _corrOn];
    _latestWalk = _grid->rescoredWalk(*encoder, engine->vocabulary(), engine->variants(), [_slothERuntime inWalkParams], &stats, pins.empty() ? nullptr : &pins, nullptr, corr ? &appliedPins : nullptr);
    _corrShownPins.clear();
    for (size_t index : appliedPins) {
        _corrShownPins.push_back(pins[index]);
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Applies a finished pipeline result for the current generation.
- (double)_slothEApplyPipelineResult:(const McBopomofoSlothE::PipelineResult &)result engine:(McBopomofoSlothE::Engine *)engine
{
    std::vector<McBopomofoSlothE::WalkPin> pins;
    if (result.decoderDone && [self _slothEDecoderActive]) {
        pins = [self _slothEMergeStickyPins:result.pins];  // never apply decoder pins while the decoder switch is off
    }
    double ms = [self _slothEWalkWithEncoder:result.encoder pins:pins engine:engine];
    _slothAppliedGeneration = _slothGeneration;
    _slothAppliedDecoderDone = result.decoderDone;
    _slothLastReadings = _grid->readings();
    _slothLastEncoder = result.encoder;
    _slothLastPins = pins;
    if ([self _corrOn]) {  // v3.4q: the decoder's numbers behind what is on screen
        _corrTrace = result.trace;
        _corrTraceReadings = _slothLastReadings;
    }
    return ms;
}

// After every grid change: show a provisional re-pick at once (the previous
// pass's scores for the unchanged positions, and its decoder pins inside
// them), so words already re-picked do not flip back to the stock choice;
// then queue the real pass (after the key handler returns, during a key).
- (void)_slothEUpdateForCurrentGrid
{
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    if (engine == nullptr || _grid->length() == 0) {
        return;
    }
    const std::vector<std::string> &readings = _grid->readings();
    if (_slothLastEncoder != nullptr) {
        size_t known = 0;
        std::shared_ptr<const McBopomofoSlothE::ForwardResult> view;
        if (_slothLastReadings == readings) {
            view = _slothLastEncoder;
            known = readings.size();
        } else {
            view = McBopomofoSlothE::ProvisionalResult(_slothLastEncoder, _slothLastReadings, readings, &known);
        }
        if (view != nullptr) {
            std::vector<McBopomofoSlothE::WalkPin> carried;
            if ([self _slothEDecoderActive]) {
                for (const auto &pin : _slothLastPins) {
                    if (pin.start + pin.len <= known) {
                        carried.push_back(pin);
                    }
                }
            }
            double ms = [self _slothEWalkWithEncoder:view pins:carried engine:engine];
            [_slothERuntime noteProvisionalMilliseconds:ms];
        }
    }
    [_slothERuntime noteForwardQueued];
    if (_slothInKeystroke) {
        _slothSubmitPending = YES;
        return;
    }
    [self _slothESubmitPipelineFromKey:NO];
}

// Queues one pipeline job (encoder, then decoder) for the grid as it is now,
// tagged with the current generation. The runtime keeps at most one job
// waiting (a newer job replaces it, releasing its grid snapshot); jobs that
// are stale when they start, or become stale before the decoder stage ends,
// are dropped.
- (void)_slothESubmitPipelineFromKey:(BOOL)fromKey
{
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    if (engine == nullptr || _grid->length() == 0 || (_slothAppliedGeneration == _slothGeneration && _slothAppliedDecoderDone)) {
        return;
    }
    SlothERuntime *runtime = _slothERuntime;
    uint64_t generation = _slothGeneration;
    std::shared_ptr<McBopomofoSlothE::PipelineSlot> slot = _slothSlot;
    slot->latestRequested.store(generation);
    std::vector<std::string> readings = _grid->readings();
    McBopomofoSlothE::PipelineConfig config;
    config.inWalk = [runtime inWalkParams];
    config.decoder = [runtime decoderParams];
    config.useDecoder = [self _slothEDecoderActive];
    config.recordTrace = [self _corrOn];  // v3.4q
    config.debugDelayMs = runtime.debugComputeDelayMilliseconds;
    config.encoderContext = _slothCarried.encoderReadings();
    config.decoderContext = _slothCarried.decoderText();
    std::shared_ptr<McBopomofoSlothE::SlothEGrid> snapshot;
    if (config.useDecoder) {
        snapshot = _grid->snapshot();
    }
    McBopomofoSlothE::Decoder *decoder = [runtime decoder];
    McBopomofoSlothE::DecoderScoreCache *scoreCache = [runtime decoderScoreCache];
    auto keyStart = fromKey ? _slothKeyStart : std::chrono::steady_clock::now();
    auto enqueued = std::chrono::steady_clock::now();
    __weak KeyHandler *weakSelf = self;
    [runtime submitComputeJob:^{
        double queueMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - enqueued).count();
        McBopomofoSlothE::PipelineResult result = McBopomofoSlothE::RunPipeline(engine, decoder, scoreCache, slot.get(), config, generation, readings, snapshot.get(), queueMs);
        dispatch_async(dispatch_get_main_queue(), ^{
            KeyHandler *strongSelf = weakSelf;
            if (strongSelf == nil) {
                return;
            }
            [strongSelf _slothEDidFinishPipeline:result readings:readings keyStart:keyStart];
            (void)runtime;
        });
    }];
}

static NSString *SlothEDecoderStageName(McBopomofoSlothE::DecoderStage stage)
{
    switch (stage) {
    case McBopomofoSlothE::DecoderStage::kOff:
        return @"off";
    case McBopomofoSlothE::DecoderStage::kNone:
        return @"none";
    case McBopomofoSlothE::DecoderStage::kScored:
        return @"scored";
    case McBopomofoSlothE::DecoderStage::kStale:
        return @"stale";
    case McBopomofoSlothE::DecoderStage::kFailed:
        return @"failed";
    }
    return @"off";
}

- (void)_slothEDidFinishPipeline:(const McBopomofoSlothE::PipelineResult &)result readings:(const std::vector<std::string> &)readings keyStart:(std::chrono::steady_clock::time_point)keyStart
{
    SlothERuntime *runtime = _slothERuntime;
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    NSUInteger length = readings.size();
    NSString *decoderStage = SlothEDecoderStageName(result.decoderStage);
    auto note = ^(NSString *outcome, double inWalkMs, double e2eMs) {
        [runtime noteAsyncResult:outcome bufferLength:length queueMilliseconds:result.queueMs forwardMilliseconds:result.forwardMs decoderMilliseconds:result.decoderMs decoderCalls:result.decoderCalls pins:static_cast<NSInteger>(result.pins.size()) decoder:decoderStage inWalkMilliseconds:inWalkMs endToEndMilliseconds:e2eMs];
        if (self->_corrPendingPick != 0 && result.generation == self->_corrPendingGeneration) {  // v3.4q: the pick's own pass
            [self _corrResolvePending:outcome usingPickShown:NO];
        }
    };
    if (result.skipped) {
        note(@"skipped", 0, -1);
        return;
    }
    if (engine == nullptr || result.encoder == nullptr) {
        return;
    }
    if (result.stale || result.generation != _slothGeneration || readings != _grid->readings()) {
        note(@"stale", 0, -1);
        return;
    }
    if (_slothAppliedGeneration == result.generation && (_slothAppliedDecoderDone || !result.decoderDone)) {
        note(@"consumed", 0, -1);
        return;
    }
    id<KeyHandlerDelegate> delegate = _delegate;
    if (![delegate respondsToSelector:@selector(keyHandlerCanRefreshComposingBuffer:)] || ![delegate keyHandlerCanRefreshComposingBuffer:self]) {
        note(@"deferred", 0, -1);
        return;
    }
    std::string before = McBopomofoSlothE::WalkText(_latestWalk);
    double inWalkMs = [self _slothEApplyPipelineResult:result engine:engine];
    BOOL changed = McBopomofoSlothE::WalkText(_latestWalk) != before;
    if (changed && [delegate respondsToSelector:@selector(keyHandler:didRefreshComposingBufferWithState:)]) {
        [delegate keyHandler:self didRefreshComposingBufferWithState:[self buildInputtingState]];
    }
    double e2eMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - keyStart).count();
    note(changed ? @"applied" : @"unchanged", inWalkMs, e2eMs);
}

#pragma mark - SlothE typing-pause gate (v3.2a)

// Chars of `after` that differ from `before`, by position (a missing char counts).
static NSInteger SlothEChangedChars(const std::string &before, const std::string &after)
{
    std::vector<std::string> a = McBopomofoSlothE::Utf8Chars(before);
    std::vector<std::string> b = McBopomofoSlothE::Utf8Chars(after);
    NSInteger changed = 0;
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
        changed += (i >= a.size() || i >= b.size() || a[i] != b[i]) ? 1 : 0;
    }
    return changed;
}

// Any key event: it aborts the running pause pass (its next model call is not made)
// and disarms the pause timers set before it.
- (void)_slothEPauseKeyArrived
{
    ++_slothPauseKeySeq;
    if (_slothPauseCancel != nullptr) {
        _slothPauseCancel->store(true);
        _slothPauseCancel.reset();
    }
    [self _slothECancelLegalJobIfRunning];
}

// Buffer cleared, another grid, or a switch changed: no sticky decision survives.
- (void)_slothEResetPauseGate
{
    if (_slothPauseCancel != nullptr) {
        _slothPauseCancel->store(true);
        _slothPauseCancel.reset();
    }
    ++_slothPauseKeySeq;
    _slothPausePins.clear();
    _slothPauseReadings.clear();
    _slothPauseCoverage = 0;
    _slothPauseGenerationDone = 0;
    [self _slothEResetLegalEntry];
}

// The pause pass' decisions no longer hold from reading `position` on (a pick on
// that word, or a phrase pick): the per-key gate takes over there until the next pause.
- (void)_slothEDropStickyPinsFrom:(size_t)position
{
    _slothPauseCoverage = std::min(_slothPauseCoverage, position);
    auto stale = [position](const McBopomofoSlothE::WalkPin &pin) { return pin.start + pin.len > position; };
    _slothPausePins.erase(std::remove_if(_slothPausePins.begin(), _slothPausePins.end(), stale), _slothPausePins.end());
    _slothLastPins.erase(std::remove_if(_slothLastPins.begin(), _slothLastPins.end(), [&stale](const McBopomofoSlothE::WalkPin &pin) { return pin.sticky && stale(pin); }), _slothLastPins.end());
    _slothPauseGenerationDone = 0;
}

// A pick of a candidate whose reading has k syllables at loc rewrites a node that
// starts within k - 1 readings before loc.
- (void)_slothEDropStickyPinsForPickAt:(size_t)loc reading:(NSString *)reading
{
    if (_slothPauseCoverage == 0) {
        return;
    }
    size_t k = 1;
    for (NSUInteger i = 0; i < reading.length; ++i) {
        k += [reading characterAtIndex:i] == '-' ? 1 : 0;
    }
    [self _slothEDropStickyPinsFrom:loc + 1 >= k ? loc + 1 - k : 0];
}

// The pins a per-key result is applied with: the last pause pass' decisions for the
// readings that are still where it left them (a pass is authoritative there: an
// earlier left-gate pin on a node it did not pin is superseded), plus the per-key
// gate's pins for everything after them.
- (std::vector<McBopomofoSlothE::WalkPin>)_slothEMergeStickyPins:(const std::vector<McBopomofoSlothE::WalkPin> &)left
{
    if (_slothPauseCoverage == 0) {
        return left;
    }
    const std::vector<std::string> &readings = _grid->readings();
    size_t common = 0;
    while (common < _slothPauseReadings.size() && common < readings.size() && _slothPauseReadings[common] == readings[common]) {
        ++common;
    }
    size_t covered = std::min(_slothPauseCoverage, common);
    std::vector<McBopomofoSlothE::WalkPin> out;
    for (const auto &pin : _slothPausePins) {
        if (pin.start + pin.len <= covered) {
            out.push_back(pin);
        }
    }
    for (const auto &pin : left) {
        if (pin.start + pin.len > covered) {
            out.push_back(pin);
        }
    }
    return out;
}

// After a key (or a mouse pick): arm the pause timer. Skipped when nothing new would
// be checked (this generation's pass was applied) or the gate cannot run.
- (void)_slothESchedulePauseGate
{
    if (_grid->length() == 0 || [self _activeSlothEEngine] == nullptr || ![self _slothEDecoderActive]) {
        return;
    }
    // v3.2b: the correction entry of the syllable at the cursor is computed at the pause too
    BOOL gateWanted = Preferences.slothEPauseGateEnabled && _slothPauseGenerationDone != _slothGeneration;
    if (!gateWanted && !Preferences.slothETypoEntryEnabled) {
        return;
    }
    uint64_t seq = _slothPauseKeySeq;
    __weak KeyHandler *weakSelf = self;
    dispatch_block_t fire = ^{
        [weakSelf _slothEPauseTimerFired:seq];
    };
    NSTimeInterval delay = _slothEPauseDelayMilliseconds / 1000.0;
    if (_slothEPauseScheduler != nil) {
        _slothEPauseScheduler(delay, fire);
    } else {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(delay * NSEC_PER_SEC)), dispatch_get_main_queue(), fire);
    }
}

- (void)_slothEPauseTimerFired:(uint64_t)seq
{
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    if (seq != _slothPauseKeySeq || engine == nullptr || ![self _slothEDecoderActive] || _grid->length() == 0) {
        return;
    }
    id<KeyHandlerDelegate> delegate = _delegate;
    if (![delegate respondsToSelector:@selector(keyHandlerCanRefreshComposingBuffer:)] || ![delegate keyHandlerCanRefreshComposingBuffer:self]) {
        return;  // a candidate window or another state is up: nothing is replaced under it
    }
    if (!Preferences.slothEPauseGateEnabled || _slothPauseGenerationDone == _slothGeneration) {
        [self _slothEStartLegalJobAtCursor:@"pause"];  // no gate pass to wait for
        return;
    }
    SlothERuntime *runtime = _slothERuntime;
    uint64_t generation = _slothGeneration;
    std::shared_ptr<McBopomofoSlothE::PipelineSlot> slot = _slothSlot;
    slot->latestRequested.store(generation);  // older per-key jobs are stale from here on
    std::vector<std::string> readings = _grid->readings();
    McBopomofoSlothE::PipelineConfig config;
    config.inWalk = [runtime inWalkParams];
    config.decoder = McBopomofoSlothE::DecoderParams::V2();  // v3.4: the pause gate keeps its v3.2a rule (lambda 2); off by default
    config.useDecoder = YES;
    config.recordTrace = [self _corrOn];  // v3.4q
    config.encoderContext = _slothCarried.encoderReadings();
    config.decoderContext = _slothCarried.decoderText();
    std::shared_ptr<McBopomofoSlothE::SlothEGrid> snapshot = _grid->snapshot();
    McBopomofoSlothE::Decoder *decoder = [runtime decoder];
    McBopomofoSlothE::DecoderScoreCache *scoreCache = [runtime decoderScoreCache];
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    if (_slothPauseCancel != nullptr) {
        _slothPauseCancel->store(true);
    }
    _slothPauseCancel = cancel;
    auto start = std::chrono::steady_clock::now();
    __weak KeyHandler *weakSelf = self;
    [runtime submitSideComputeJob:^{
        auto isStale = [cancel, slot, generation] {
            return cancel->load() || slot->latestRequested.load() != generation;
        };
        McBopomofoSlothE::PauseGateResult result = McBopomofoSlothE::RunPauseGate(engine, decoder, scoreCache, config, generation, readings, snapshot.get(), isStale);
        dispatch_async(dispatch_get_main_queue(), ^{
            [weakSelf _slothEDidFinishPauseGate:result readings:readings cancel:cancel start:start];
            (void)runtime;
        });
    }];
}

- (void)_slothEDidFinishPauseGate:(const McBopomofoSlothE::PauseGateResult &)result readings:(const std::vector<std::string> &)readings cancel:(const std::shared_ptr<std::atomic<bool>> &)cancel start:(std::chrono::steady_clock::time_point)start
{
    SlothERuntime *runtime = _slothERuntime;
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    auto note = ^(NSString *outcome, NSInteger changed, double totalMs) {
        [runtime notePauseGateWithBufferLength:readings.size() requests:result.requests calls:result.decoderCalls cached:result.decoderCached noDecision:result.noDecision pins:static_cast<NSInteger>(result.pins.size()) changedChars:changed forwardMilliseconds:result.forwardMs decoderMilliseconds:result.decoderMs totalMilliseconds:totalMs result:outcome];
    };
    if (result.skipped) {
        note(@"skipped", 0, -1);
        return;
    }
    if (result.encoderFailed || result.encoder == nullptr) {
        note(@"failed", 0, -1);
        return;
    }
    if (result.stale || cancel->load() || result.generation != _slothGeneration || readings != _grid->readings() || engine == nullptr || !Preferences.slothEPauseGateEnabled || ![self _slothEDecoderActive]) {
        note(@"stale", 0, -1);
        return;
    }
    id<KeyHandlerDelegate> delegate = _delegate;
    if (![delegate respondsToSelector:@selector(keyHandlerCanRefreshComposingBuffer:)] || ![delegate keyHandlerCanRefreshComposingBuffer:self]) {
        note(@"deferred", 0, -1);
        return;
    }
    // Apply: this pass' decisions are the sticky ones (all readings covered).
    _slothPausePins = result.pins;
    for (auto &pin : _slothPausePins) {
        pin.sticky = true;
    }
    _slothPauseReadings = readings;
    _slothPauseCoverage = readings.size();
    std::string before = McBopomofoSlothE::WalkText(_latestWalk);
    McBopomofoSlothE::PipelineResult applied;
    applied.generation = result.generation;
    applied.encoder = result.encoder;
    applied.decoderDone = true;
    applied.decoderStage = McBopomofoSlothE::DecoderStage::kScored;
    applied.trace = result.trace;
    [self _slothEApplyPipelineResult:applied engine:engine];
    _slothPauseGenerationDone = _slothGeneration;
    std::string after = McBopomofoSlothE::WalkText(_latestWalk);
    NSInteger changed = SlothEChangedChars(before, after);
    if (before != after && [delegate respondsToSelector:@selector(keyHandler:didRefreshComposingBufferWithState:)]) {
        [delegate keyHandler:self didRefreshComposingBufferWithState:[self buildInputtingState]];
    }
    note(@"applied", changed, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    [self _slothEStartLegalJobAtCursor:@"pause"];  // v3.2b: after the gate, so the left text is the one that stays
}

#pragma mark - SlothE correction entry for a legal-but-wrong syllable (v3.2b)

// The last slot of page 1 is where the entry goes. PLAN.md §18: it is also where
// ③'s English original will go; when both exist the entry moves to the slot before
// it. ponytail: ③ is not built, so nothing reserves the last slot yet; when it is,
// set this to 1 (the English original then takes slot pageSize, the entry pageSize - 1).
static const NSUInteger kSlothELegalEntryReservedSlots = 0;

// The candidate window's page size (CandidateUI: the key labels; fewer than 4 keys = the default 9).
static NSUInteger SlothECandidatePageSize(void)
{
    NSString *keys = Preferences.candidateKeys;
    return keys.length >= 4 ? keys.length : Preferences.defaultCandidateKeys.length;
}

// Bopomofo mode, the switch on, both models there and the decoder's next-token function loaded once.
- (BOOL)_slothELegalEntryActive
{
    if (!Preferences.slothETypoEntryEnabled || [self _activeSlothEEngine] == nullptr || ![self _slothEDecoderActive]) {
        return NO;
    }
    McBopomofoSlothE::Decoder *decoder = [_slothERuntime decoder];
    return decoder != nullptr && decoder->hasFirstChars();
}

- (void)_slothECancelLegalJobIfRunning
{
    std::shared_ptr<SlothELegalJob> job = _slothLegalJob;
    if (job == nullptr) {
        return;
    }
    bool done = false;
    {
        std::lock_guard<std::mutex> lock(job->mu);
        done = job->done;
    }
    if (!done) {  // a finished job's scores stay for the window
        job->cancelled.store(true);
        _slothLegalJob.reset();
    }
}

- (void)_slothEResetLegalEntry
{
    if (_slothLegalJob != nullptr) {
        _slothLegalJob->cancelled.store(true);
    }
    _slothLegalJob.reset();
    _slothLegalShownJob.reset();
}

- (NSUInteger)slothELegalJobsStarted
{
    return _slothLegalJobsStarted;
}

// Is `job` the entry of reading `pos` of this buffer, in this context?
- (BOOL)_slothELegalJob:(const std::shared_ptr<SlothELegalJob> &)job matchesPosition:(size_t)pos left:(const std::string &)left context:(const std::vector<std::string> &)context
{
    return job != nullptr && !job->cancelled.load() && job->pos == pos && job->readings == _grid->readings() && job->left == left && job->context == context;
}

// Starts the entry job for reading `pos` (main thread: the plan needs the language
// model): the syllable must be legal Zhuyin. A job for the same syllable in the same
// buffer and context is reused unless it ended for want of the next-token function.
- (void)_slothEStartLegalJobAt:(size_t)pos trigger:(NSString *)trigger
{
    if (![self _slothELegalEntryActive] || pos >= _grid->length()) {
        return;
    }
    const std::vector<std::string> &readings = _grid->readings();
    const std::string &typed = readings[pos];
    if (!McBopomofoSlothE::IsZhuyinReading(typed) || !_languageModel->hasUnigrams(typed)) {
        return;
    }
    std::string left = _slothCarried.decoderText() + [self _slothEDisplayedTextBefore:pos];
    std::vector<std::string> context = _slothCarried.encoderReadings();
    if ([self _slothELegalJob:_slothLegalJob matchesPosition:pos left:left context:context]) {
        std::lock_guard<std::mutex> lock(_slothLegalJob->mu);
        if (!(_slothLegalJob->done && _slothLegalJob->result.retry)) {
            return;
        }
    }
    if (_slothLegalJob != nullptr) {
        _slothLegalJob->cancelled.store(true);
    }
    auto job = std::make_shared<SlothELegalJob>();
    job->pos = pos;
    job->readings = readings;
    job->left = left;
    job->context = context;
    job->trigger = trigger.UTF8String;
    job->plan = McBopomofoSlothE::MakeLegalTypoPlan(_grid, pos, *_languageModel);
    job->base = _grid->snapshot();
    job->start = std::chrono::steady_clock::now();
    _slothLegalJob = job;
    ++_slothLegalJobsStarted;
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    McBopomofoSlothE::Decoder *decoder = [_slothERuntime decoder];
    McBopomofoSlothE::InWalkParams params = [_slothERuntime inWalkParams];
    [_slothERuntime submitSideComputeJob:^{
        McBopomofoSlothE::LegalTypoResult result;
        bool ran = McBopomofoSlothE::ScoreLegalTypo(engine, decoder, *job->base, job->plan, job->readings, job->context, job->left, params, job->cancelled, &result);
        std::lock_guard<std::mutex> lock(job->mu);
        if (ran) {
            job->result = result;
            job->readyMs = result.finished ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->start).count() : -1;
        }
        job->base.reset();
        job->done = true;
    }];
}

// The syllable the candidate window opens on: what the cursor is on.
- (void)_slothEStartLegalJobAtCursor:(NSString *)trigger
{
    if (_grid->length() == 0 || !_bpmfReadingBuffer->isEmpty()) {
        return;
    }
    [self _slothEStartLegalJobAt:static_cast<size_t>(self.actualCandidateCursorIndex) trigger:trigger];
}

- (nullable NSArray<NSString *> *)slothELegalEntryForTesting
{
    std::shared_ptr<SlothELegalJob> job = _slothLegalJob;
    if (job == nullptr || _grid->length() == 0) {
        return nil;
    }
    size_t pos = static_cast<size_t>(self.actualCandidateCursorIndex);
    std::string left = _slothCarried.decoderText() + [self _slothEDisplayedTextBefore:pos];
    if (![self _slothELegalJob:job matchesPosition:pos left:left context:_slothCarried.encoderReadings()]) {
        return nil;
    }
    std::lock_guard<std::mutex> lock(job->mu);
    if (!job->done || !job->result.finished || !job->result.offered) {
        return nil;
    }
    return @[ @(job->result.reading.c_str()), @(job->result.value.c_str()) ];
}

- (void)slothEInstallLegalEntryForTestingWithReading:(NSString *)reading value:(NSString *)value
{
    if (_grid->length() == 0) {
        return;
    }
    size_t pos = static_cast<size_t>(self.actualCandidateCursorIndex);
    auto job = std::make_shared<SlothELegalJob>();
    job->pos = pos;
    job->readings = _grid->readings();
    job->left = _slothCarried.decoderText() + [self _slothEDisplayedTextBefore:pos];
    job->context = _slothCarried.encoderReadings();
    job->trigger = "test";
    job->done = true;
    job->readyMs = 1.5;
    job->result.finished = true;
    job->result.offered = true;
    job->result.reading = reading.UTF8String;
    job->result.value = value.UTF8String;
    _slothLegalJob = job;
}

// Called with the candidates of a window that is being built for the syllable at
// the cursor: puts the entry into the last slot of page 1 (appends it when the
// list is shorter than a page) when its scores are there. Never waits: if they are
// not, the window is built without it and the job is started for the next time.
- (void)_slothEAddLegalEntryTo:(NSMutableArray *)candidates
{
    _slothLegalShownJob.reset();
    if (![self _slothELegalEntryActive] || _grid->length() == 0) {
        return;
    }
    size_t pos = static_cast<size_t>(self.actualCandidateCursorIndex);
    const std::vector<std::string> &readings = _grid->readings();
    if (pos >= readings.size() || !McBopomofoSlothE::IsZhuyinReading(readings[pos]) || !_languageModel->hasUnigrams(readings[pos])) {
        return;
    }
    std::string left = _slothCarried.decoderText() + [self _slothEDisplayedTextBefore:pos];
    std::vector<std::string> context = _slothCarried.encoderReadings();
    std::shared_ptr<SlothELegalJob> job = _slothLegalJob;
    if (![self _slothELegalJob:job matchesPosition:pos left:left context:context]) {
        [self _slothEStartLegalJobAt:pos trigger:@"open"];  // for the next time; this window goes without
        [_slothERuntime noteLegalEntryEvent:@"not_ready" slot:0 candidates:candidates.count readyMilliseconds:-1 trigger:@"open"];
        return;
    }
    McBopomofoSlothE::LegalTypoResult result;
    double readyMs = -1;
    bool done = false;
    {
        std::lock_guard<std::mutex> lock(job->mu);
        done = job->done;
        result = job->result;
        readyMs = job->readyMs;
    }
    if (!done || result.retry) {
        if (done) {
            [self _slothEStartLegalJobAt:pos trigger:@"open"];
        }
        [_slothERuntime noteLegalEntryEvent:@"not_ready" slot:0 candidates:candidates.count readyMilliseconds:-1 trigger:@(job->trigger.c_str())];
        return;
    }
    if (!result.finished || !result.offered) {
        return;  // scored: nothing to correct here
    }
    NSString *reading = @(result.reading.c_str());
    NSString *value = @(result.value.c_str());
    InputStateCandidate *entry = [[InputStateCandidate alloc] initWithReading:reading value:value displayText:[NSString stringWithFormat:@"%@ %@", value, reading] rawValue:value];
    entry.isLegalTypoEntry = YES;
    NSUInteger pageSize = SlothECandidatePageSize();
    NSUInteger slot = std::min<NSUInteger>(candidates.count, pageSize - 1 - kSlothELegalEntryReservedSlots);
    [candidates insertObject:entry atIndex:slot];
    _slothLegalShownJob = job;
    [_slothERuntime noteLegalEntryEvent:@"offered" slot:static_cast<NSInteger>(slot) + 1 candidates:candidates.count readyMilliseconds:readyMs trigger:@(job->trigger.c_str())];
}

- (void)slothEApplyLegalTypoCorrectionWithReading:(NSString *)reading slot:(NSInteger)slot originalCursorIndex:(NSInteger)originalCursorIndex
{
    std::shared_ptr<SlothELegalJob> job = _slothLegalShownJob;
    _slothLegalShownJob.reset();
    std::string corrected = reading.UTF8String;
    if (job == nullptr || job->readings != _grid->readings() || job->pos >= _grid->length() || !_languageModel->hasUnigrams(corrected)) {
        _grid->setCursor(static_cast<size_t>(std::max<NSInteger>(originalCursorIndex, 0)));  // the buffer moved on: change nothing
        return;
    }
    [_slothERuntime noteLegalEntryEvent:@"chosen" slot:slot + 1 candidates:0 readyMilliseconds:job->readyMs trigger:@(job->trigger.c_str())];
    size_t pos = job->pos;
    [self _slothEDropStickyPinsFrom:pos];
    [self _slothEResetLegalEntry];
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> corrBefore;  // v3.4q
    if ([self _corrOn]) {
        corrBefore = std::make_shared<McBopomofoSlothE::CorrSnapshot>([self _corrSnapshot:NO]);
    }
    _grid->setCursor(pos + 1);
    _grid->deleteReadingBeforeCursor();
    _grid->insertReading(corrected);  // the cursor is at pos + 1 again
    _grid->setCursor(std::min(static_cast<size_t>(std::max<NSInteger>(originalCursorIndex, 0)), _grid->length()));
    [self _walk];
    if (corrBefore != nullptr) {
        [self _corrNoteLegalTypoPickBefore:corrBefore position:pos reading:reading slot:slot];
    }
    [self _slothESchedulePauseGate];
}

#pragma mark - SlothE correction log (v3.4q)

// The opt-in log of the user's corrections (hidden preference SlothECorrectionLogEnabled, default off; see
// SlothECorrectionLog.h and SlothECorrection.h). All of it is reporting: it reads the state of the walk on screen
// and changes nothing the input method shows or decides. Everything is guarded by `_corrOn`, one cached Bool.

static const McBopomofoSlothE::CorrNode *CorrNodeAt(const McBopomofoSlothE::CorrSnapshot &snap, size_t cursor)
{
    for (const auto &n : snap.nodes) {
        if (cursor >= n.start && cursor < n.start + n.len) {
            return &n;
        }
    }
    return snap.nodes.empty() ? nullptr : &snap.nodes.back();  // the cursor at the end: the last node
}

- (BOOL)_corrOn
{
    BOOL on = _slothERuntime.correctionLog.enabled;
    if (on) {
        _corrDirty = YES;  // everything that keeps log state asks first
    }
    return on;
}

- (BOOL)_corrIsOverrideSuggestion:(const Formosa::Gramambular2::ReadingGrid::NodePtr &)node
{
    for (const auto &weak : _corrOverrideNodes) {
        if (weak.lock() == node) {
            return YES;
        }
    }
    return NO;
}

// The buffer as it is on screen: readings, text, carried context and who chose each node.
- (McBopomofoSlothE::CorrSnapshot)_corrSnapshot:(BOOL)assignBuffer
{
    McBopomofoSlothE::CorrSnapshot snap;
    if (assignBuffer && _corrBuf == 0) {
        _corrBuf = [_slothERuntime.correctionLog nextBufferID];
    }
    snap.buf = _corrBuf;
    if (_slothEClientID.length > 0) {
        snap.app = _slothEClientID.UTF8String;
    }
    snap.ai = [self _slothEStateName].UTF8String;
    snap.readings = _grid->readings();
    snap.ctx = _slothCarried.decoderText();
    Formosa::Gramambular2::ReadingGrid::WalkResult stock = _grid->walk();
    snap.nodes = McBopomofoSlothE::CorrAttributeNodes(
        _latestWalk, stock, _corrShownPins,
        [self](const Formosa::Gramambular2::ReadingGrid::NodePtr &node) { return [self _corrIsOverrideSuggestion:node] == YES; },
        _grid->readingSeparator(),
        [self](const Formosa::Gramambular2::ReadingGrid::NodePtr &node) { return [self _learnedIsLearnedNode:node] == YES; });
    for (const auto &n : snap.nodes) {
        snap.shown += n.text;
    }
    return snap;
}

- (McBopomofoSlothE::CorrEvent)_corrEvent:(const char *)kind snapshot:(McBopomofoSlothE::CorrSnapshot)snap
{
    McBopomofoSlothE::CorrEvent e;
    e.kind = kind;
    e.id = [_slothERuntime.correctionLog nextEventID];
    e.snap = std::move(snap);
    return e;
}

// The block (and the event it builds from) belongs to the writer's queue from here on.
- (void)_corrEmit:(const McBopomofoSlothE::CorrEvent &)event
{
    McBopomofoSlothE::CorrEvent copy = event;
    [_slothERuntime.correctionLog enqueueEvent:^NSDictionary<NSString *, id> * {
        return McBopomofoSlothE::CorrEventDictionary(copy);
    }];
}

- (void)_corrResetState
{
    _corrDirty = NO;
    _corrBuf = 0;
    _corrPicks = 0;
    _corrDeletes = 0;
    _corrShownPins.clear();
    _corrOverrideNodes.clear();
    _corrTrace.reset();
    _corrTraceReadings.clear();
    _corrPickWindow = nil;
    _corrSuppressPick = NO;
    _corrWindow.clear();
    _corrPendingPick = 0;
    _corrPendingShown.reset();
    _corrCleared.reset();
    _corrTail.clear();
    _corrHasCommit = NO;
    _corrRetype = McBopomofoSlothE::CorrRetypeState();
}

// The first key of a composing buffer. The switch is the log's cached value (KVO follows the defaults key, and a client
// activation reads it again; nothing is read from the defaults here). With the log off, what an earlier session
// left is dropped once (`_corrDirty`); with it on, the previous buffer's commit, if there was one, is long done.
- (void)_corrBufferStarted
{
    if (![self _corrOn]) {
        if (_corrDirty) {
            [self _corrResetState];
        }
    } else if (_corrCleared != nullptr) {
        _corrCleared.reset();
    }
}

// clear(): the buffer goes. Keeps what the commit needs (it comes after this, from the controller), settles a
// pick_result that is still due, and starts the next buffer's counters.
- (void)_corrBufferCleared
{
    if (![self _corrOn]) {
        if (_corrCleared != nullptr) {
            _corrCleared.reset();
        }
        return;
    }
    if (_corrPendingPick != 0) {
        [self _corrResolvePending:@"cleared" usingPickShown:NO];
    }
    _corrCleared.reset();
    if (_grid->length() > 0) {
        _corrCleared = std::make_shared<McBopomofoSlothE::CorrSnapshot>([self _corrSnapshot:YES]);
        _corrClearedPicks = _corrPicks;
        _corrClearedDeletes = _corrDeletes;
    }
    _corrBuf = 0;
    _corrPicks = 0;
    _corrDeletes = 0;
    _corrShownPins.clear();
    _corrOverrideNodes.clear();
    _corrWindow.clear();
    _corrPickWindow = nil;
}

// The buffer was emptied by Backspace / Delete (no clear(), no commit): its events end here.
- (void)_corrBufferAbandoned
{
    if (_corrPendingPick != 0) {
        [self _corrResolvePending:@"cleared" usingPickShown:NO];
    }
    _corrBuf = 0;
    _corrPicks = 0;
    _corrDeletes = 0;
    _corrShownPins.clear();
    _corrOverrideNodes.clear();
    _corrWindow.clear();
    _corrPickWindow = nil;
}

// The user-override model just fixed the node at the cursor ("remembered picks"): it is that model's choice,
// not the user's, until the user picks on it.
- (void)_corrNoteOverrideSuggestion
{
    if (![self _corrOn]) {
        return;
    }
    auto node = _grid->findInSpan(static_cast<size_t>(self.actualCandidateCursorIndex), [](const Formosa::Gramambular2::ReadingGrid::NodePtr &n) {
        return n->isOverridden();
    });
    if (node.has_value()) {
        _corrOverrideNodes.push_back(*node);
    }
}

// After a pick the nodes it reset, and the node it fixed, are not the override model's any more.
- (void)_corrForgetOverrideNodesNotIn:(const Formosa::Gramambular2::ReadingGrid::NodePtr &)picked
{
    _corrOverrideNodes.erase(std::remove_if(_corrOverrideNodes.begin(), _corrOverrideNodes.end(),
                                 [&picked](const std::weak_ptr<Formosa::Gramambular2::ReadingGrid::Node> &weak) {
                                     auto node = weak.lock();
                                     return node == nullptr || !node->isOverridden() || node == picked;
                                 }),
        _corrOverrideNodes.end());
}

// A candidate / Tab pick, just applied (the grid is re-walked). `before` is the buffer as it was.
- (void)_corrNotePickBefore:(const std::shared_ptr<McBopomofoSlothE::CorrSnapshot> &)before reading:(NSString *)reading value:(NSString *)value actualCursor:(size_t)actualCursor
{
    size_t accumulated = 0;
    auto it = _latestWalk.findNodeAt(actualCursor, &accumulated);
    Formosa::Gramambular2::ReadingGrid::NodePtr picked = it != _latestWalk.nodes.cend() ? *it : nullptr;
    [self _corrForgetOverrideNodesNotIn:picked];
    if (_corrSuppressPick || before == nullptr || picked == nullptr) {
        return;
    }
    const McBopomofoSlothE::CorrNode *old = CorrNodeAt(*before, actualCursor);
    if (old == nullptr || old->src == "literal") {
        return;  // punctuation, English letters, keypad: not a correction of what the models chose
    }
    size_t len = picked->spanningLength();
    int rank = -1;
    std::string r = reading.UTF8String;
    std::string v = value.UTF8String;
    for (size_t i = 0; i < _corrWindow.size(); ++i) {
        if (_corrWindow[i].first == r && _corrWindow[i].second == v) {
            rank = static_cast<int>(i);
            break;
        }
    }
    std::vector<std::string> top5;
    for (size_t i = 0; i < _corrWindow.size() && i < 5; ++i) {
        top5.push_back(_corrWindow[i].second);
    }
    NSString *window = _corrPickWindow != nil ? _corrPickWindow : @"candidate";
    [self _corrFinishPick:*before window:window.UTF8String start:accumulated - len len:len old:*old to:picked->value() rank:rank top5:top5 fromReading:"" toReading:"" withModels:YES];
}

// A phrase picked from the associated-phrases window. `start`: the prefix's position.
- (void)_corrNoteAssociatedPickBefore:(const std::shared_ptr<McBopomofoSlothE::CorrSnapshot> &)before start:(size_t)start phrase:(const std::string &)phrase
{
    const McBopomofoSlothE::CorrNode *old = CorrNodeAt(*before, start);
    // the phrase is one node of the walk now (the pick fixes it as a whole)
    size_t accumulated = 0;
    auto it = _latestWalk.findNodeAt(start, &accumulated);
    size_t phraseStart = old != nullptr ? old->start : start;
    size_t phraseLen = McBopomofoSlothE::Utf8Length(phrase);
    if (it != _latestWalk.nodes.cend() && (*it)->value() == phrase) {
        phraseLen = (*it)->spanningLength();
        phraseStart = accumulated - phraseLen;
    }
    size_t position = 0;
    for (const auto &node : _latestWalk.nodes) {  // the nodes the phrase now covers are the user's
        size_t end = position + node->spanningLength();
        if (position < phraseStart + phraseLen && end > phraseStart) {
            [self _corrForgetOverrideNodesNotIn:node];
        }
        position = end;
    }
    if (old == nullptr || old->src == "literal") {
        return;
    }
    [self _corrFinishPick:*before window:"associated" start:phraseStart len:phraseLen old:*old to:phrase rank:-1 top5:std::vector<std::string>() fromReading:"" toReading:"" withModels:NO];
}

// A syllable picked in the window of an illegal reading: the reading is inserted with the char fixed.
- (void)_corrNoteTypoPickBefore:(const std::shared_ptr<McBopomofoSlothE::CorrSnapshot> &)before typed:(const std::string &)typed reading:(NSString *)reading value:(NSString *)value rank:(NSInteger)rank node:(size_t)node
{
    size_t accumulated = 0;
    auto it = _latestWalk.findNodeAt(node, &accumulated);
    [self _corrForgetOverrideNodesNotIn:(it != _latestWalk.nodes.cend() ? *it : nullptr)];
    if (before == nullptr) {
        return;
    }
    McBopomofoSlothE::CorrNode old;  // the illegal reading as typed is not a node of any walk
    old.start = node;
    old.len = 0;
    old.text = typed;
    old.src = "typed";
    std::vector<std::string> top5;
    for (size_t i = 0; i < _corrWindow.size() && i < 5; ++i) {
        top5.push_back(_corrWindow[i].second);
    }
    [self _corrFinishPick:*before window:"typo" start:node len:1 old:old to:value.UTF8String rank:static_cast<int>(rank) top5:top5 fromReading:typed toReading:reading.UTF8String withModels:NO];
}

// The correction entry of a legal-but-wrong syllable was picked: its reading replaced the typed one.
- (void)_corrNoteLegalTypoPickBefore:(const std::shared_ptr<McBopomofoSlothE::CorrSnapshot> &)before position:(size_t)pos reading:(NSString *)reading slot:(NSInteger)slot
{
    size_t accumulated = 0;
    auto it = _latestWalk.findNodeAt(pos, &accumulated);
    Formosa::Gramambular2::ReadingGrid::NodePtr now = it != _latestWalk.nodes.cend() ? *it : nullptr;
    const McBopomofoSlothE::CorrNode *old = CorrNodeAt(*before, pos);
    if (old == nullptr || now == nullptr) {
        return;
    }
    std::vector<std::string> top5;
    for (size_t i = 0; i < _corrWindow.size() && i < 5; ++i) {
        top5.push_back(_corrWindow[i].second);
    }
    std::string typed = pos < before->readings.size() ? before->readings[pos] : std::string();
    [self _corrFinishPick:*before window:"legal_typo" start:accumulated - now->spanningLength() len:now->spanningLength() old:*old to:now->value() rank:static_cast<int>(slot) top5:top5 fromReading:typed toReading:reading.UTF8String withModels:NO];
}

// Builds and sends the pick event, and arms its pick_result.
- (void)_corrFinishPick:(const McBopomofoSlothE::CorrSnapshot &)before window:(const char *)window start:(size_t)start len:(size_t)len old:(const McBopomofoSlothE::CorrNode &)old to:(const std::string &)to rank:(int)rank top5:(std::vector<std::string>)top5 fromReading:(const std::string &)fromReading toReading:(const std::string &)toReading withModels:(BOOL)withModels
{
    McBopomofoSlothE::CorrSnapshot snap = before;
    if (_corrBuf == 0) {
        _corrBuf = [_slothERuntime.correctionLog nextBufferID];
    }
    snap.buf = _corrBuf;
    McBopomofoSlothE::CorrEvent e = [self _corrEvent:"pick" snapshot:std::move(snap)];
    e.window = window;
    e.start = start;
    e.len = len;
    e.fromStart = old.start;
    e.fromLen = old.len;
    e.from = old.text;
    e.fromSrc = old.src;
    e.to = to;
    e.rank = rank;
    e.top5 = std::move(top5);
    e.fromReading = fromReading;
    e.toReading = toReading;
    if (withModels) {
        McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
        if (engine != nullptr) {
            std::vector<std::string> carried = _slothCarried.encoderReadings();
            std::shared_ptr<const McBopomofoSlothE::ForwardResult> result = engine->lookup(e.snap.readings, &carried);
            if (result != nullptr && result->length() == e.snap.readings.size()) {
                std::vector<std::string> shownAt(e.snap.readings.size());  // the shown char at each position, "" where unknown
                for (const auto &n : e.snap.nodes) {
                    std::vector<std::string> chars = McBopomofoSlothE::Utf8Chars(n.text);
                    for (size_t k = 0; chars.size() == n.len && k < n.len && n.start + k < shownAt.size(); ++k) {
                        shownAt[n.start + k] = chars[k];
                    }
                }
                std::string fromSpan;
                for (size_t p = start; p < start + len && p < shownAt.size(); ++p) {
                    fromSpan += shownAt[p];
                }
                e.enc = McBopomofoSlothE::CorrEncoderTop(*result, engine->vocabulary(), start, len, fromSpan, to);
            }
        }
        if (_corrTrace != nullptr && _corrTraceReadings == e.snap.readings) {
            size_t lo = std::min(start, old.start);
            size_t hi = std::max(start + len, old.start + old.len);
            for (const auto &entry : _corrTrace->entries) {
                if (entry.start < hi && entry.start + entry.len > lo) {
                    e.dec.push_back(entry);
                }
            }
            e.decPass = _corrTrace->pass;
        }
    }
    ++_corrPicks;
    [self _corrEmit:e];
    // its pick_result: when the pass the pick queued has been applied, or has settled some other way
    _corrPendingPick = e.id;
    _corrPendingGeneration = _slothGeneration;
    _corrPendingShown = std::make_shared<McBopomofoSlothE::CorrSnapshot>([self _corrSnapshot:YES]);
    if ([self _activeSlothEEngine] == nullptr || _grid->length() == 0) {
        [self _corrResolvePending:@"none" usingPickShown:YES];  // no model pass follows: the buffer is what it is
    }
}

// usingPickShown: the grid changed after the pick (the walk on screen is not the grid's any more), so the
// buffer right after the pick is what is reported.
- (void)_corrResolvePending:(NSString *)outcome usingPickShown:(BOOL)usingPickShown
{
    uint64_t of = _corrPendingPick;
    if (of == 0) {
        return;
    }
    _corrPendingPick = 0;
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> provisional = std::move(_corrPendingShown);
    _corrPendingShown.reset();
    if (![self _corrOn]) {
        return;
    }
    McBopomofoSlothE::CorrSnapshot snap = (usingPickShown && provisional != nullptr) ? *provisional : [self _corrSnapshot:YES];
    McBopomofoSlothE::CorrEvent e = [self _corrEvent:"pick_result" snapshot:std::move(snap)];
    e.of = of;
    e.outcome = outcome.UTF8String;
    [self _corrEmit:e];
}

// Backspace / Delete is about to remove the reading at `position`.
- (void)_corrNoteDeleteKey:(NSString *)key position:(size_t)position
{
    if (![self _corrOn]) {
        return;
    }
    McBopomofoSlothE::CorrSnapshot snap = [self _corrSnapshot:NO];
    const McBopomofoSlothE::CorrNode *node = CorrNodeAt(snap, position);
    if (node == nullptr || node->src == "literal" || position >= snap.readings.size()) {
        return;
    }
    if (_corrBuf == 0) {
        _corrBuf = [_slothERuntime.correctionLog nextBufferID];
    }
    snap.buf = _corrBuf;
    node = CorrNodeAt(snap, position);
    McBopomofoSlothE::CorrNode removed = *node;
    McBopomofoSlothE::CorrEvent e = [self _corrEvent:"delete" snapshot:std::move(snap)];
    e.key = key.UTF8String;
    e.cursor = _grid->cursor();
    e.removedReadings = {e.snap.readings[position]};
    std::vector<std::string> chars = McBopomofoSlothE::Utf8Chars(removed.text);
    e.removedText = (chars.size() == removed.len && position - removed.start < chars.size()) ? chars[position - removed.start] : removed.text;
    e.removedSrc = removed.src;
    ++_corrDeletes;
    [self _corrEmit:e];
}

- (void)_corrPushTailText:(const std::string &)text src:(const char *)src buf:(uint64_t)buf
{
    if (![self _corrOn]) {
        return;
    }
    for (const std::string &ch : McBopomofoSlothE::Utf8Chars(text)) {
        McBopomofoSlothE::CorrTailChar c;
        c.text = ch;
        c.src = src;
        c.buf = buf;
        _corrTail.push_back(std::move(c));
    }
    if (_corrTail.size() > McBopomofoSlothE::kCorrTailMax) {
        _corrTail.erase(_corrTail.begin(), _corrTail.end() - static_cast<ptrdiff_t>(McBopomofoSlothE::kCorrTailMax));
    }
}

// The controller inserted `text` into the client.
- (void)_corrNoteCommittedText:(const std::string &)text
{
    std::shared_ptr<McBopomofoSlothE::CorrSnapshot> cleared = std::move(_corrCleared);
    _corrCleared.reset();
    if (![self _corrOn]) {
        return;
    }
    double now = _slothEClock();
    // The text is that buffer's: what the buffer showed, possibly with the unfinished syllable after it (Return with a
    // reading in progress). A commit of anything else (a Caps Lock character, a Control+Return reading) is not.
    BOOL ofBuffer = cleared != nullptr && !cleared->shown.empty() && text.find(cleared->shown) != std::string::npos;
    if (ofBuffer) {
        if (_corrClearedPicks + _corrClearedDeletes > 0) {
            McBopomofoSlothE::CorrEvent e = [self _corrEvent:"commit" snapshot:*cleared];
            e.text = text;
            e.picks = _corrClearedPicks;
            e.deletes = _corrClearedDeletes;
            [self _corrEmit:e];
        }
        if (_corrRetype.active) {
            if (now - _corrRetype.lastAt <= McBopomofoSlothE::kRetypeWindowSeconds) {
                McBopomofoSlothE::CorrEvent e = [self _corrEvent:"retype_after_commit" snapshot:*cleared];
                e.text = text;
                e.deleted = _corrRetype.deleted;
                for (const auto &c : _corrRetype.tail) {
                    e.tail += c.text;
                    e.tailSrc.push_back(c.src);
                }
                e.prevBuf = _corrRetype.prevBuf;
                e.prevText = _corrRetype.prevText;
                e.afterCommitMs = _corrRetype.afterCommitMs;
                e.retypeMs = (now - _corrRetype.lastAt) * 1000.0;
                [self _corrEmit:e];
            }
            _corrRetype = McBopomofoSlothE::CorrRetypeState();
        }
    }
    // what the user can now Backspace into, and who chose it
    if (ofBuffer && text.compare(0, cleared->shown.size(), cleared->shown) == 0) {
        for (const auto &c : McBopomofoSlothE::CorrCharSources(cleared->nodes)) {
            McBopomofoSlothE::CorrTailChar tail;
            tail.text = c.first;
            tail.src = c.second;
            tail.buf = cleared->buf;
            _corrTail.push_back(std::move(tail));
        }
        [self _corrPushTailText:text.substr(cleared->shown.size()) src:"literal" buf:0];  // an unfinished syllable
        if (_corrTail.size() > McBopomofoSlothE::kCorrTailMax) {
            _corrTail.erase(_corrTail.begin(), _corrTail.end() - static_cast<ptrdiff_t>(McBopomofoSlothE::kCorrTailMax));
        }
    } else {
        [self _corrPushTailText:text src:"literal" buf:0];
    }
    _corrHasCommit = YES;
    _corrLastCommitAt = now;
    _corrLastCommitText = text;
}

// The carried context was reset (activate, deactivate, moved, idle, a navigation key ...): the tail the log
// remembers goes with it. A Backspace that dropped the context because it had gaps ("unverified_backspace") is
// itself the retype's first key, so the retype survives it.
- (void)_corrCarriedContextReset:(NSString *)reason
{
    _corrTail.clear();
    if (![reason isEqualToString:@"unverified_backspace"]) {
        if (_corrRetype.active) {
            _corrRetype = McBopomofoSlothE::CorrRetypeState();
        }
        _corrHasCommit = NO;
    }
    if ([reason isEqualToString:@"activate"]) {
        [_slothERuntime.correctionLog refreshEnabled];
    }
}

// Backspace with an empty buffer: the client deletes a char the input method committed. Within 60 s of a commit
// that starts (or goes on with) a retype; the char is the last one of the tail, approximately: the input method
// cannot see the document.
- (void)_corrNoteBackspaceInEmptyBuffer
{
    if (![self _corrOn]) {
        return;
    }
    double now = _slothEClock();
    if (!_corrHasCommit || now - _corrLastCommitAt > McBopomofoSlothE::kRetypeWindowSeconds) {
        _corrRetype = McBopomofoSlothE::CorrRetypeState();
        return;
    }
    McBopomofoSlothE::CorrTailChar item;
    if (!_corrTail.empty()) {
        item = _corrTail.back();
        _corrTail.pop_back();
    } else {
        item.text = "?";
        item.src = "unknown";
    }
    if (!_corrRetype.active) {
        _corrRetype = McBopomofoSlothE::CorrRetypeState();
        _corrRetype.active = true;
        _corrRetype.afterCommitMs = (now - _corrLastCommitAt) * 1000.0;
        _corrRetype.prevText = _corrLastCommitText;
    }
    if (_corrRetype.prevBuf == 0) {
        _corrRetype.prevBuf = item.buf;
    }
    ++_corrRetype.deleted;
    _corrRetype.tail.insert(_corrRetype.tail.begin(), std::move(item));
    _corrRetype.lastAt = now;
}

#pragma mark - SlothE English mode (v3.2c)

// v3.2i: the mode is process-wide (the controller keeps it and hands it to each client's handler when that client
// is activated); the controller turns it off when the input mode changes or the Shift-toggle switch is turned off.
- (void)setSlothEEnglishMode:(BOOL)value
{
    if (_slothEnglishMode && !value) {
        [_slothERuntime noteInputModeChange:@"zh" source:@"reset"];
    }
    _slothEnglishMode = value;
}

// The Shift-toggle switch is on and the input mode is Bopomofo (plain Bopomofo stays stock).
- (BOOL)_slothEShiftFeatureActive
{
    return Preferences.slothEShiftToggleEnabled && [_inputMode isEqualToString:InputModeBopomofo];
}

- (BOOL)_slothEEnglishModeActive
{
    return _slothEnglishMode && [self _slothEShiftFeatureActive];
}

// A literal in the composing buffer: a reading "_lit_x" (McBopomofoLM) whose only unigram is the char.
- (BOOL)_slothEInsertLiteral:(UniChar)c
{
    std::string reading = c == 0x20 ? std::string(" ") : std::string("_lit_") + std::string(1, static_cast<char>(c));
    if (!_languageModel->hasUnigrams(reading) || !_grid->insertReading(reading)) {
        return NO;
    }
    [self _walk];
    return YES;
}

// English mode (D3 / D6, PLAN.md §18): every printable ASCII key goes into the buffer with the case the
// event has (Caps Lock does not commit it): letters, digits, half-width punctuation, Space and
// Shift + Space as a space. In Chinese mode, Shift + letter (Letter Behavior "output upper-case directly")
// goes into the buffer too instead of committing it (M6). Command / Control / Option combinations and the
// numeric keypad are left to the code below (keypad characters with a buffer: F1 in the numpad branch).
// Space with nothing in the buffer is the app's. v3.2e F3: with nothing in the buffer, English mode sends
// a printable character out directly (no buffer); with a buffer it is a literal node as before.
- (BOOL)_slothEHandleLiteralInput:(KeyHandlerInput *)input state:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback errorCallback:(void (^)(void))errorCallback
{
    if (![self _slothEShiftFeatureActive] || input.isControlHold || input.isCommandHold || input.isOptionHold || input.isNumericPad) {
        return NO;
    }
    UniChar c = input.charCode;
    if (c < 0x20 || c > 0x7e) {
        return NO;
    }
    BOOL shiftLetter = input.isShiftHold && c >= 'A' && c <= 'Z' && Preferences.letterBehavior == 0;
    if (!_slothEnglishMode && !shiftLetter) {
        return NO;
    }
    if (c == 0x20 && _grid->length() == 0 && _bpmfReadingBuffer->isEmpty()) {
        return NO;
    }
    if (_slothEnglishMode && _grid->length() == 0 && _bpmfReadingBuffer->isEmpty() && c >= 0x21 && input.inputText.length == 1 &&
        ![state isKindOfClass:[InputStateNotEmpty class]]) {
        // v3.2e F3: English mode with nothing in the buffer: the character goes out at once, with the case the
        // event has (as the Caps Lock path does, but without lower-casing), no composing buffer. The IME inserts
        // it itself (the controller's commit), so it is carried and the expected caret moves like any commit.
        [self clear];
        InputStateEmpty *emptyState = [[InputStateEmpty alloc] init];
        stateCallback(emptyState);
        InputStateCommitting *committingState = [[InputStateCommitting alloc] initWithPoppedText:input.inputText];
        stateCallback(committingState);
        stateCallback(emptyState);
        return YES;
    }
    if (!_languageModel->hasUnigrams(c == 0x20 ? std::string(" ") : std::string("_lit_") + std::string(1, static_cast<char>(c)))) {
        return NO;  // (nothing to insert: leave a pending reading alone)
    }
    if (!_bpmfReadingBuffer->isEmpty()) {
        // v3.2d: an unfinished Zhuyin reading (e.g. su, no tone yet) turns into the letters that spell it
        // (as at a Shift tap, D5), then the literal follows: Shift + A after su gives suA, not a beep.
        [self _slothEConvertPendingReadingToLetters];
    }
    if (![self _slothEInsertLiteral:c]) {
        return NO;
    }
    stateCallback([self buildInputtingState]);
    return YES;
}

// D5: a Zhuyin reading in progress becomes the letters that spell it on the current layout, in the buffer as English.
- (void)_slothEConvertPendingReadingToLetters
{
    std::string keys;
    const Formosa::Mandarin::BopomofoKeyboardLayout *layout = _bpmfReadingBuffer->keyboardLayout();
    if (layout == Formosa::Mandarin::BopomofoKeyboardLayout::HanyuPinyinLayout()) {
        keys = _bpmfReadingBuffer->composedString();  // the pinyin letters as typed
    } else if (layout != nullptr) {
        keys = layout->keySequenceFromSyllable(_bpmfReadingBuffer->syllable());
    }
    [self _slothECancelTypoJob:YES];
    _bpmfReadingBuffer->clear();
    for (char k : keys) {
        [self _slothEInsertLiteral:static_cast<UniChar>(static_cast<unsigned char>(k))];
    }
}

- (BOOL)slothEToggleEnglishModeFromState:(InputState *)state stateCallback:(void (^)(InputState *))stateCallback
{
    if (![self _slothEShiftFeatureActive]) {
        return NO;
    }
    if (!([state isMemberOfClass:[InputStateEmpty class]] || [state isMemberOfClass:[InputStateEmptyIgnoringPreviousState class]] || [state isMemberOfClass:[InputStateInputting class]])) {
        return NO;  // a window, marking, or another mode is up
    }
    BOOL toEnglish = !_slothEnglishMode;
    NSString *source = @"tap";
    if (toEnglish && !_bpmfReadingBuffer->isEmpty()) {
        [self _slothEConvertPendingReadingToLetters];
        source = @"tap_reading";
    }
    _slothEnglishMode = toEnglish;
    [_slothERuntime noteInputModeChange:toEnglish ? @"en" : @"zh" source:source];
    if (_grid->length() > 0 || !_bpmfReadingBuffer->isEmpty()) {
        stateCallback([self buildInputtingState]);  // the marked text carries the mode
    }
    return YES;
}

// Keys whose outcome depends on the final walk: commits and candidate windows.
- (BOOL)_slothEKeyNeedsSettledWalk:(KeyHandlerInput *)input
{
    if (input.isEnter || input.charCode == 13) {
        return YES;
    }
    if (!_bpmfReadingBuffer->isEmpty()) {
        return NO;  // Space and the like still compose a syllable
    }
    return (input.charCode == 32 && ![self _slothEEnglishModeActive]) || input.isTab || input.isDown || input.isExtraChooseCandidateKey || (input.useVerticalMode && input.isVerticalModeOnlyChooseCandidateKey) || input.isControlHold;
}

// Makes _latestWalk the final in-walk result (encoder + decoder) for the
// current grid if it is there, or (wait == YES) arrives within
// commitWaitMilliseconds in total. If only the encoder stage made it, that is
// used ("partial"). Returns YES if _latestWalk changed.
- (BOOL)_slothESettleWaiting:(BOOL)wait
{
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    if (engine == nullptr || _grid->length() == 0) {
        return NO;
    }
    BOOL needDecoder = [self _slothEDecoderActive];
    if (_slothAppliedGeneration == _slothGeneration && (_slothAppliedDecoderDone || !needDecoder)) {
        return NO;
    }
    McBopomofoSlothE::PipelineResult result;
    auto start = std::chrono::steady_clock::now();
    BOOL got = _slothSlot->waitFor(_slothGeneration, wait ? _slothERuntime.commitWaitMilliseconds : 0, needDecoder, &result);
    double waitedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!got) {
        if (wait) {
            [_slothERuntime noteSettle:@"timeout" milliseconds:waitedMs];
        }
        return NO;
    }
    if (_slothAppliedGeneration == _slothGeneration && !result.decoderDone) {
        return NO;  // nothing newer than what is applied
    }
    double ms = [self _slothEApplyPipelineResult:result engine:engine];
    [_slothERuntime noteInWalkMilliseconds:ms];
    NSString *kind = (needDecoder && !result.decoderDone) ? @"partial" : (waitedMs > 0.05 && wait ? @"waited" : @"ready");
    [_slothERuntime noteSettle:kind milliseconds:waitedMs];
    if (_corrPendingPick != 0 && _corrPendingGeneration == _slothGeneration) {  // v3.4q: the pick's pass, taken by a key
        [self _corrResolvePending:([kind isEqualToString:@"partial"] ? @"settled_partial" : @"settled") usingPickShown:NO];
    }
    return YES;
}

// Candidate order for the window: candidates whose span equals the walk
// node's span are sorted by SlothE-T score (sum of per-position log-probs),
// all others follow in McBopomofo order (run_sloth_rerank.py). Orthographic
// variants of the walk's form (e.g. 臺 for 台) never move above it. Returns
// the identity order whenever SlothE-T is inactive or the node is not Zhuyin.
// v3.0: then one other-span entry may jump to rank 1 (JumpAheadOrder).
- (std::vector<size_t>)_slothECandidateOrder:(const std::vector<Formosa::Gramambular2::ReadingGrid::Candidate> &)candidates
{
    std::vector<size_t> identity(candidates.size());
    std::iota(identity.begin(), identity.end(), 0);
    McBopomofoSlothE::Engine *engine = [self _activeSlothEEngine];
    if (engine == nullptr || candidates.empty()) {
        return identity;
    }
    auto start = std::chrono::steady_clock::now();
    size_t cursorPastNode = 0;
    auto nodeIter = _latestWalk.findNodeAt(static_cast<size_t>(self.actualCandidateCursorIndex), &cursorPastNode);
    if (nodeIter == _latestWalk.nodes.cend()) {
        return identity;
    }
    const auto &node = *nodeIter;
    const std::vector<std::string> &readings = _grid->readings();
    size_t spanLength = node->spanningLength();
    if (spanLength == 0 || cursorPastNode < spanLength || cursorPastNode > readings.size()) {
        return identity;
    }
    size_t spanStart = cursorPastNode - spanLength;
    const McBopomofoSlothE::Vocabulary &vocab = engine->vocabulary();
    for (size_t i = spanStart; i < cursorPastNode; ++i) {
        if (vocab.mapSyllable(readings[i]).how == McBopomofoSlothE::MapHow::kUnk) {
            return identity;  // punctuation, symbols, or other non-Zhuyin nodes
        }
    }
    // Never runs the model on the main thread: the pass for this buffer was
    // queued when the grid changed and the key handler settled it (waiting up
    // to the commit wait) before building the window. If it is still not
    // there, the window keeps stock order.
    std::vector<std::string> carried = _slothCarried.encoderReadings();
    std::shared_ptr<const McBopomofoSlothE::ForwardResult> result = engine->lookup(readings, &carried);
    if (result == nullptr || result->length() != readings.size()) {
        return identity;
    }

    // v3.0.2: a 1-syllable buffer sorts the same-span block by the LM score
    std::vector<McBopomofoSlothE::RerankItem> items = _grid->windowItems(candidates, node->reading(), spanStart, spanLength, *result, vocab);
    std::vector<size_t> order = McBopomofoSlothE::RerankOrder(items, node->value(), &engine->variants());
    if (Preferences.slothEDemoteShownCandidate) {
        order = McBopomofoSlothE::DemoteWalkValue(order, items, node->value(), &engine->variants());
    }
    // v3.0 jump-ahead (reports/window3b.md "C", delta 3): an entry on another
    // span moves to rank 1 when a pick of it gives a walk that scores at least
    // kJumpAheadDelta above the best same-span alternative. The walks re-run on
    // grid copies with the cached encoder result; no model runs here. Over
    // kJumpAheadBudgetMs (long buffer x large window) entries is empty: v2 order.
    std::vector<McBopomofoSlothE::PinnedEntry> entries = _grid->pinnedEntries(static_cast<size_t>(self.actualCandidateCursorIndex), candidates, *result, vocab, engine->variants(), [_slothERuntime inWalkParams], McBopomofoSlothE::kJumpAheadBudgetMs);
    if (!entries.empty()) {
        order = McBopomofoSlothE::JumpAheadOrder(order, entries, spanStart, spanLength, node->value(), McBopomofoSlothE::DisplayedChars(_latestWalk, readings.size()), &engine->variants());
    }
    [_slothERuntime noteRerankMilliseconds:std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()];
    return order;
}

- (InputStateChoosingCandidate *)_buildCandidateStateFromInputtingState:(InputStateInputting *)inputting useVerticalMode:(BOOL)useVerticalMode
{
    return [self _buildCandidateStateFromInputtingState:inputting useVerticalMode:useVerticalMode withCorrectionEntry:NO];
}

// withCorrectionEntry: the window of the buffer's syllable at the cursor (Space / Down, and moving the cursor
// inside it): v3.2b adds the correction entry of a legal-but-wrong syllable. Not for Tab cycling or plain mode.
- (InputStateChoosingCandidate *)_buildCandidateStateFromInputtingState:(InputStateInputting *)inputting useVerticalMode:(BOOL)useVerticalMode withCorrectionEntry:(BOOL)withCorrectionEntry
{
    auto candidates = _grid->candidatesAt(self.actualCandidateCursorIndex);
    std::vector<size_t> order = [self _slothECandidateOrder:candidates];

    std::unordered_map<std::string, size_t> valueCountMap;
    for (const auto& c : candidates) {
        ++valueCountMap[c.value];
    }

    NSMutableArray *candidatesArray = [[NSMutableArray alloc] init];
    for (size_t candidateIndex : order) {
        const auto& c = candidates[candidateIndex];
        std::string displayText = c.value;
        if (valueCountMap[displayText] > 1) {
            displayText += " (";
            std::string reading = c.reading;
            std::replace(reading.begin(), reading.end(), '-', ' ');
            displayText += reading;
            displayText += ")";
        }

        NSString *r = @(c.reading.c_str());
        NSString *v = @(c.value.c_str());
        NSString *rv = @(c.rawValue.c_str());
        NSString *dt = @(displayText.c_str());

        InputStateCandidate *candidate = [[InputStateCandidate alloc] initWithReading:r value:v displayText:dt rawValue:rv];
        [candidatesArray addObject:candidate];
    }

    if (withCorrectionEntry && _inputMode == InputModeBopomofo) {
        [self _slothEAddLegalEntryTo:candidatesArray];
    }
    if ([self _corrOn]) {  // v3.4q: what the window shows, in order, for the rank of a pick
        _corrWindow.clear();
        for (InputStateCandidate *shown in candidatesArray) {
            _corrWindow.emplace_back(shown.reading.UTF8String, shown.value.UTF8String);
        }
    }
    InputStateChoosingCandidate *state = [[InputStateChoosingCandidate alloc] initWithComposingBuffer:inputting.composingBuffer cursorIndex:inputting.cursorIndex candidates:candidatesArray useVerticalMode:useVerticalMode];
    return state;
}

- (size_t)computeActualCursorIndex:(size_t)cursor
{
    // If the cursor is at the end, always return cursor - 1. Even though
    // ReadingGrid already handles this edge case, we want to use this value
    // consistently. UserOverrideModel also requires the cursor to be this
    // correct value.
    if (cursor == _grid->length() && cursor > 0) {
        return cursor - 1;
    }

    // ReadingGrid already makes the assumption that the cursor is always *at*
    // the reading location, and when selectPhraseAfterCursorAsCandidate is true
    // we don't need to do anything. Rather, it's when the flag is false (the
    // default value), that we want to decrement the cursor by one.
    if (!Preferences.selectPhraseAfterCursorAsCandidate && cursor > 0) {
        return cursor - 1;
    }

    return cursor;
}

- (NSInteger)actualCandidateCursorIndex
{
    return [self computeActualCursorIndex:_grid->cursor()];
}

- (NSInteger)cursorIndex
{
    size_t cursor = _grid->cursor();
    return cursor;
}

- (NSArray *)_currentReadings
{
    NSMutableArray *readingsArray = [[NSMutableArray alloc] init];
    std::vector<std::string> v = _grid->readings();
    for (const auto& reading : _grid->readings()) {
        [readingsArray addObject:@(reading.c_str())];
    }
    return readingsArray;
}

- (nullable InputState *)buildAssociatedPhrasePlainStateWithReading:(NSString *)reading
                                                              value:(NSString *)value
                                                    useVerticalMode:(BOOL)useVerticalMode;
{
    // Check if we need to convert the value back to TC.
    NSString *actualValue = value;
    BOOL scToTc = Preferences.chineseConversionEnabled && Preferences.chineseConversionStyle == ChineseConversionStyleModel;
    if (scToTc) {
        actualValue = [[OpenCCBridge sharedInstance] convertToTraditional:value];
    }

    std::string cppValue(actualValue.UTF8String);
    std::vector<std::string> readings = McBopomofo::AssociatedPhrasesV2::SplitReadings(std::string(reading.UTF8String));

    std::vector<McBopomofo::AssociatedPhrasesV2::Phrase> phrases = _languageModel->findAssociatedPhrasesV2(cppValue, readings);
    if (!phrases.empty()) {
        NSMutableArray<InputStateCandidate *> *array = [NSMutableArray array];
        for (const auto& phrase : phrases) {
            // AssociatedPhrasesV2::Phrase's value *contains* the prefix, hence this.
            std::string valueWithoutPrefix = phrase.value.substr(cppValue.length());

            // Ditto for reading; so we need to skip the prefix's readings.
            auto readingIter = phrase.readings.cbegin();
            for (auto ri = readings.cbegin(), re = readings.cend(); ri != re && readingIter != phrase.readings.cend(); ++ri) {
                ++readingIter;
                if (readingIter == phrase.readings.cend()) {
                    // Shouldn't happen; mark this as an invalid phrase.
                    continue;
                }
            }
            std::vector<std::string> readingsWithoutPrefix { readingIter, phrase.readings.cend() };
            std::string combinedReading = McBopomofo::AssociatedPhrasesV2::CombineReadings(readingsWithoutPrefix);

            NSString *candidateReading = @(combinedReading.c_str());
            NSString *candidateValue = @(valueWithoutPrefix.c_str());
            InputStateCandidate *candidate = [[InputStateCandidate alloc] initWithReading:candidateReading value:candidateValue displayText:candidateValue rawValue:candidateValue];
            [array addObject:candidate];
        }
        InputStateAssociatedPhrasesPlain *associatedPhrases = [[InputStateAssociatedPhrasesPlain alloc] initWithCandidates:array useVerticalMode:useVerticalMode];
        return associatedPhrases;
    }
    return nil;
}

- (nullable InputState *)buildAssociatedPhraseStateWithParams:(BuildAssociatedPhraseParams *)params
{
    BOOL scToTc = Preferences.chineseConversionEnabled && Preferences.chineseConversionStyle == ChineseConversionStyleModel;

    std::vector<std::string> splitReadings = McBopomofo::AssociatedPhrasesV2::SplitReadings(std::string(params.reading.UTF8String));
    NSString *actualValue = params.value;
    if (scToTc) {
        // The data is in Traditional Chinese, and so if ChineseConversionStyleModel is enabled, we need to convert the prefix back.
        actualValue = [[OpenCCBridge sharedInstance] convertToTraditional:actualValue];
    }
    std::string prefixValue(actualValue.UTF8String);
    std::vector<McBopomofo::AssociatedPhrasesV2::Phrase> phrases = _languageModel->findAssociatedPhrasesV2(prefixValue, splitReadings);

    if (phrases.empty()) {
        return nil;
    }

    NSMutableArray<InputStateCandidate *> *array = [NSMutableArray array];
    for (const auto& phrase : phrases) {
        std::string combinedReading = McBopomofo::AssociatedPhrasesV2::CombineReadings(phrase.readings);
        NSString *candidateReading = @(combinedReading.c_str());
        NSString *candidateValue = @(phrase.value.c_str());

        // Display text chops the prefix.
        std::string valueWithoutPrefix = phrase.value.substr(prefixValue.length());
        NSString *displayText = @(valueWithoutPrefix.c_str());

        // Follow the logic of ChineseConversionStyleModel, if enabled.
        if (scToTc) {
            candidateValue = [[OpenCCBridge sharedInstance] convertToSimplified:candidateValue];
            displayText = [[OpenCCBridge sharedInstance] convertToSimplified:displayText];
        }

        InputStateCandidate *candidate = [[InputStateCandidate alloc] initWithReading:candidateReading value:candidateValue displayText:displayText rawValue:candidateValue];
        [array addObject:candidate];
    }
    InputStateAssociatedPhrases *associatedPhrases = [[InputStateAssociatedPhrases alloc] initWithPreviousState:params.previousState prefixCursorIndex:params.prefixCursorIndex prefixReading:params.reading prefixValue:params.value selectedIndex:params.candidateIndex candidates:array useVerticalMode:params.useVerticalMode autoTriggered:params.autoTriggered];
    return associatedPhrases;
}

- (NSArray<NSString *> *)collectUserFileIssues
{
    NSMutableArray<NSString *> *array = [NSMutableArray array];

    std::vector<McBopomofo::McBopomofoLM::UserFileIssue> issues = _languageModel->getUserFileIssues();
    for (const auto& issue : issues) {
        NSMutableString *msg = [NSMutableString string];

        switch (issue.fileType) {
        case McBopomofo::McBopomofoLM::UserFileType::USER_PHRASES:
            [msg appendString:NSLocalizedString(@"User phrase file", "")];
            break;
        case McBopomofo::McBopomofoLM::UserFileType::EXCLUDED_PHRASES:
            [msg appendString:NSLocalizedString(@"Excluded phrase file", "")];
            break;
        case McBopomofo::McBopomofoLM::UserFileType::PHRASE_REPLACEMENT_MAP:
            [msg appendString:NSLocalizedString(@"Phrase replacement file", "")];
            break;
        default:
            // Shouldn't happen, and so the string is not localized.
            [msg appendString:@"Unknown user file"];
            break;
        }

        [msg appendFormat:@" (%@) ", [NSString stringWithUTF8String:issue.path.filename().c_str()]];
        [msg appendFormat:NSLocalizedString(@"line %lu: ", ""), issue.lineNumber];

        switch (issue.issueType) {
        case McBopomofo::McBopomofoLM::IssueType::MISSING_SECOND_COLUMN:
            [msg appendString:NSLocalizedString(@"Only one column was found.", "")];
            break;
        case McBopomofo::McBopomofoLM::IssueType::NULL_CHARACTER_IN_TEXT:
            [msg appendString:NSLocalizedString(@"Illegal NULL character was found.", "")];
            break;
        case McBopomofo::McBopomofoLM::IssueType::NO_ISSUE:
        default:
            // Shouldn't happen, and so the string is not localized.
            [msg appendString:@"Unknown issue."];
            break;
        }

        [array addObject:msg];
    }

    return array;
}

- (InputStateInputting *)_inputtingStateWithMarkingStateUnsupportedTooltip:(InputStateInputting *)state
{
    InputStateInputting *updatedState = [[InputStateInputting alloc] initWithComposingBuffer:state.composingBuffer cursorIndex:state.cursorIndex];
    updatedState.tooltip = NSLocalizedString(@"Cannot add new phrases when Bopomofo annotation is on", @"");
    return updatedState;
}

#pragma mark - v3.4r remembered picks (SlothELearnedPicks)

// After a reading is inserted (and the user-override model had its turn): every node of the walk on screen that
// nobody fixed yet and whose reading span has a learned value gets it as an override, like a user-override
// suggestion: the in-walk keeps it and the decoder gate makes no request for it. A pick later replaces it.
- (BOOL)_learnedApply
{
    SlothELearnedPicks *picks = _slothERuntime.learnedPicks;
    if (picks == nil || !picks.enabled || _inputMode == InputModePlainBopomofo) {
        return NO;
    }
    BOOL changed = NO;
    std::vector<Formosa::Gramambular2::ReadingGrid::NodePtr> nodes = _latestWalk.nodes;
    size_t pos = 0;
    for (const auto &node : nodes) {
        size_t start = pos;
        size_t len = node->spanningLength();
        pos += len;
        const std::string &reading = node->reading();
        if (node->isOverridden() || reading.empty() || reading[0] == '_') {
            continue;  // her pick or the override model's, or a literal / punctuation
        }
        NSString *value = [picks proposalForReading:@(reading.c_str())];
        if (value == nil || McBopomofoSlothE::Utf8Length(value.UTF8String) != len) {
            continue;
        }
        Formosa::Gramambular2::ReadingGrid::Candidate candidate(reading, value.UTF8String);
        if (!_grid->overrideCandidate(start, candidate, Formosa::Gramambular2::ReadingGrid::Node::OverrideType::kOverrideValueWithScoreFromTopUnigram)) {
            continue;
        }
        auto pinned = _grid->findInSpan(start, [&reading](const Formosa::Gramambular2::ReadingGrid::NodePtr &n) {
            return n->isOverridden() && n->reading() == reading;
        });
        if (pinned.has_value()) {
            _learnedApplied.push_back(McBopomofoSlothE::LearnedSpan {start, len, reading, std::string(value.UTF8String), *pinned});
        }
        [picks noteAppliedReading:@(reading.c_str()) value:value];
        changed = YES;
    }
    return changed;
}

- (BOOL)_learnedIsLearnedNode:(const Formosa::Gramambular2::ReadingGrid::NodePtr &)node
{
    for (const auto &a : _learnedApplied) {
        if (a.owned && a.node.lock() == node && node->isOverridden() && node->value() == a.value) {
            return YES;
        }
    }
    return NO;
}

// Any fixNode (window pick, Tab, typo window) on a node the store set makes it hers, even with the same word: a
// release leaves it alone (Sol r54). The entry stays, so a node that ends with other text still counts against the key.
- (void)_learnedDisownNodeAt:(size_t)actualCursor
{
    size_t end = 0;
    auto it = _latestWalk.findNodeAt(actualCursor, &end);
    if (it == _latestWalk.nodes.cend()) {
        return;
    }
    for (auto &a : _learnedApplied) {
        if (a.node.lock() == *it) {
            a.owned = false;
        }
    }
    for (auto &a : _phraseApplied) {
        if (a.node.lock() == *it) {
            a.owned = false;  // v3.4s: her pick on a phrase node is hers
        }
    }
}

// A candidate-window pick, just applied: kept for this buffer only; it is reported if the buffer is committed with
// the picked word still on that node (Sol r53: an erased or cancelled buffer teaches nothing).
- (void)_learnedNotePickWithValue:(NSString *)value previousWalk:(const Formosa::Gramambular2::ReadingGrid::WalkResult &)previousWalk actualCursor:(size_t)actualCursor
{
    SlothELearnedPicks *picks = _slothERuntime.learnedPicks;
    if (picks == nil || !picks.enabled || _learnedSkipPick || _inputMode == InputModePlainBopomofo) {
        return;
    }
    size_t end = 0;
    auto it = _latestWalk.findNodeAt(actualCursor, &end);
    if (it == _latestWalk.nodes.cend() || (*it)->value() != value.UTF8String) {
        return;
    }
    size_t len = (*it)->spanningLength();
    std::string before = LearnedWalkText(previousWalk, end - len, len);
    if (!before.empty() && before != value.UTF8String) {
        _learnedPending.push_back(McBopomofoSlothE::LearnedSpan {end - len, len, (*it)->reading(), std::string(value.UTF8String), *it});
    }
}

// What the buffer on screen teaches if it is committed now, with where each text is in the walk:
//  - each pick whose node is still on screen with the picked word (once per node);
//  - each node the store set that ended with other text (a pick, Tab, a retype: Sol r53), as a pick of that text on
//    its key, unless a pick of hers on the same span is already reported.
- (std::vector<McBopomofoSlothE::LearnedNote>)_learnedNotesForBuffer
{
    std::vector<McBopomofoSlothE::LearnedNote> notes;
    if (_learnedPending.empty() && _learnedApplied.empty()) {
        return notes;
    }
    std::map<const Formosa::Gramambular2::ReadingGrid::Node *, size_t> startOf;
    size_t pos = 0;
    for (const auto &node : _latestWalk.nodes) {
        startOf[node.get()] = pos;
        pos += node->spanningLength();
    }
    std::vector<size_t> charStarts = LearnedCharStarts(_latestWalk);
    auto charStartOf = [&charStarts](size_t readingPos) {
        return readingPos < charStarts.size() ? charStarts[readingPos] : std::string::npos;
    };
    std::set<std::pair<size_t, size_t>> reported;
    for (const auto &p : _learnedPending) {
        auto node = p.node.lock();
        auto at = node != nullptr ? startOf.find(node.get()) : startOf.end();
        // one note per node: picks 回覆, 回復, 回覆 on one node teach 回覆 once
        if (at != startOf.end() && node->isOverridden() && node->value() == p.value && charStartOf(at->second) != std::string::npos && reported.insert({at->second, node->spanningLength()}).second) {
            notes.push_back(McBopomofoSlothE::LearnedNote {p.reading, p.value, charStartOf(at->second), McBopomofoSlothE::Utf8Length(p.value)});
        }
    }
    for (const auto &a : _learnedApplied) {
        size_t start = [self _learnedCurrentStartOf:a walkStarts:startOf];
        if (start == std::string::npos) {
            continue;
        }
        if (reported.count({start, a.len}) != 0) {
            continue;
        }
        std::string text = LearnedWalkText(_latestWalk, start, a.len);
        if (!text.empty() && text != a.value && charStartOf(start) != std::string::npos) {
            notes.push_back(McBopomofoSlothE::LearnedNote {a.reading, text, charStartOf(start), a.len});
            reported.insert({start, a.len});
        }
    }
    return notes;
}

// Where a node the store set is now (Sol r55: text typed before it shifts it): in the walk; else, still in the grid
// (a pick inside it took it out of the walk), found by identity; else (deleted and retyped) the place in the readings
// that holds its reading span, the nearest to where it was. npos: its readings are gone.
- (size_t)_learnedCurrentStartOf:(const McBopomofoSlothE::LearnedSpan &)a walkStarts:(const std::map<const Formosa::Gramambular2::ReadingGrid::Node *, size_t> &)startOf
{
    auto node = a.node.lock();
    if (node != nullptr) {
        auto at = startOf.find(node.get());
        if (at != startOf.end()) {
            return at->second;
        }
        const Formosa::Gramambular2::ReadingGrid::Node *raw = node.get();
        for (size_t loc = 0; loc < _grid->length(); ++loc) {
            if (_grid->findInSpan(loc, [raw](const Formosa::Gramambular2::ReadingGrid::NodePtr &n) { return n.get() == raw; }).has_value()) {
                return loc;  // the first position it overlaps is where it starts
            }
        }
    }
    const std::vector<std::string> &readings = _grid->readings();
    size_t best = std::string::npos;
    for (size_t s = 0; s + a.len <= readings.size(); ++s) {
        std::string joined;
        for (size_t i = s; i < s + a.len; ++i) {
            joined += (i > s ? _grid->readingSeparator() : std::string()) + readings[i];
        }
        if (joined == a.reading && (best == std::string::npos || (s > a.start ? s - a.start : a.start - s) < (best > a.start ? best - a.start : a.start - best))) {
            best = s;
        }
    }
    return best;
}

// At a commit point, before anything clears the grid (Sol r54): clear() and the commits that come before it
// (Shift+Space). Once per buffer.
- (void)_learnedCaptureCommitNotes
{
    if (_learnedCaptured) {
        return;
    }
    _learnedCaptured = YES;
    _learnedCommitNotes = [self _learnedNotesForBuffer];
    _phraseCommitNotes = [self _phraseNotesForBuffer];  // v3.4s
    _learnedCommitChars = McBopomofoSlothE::Utf8Chars(McBopomofoSlothE::WalkText(_latestWalk));
}

// The controller committed `text`. A note counts when its span of the walk text is in the committed text unchanged:
// in the part both share from the start, or the part they share from the end (so an unfinished syllable committed
// with the buffer, at the end or at the cursor, does not hide the picks around it). Text that is not the buffer
// (Ctrl-Enter output, a later key's commit) matches nothing.
- (void)_learnedReportNotesCommittedAs:(const std::string &)text
{
    std::vector<McBopomofoSlothE::LearnedNote> notes;
    notes.swap(_learnedCommitNotes);
    std::vector<McBopomofoSlothE::PhraseNote> phraseNotes;  // v3.4s
    phraseNotes.swap(_phraseCommitNotes);
    std::vector<std::string> shown;
    shown.swap(_learnedCommitChars);
    if ((notes.empty() && phraseNotes.empty()) || text.empty()) {
        return;
    }
    std::vector<std::string> committed = McBopomofoSlothE::Utf8Chars(text);
    size_t head = 0;
    while (head < shown.size() && head < committed.size() && shown[head] == committed[head]) {
        ++head;
    }
    size_t tail = 0;
    while (tail < shown.size() - head && tail < committed.size() - head && shown[shown.size() - 1 - tail] == committed[committed.size() - 1 - tail]) {
        ++tail;
    }
    auto inPlace = [&](size_t charStart, size_t charLen) {
        return charStart + charLen <= head || charStart >= shown.size() - tail;
    };
    SlothELearnedPicks *picks = _slothERuntime.learnedPicks;
    for (const auto &n : notes) {
        if (picks != nil && inPlace(n.charStart, n.charLen)) {
            [picks notePickWithReading:@(n.reading.c_str()) value:@(n.value.c_str())];
        }
    }
    SlothELearnedPhrases *phrases = _slothERuntime.learnedPhrases;
    if (phrases == nil || phraseNotes.empty()) {
        return;
    }
    // Sol r61: each temporary phrase counts once per buffer, and every change in the buffer comes before any use: a
    // buffer that keeps it somewhere and changes it elsewhere is a change (a change outside the committed part of the
    // text is not reported, but it still takes the use away). Changes go first, then uses, then her fixes.
    struct Verdict {
        bool changedInPlace = false;
        bool changed = false;
        bool keptInPlace = false;
    };
    std::map<std::pair<std::string, std::string>, Verdict> verdicts;
    for (const auto &n : phraseNotes) {
        if (n.kind == 0) {
            continue;
        }
        Verdict &v = verdicts[{n.reading, n.word}];
        bool here = inPlace(n.charStart, n.charLen);
        if (n.kind == 2) {
            v.changed = true;
            v.changedInPlace = v.changedInPlace || here;
        } else {
            v.keptInPlace = v.keptInPlace || here;
        }
    }
    for (const auto &[key, v] : verdicts) {
        if (v.changedInPlace) {
            [phrases noteChangeWithReading:@(key.first.c_str()) word:@(key.second.c_str())];
        }
    }
    for (const auto &[key, v] : verdicts) {
        if (!v.changed && v.keptInPlace) {
            [phrases noteUseWithReading:@(key.first.c_str()) word:@(key.second.c_str())];
        }
    }
    for (const auto &n : phraseNotes) {
        if (n.kind == 0 && inPlace(n.charStart, n.charLen)) {
            [phrases noteFixWithReading:@(n.reading.c_str()) word:@(n.word.c_str())];
        }
    }
}

// The switch went off or the store was cleared (Sol r53): the nodes the store set in this buffer and still owns go
// back to the model's choice, and the walk and the pipeline run again. Nodes she picked (even the same word back) stay.
- (void)_learnedReleaseOverrides:(NSNotification *)note
{
    if (note.object != _slothERuntime.learnedPicks || _learnedApplied.empty()) {
        return;
    }
    // the walk holds the same nodes: its text is taken before they are reset
    std::string before = McBopomofoSlothE::WalkText(_latestWalk);
    BOOL changed = NO;
    for (const auto &a : _learnedApplied) {
        auto node = a.node.lock();
        if (a.owned && node != nullptr && node->isOverridden() && node->value() == a.value) {
            node->reset();
            changed = YES;
        }
    }
    _learnedApplied.clear();
    if (!changed || _grid->length() == 0) {
        return;
    }
    [self _walk];  // a new generation: the pipeline runs for the released grid
    id<KeyHandlerDelegate> delegate = _delegate;
    if (McBopomofoSlothE::WalkText(_latestWalk) != before && [delegate respondsToSelector:@selector(keyHandlerCanRefreshComposingBuffer:)] && [delegate keyHandlerCanRefreshComposingBuffer:self] && [delegate respondsToSelector:@selector(keyHandler:didRefreshComposingBufferWithState:)]) {
        [delegate keyHandler:self didRefreshComposingBufferWithState:[self buildInputtingState]];
    }
}

#pragma mark - v3.4s learned phrases (SlothELearnedPhrases)

namespace {
// Closed-class chars (lab/corrlog/missing_words.py EDGE): a word is not cut through them.
bool PhraseEdgeChar(const std::string &ch)
{
    static const std::set<std::string> kEdge = [] {
        std::vector<std::string> cs = McBopomofoSlothE::Utf8Chars("我你妳他她它們的了在是也都很要會有再這那每就還把被給說啦耶嗎呢吧喔哦啊呀過著得地個又才而跟和與或太更最不沒別");
        return std::set<std::string>(cs.begin(), cs.end());
    }();
    return kEdge.count(ch) > 0;
}

// One CJK ideograph (3-byte UTF-8 from U+3400).
bool PhraseCJKChar(const std::string &ch)
{
    return ch.size() == 3 && static_cast<unsigned char>(ch[0]) >= 0xE3 && static_cast<unsigned char>(ch[0]) <= 0xE9;
}
}  // namespace

// The language model gets the store's temporary phrases when they changed (cheap version check per reading); the
// nodes fixed for a phrase that is not temporary any more are released then (Sol r62).
- (void)_phrasesSyncLanguageModel
{
    SlothELearnedPhrases *phrases = _slothERuntime.learnedPhrases;
    if (_languageModel == nullptr || _inputMode == InputModePlainBopomofo) {
        return;
    }
    uint64_t version = phrases != nil ? phrases.version + 1 : 0;
    if (version == _phraseLMVersion) {
        return;
    }
    _phraseLMVersion = version;
    auto map = std::make_shared<McBopomofo::McBopomofoLM::TemporaryPhrases>();
    NSArray<NSArray<NSString *> *> *list = phrases.temporaryPhrases;  // held for the loop (Sol r61)
    for (NSArray<NSString *> *p in list) {
        (*map)[p[0].UTF8String].push_back(p[1].UTF8String);
    }
    _languageModel->setTemporaryPhrases(map);
    // Sol r62: a node fixed for a temporary phrase that is not one any more (expired, dropped, promoted) is released
    // here, before the reading is inserted and the walk runs: the decoder gate may revise it again. Her picks stay.
    // (A permanent phrase is fixed again as her own by _phrasesApply once the user phrases are reloaded.) Sol r63,
    // accepted: the grid's nodes keep the unigrams they were built with, so an expired phrase can stay a candidate,
    // and even the shown word, in the buffer that was open when it expired; it is no longer fixed there.
    for (auto it = _phraseApplied.begin(); it != _phraseApplied.end();) {
        if (!it->temporary || [phrases isTemporaryReading:@(it->reading.c_str()) word:@(it->value.c_str())]) {
            ++it;
            continue;
        }
        auto node = it->node.lock();
        if (it->owned && node != nullptr && node->isOverridden() && node->value() == it->value) {
            node->reset();
        }
        it = _phraseApplied.erase(it);
    }
}

// After a reading is inserted (and the remembered picks had their turn): every multi-syllable walk node that nobody
// fixed and that shows her user phrase (switch SlothEUserPhrasesProtectedEnabled) or a temporary phrase (switch
// SlothELearnedPhrasesEnabled) is fixed like a remembered pick, so the decoder gate makes no request for it.
- (BOOL)_phrasesApply
{
    SlothELearnedPhrases *phrases = _slothERuntime.learnedPhrases;
    if (phrases == nil || _languageModel == nullptr || _inputMode == InputModePlainBopomofo) {
        return NO;
    }
    BOOL temporaries = phrases.enabled;
    BOOL mine = phrases.protectsUserPhrases;
    if (!temporaries && !mine) {
        return NO;
    }
    BOOL changed = NO;
    std::vector<Formosa::Gramambular2::ReadingGrid::NodePtr> nodes = _latestWalk.nodes;
    size_t pos = 0;
    for (const auto &node : nodes) {
        size_t start = pos;
        size_t len = node->spanningLength();
        pos += len;
        const std::string reading = node->reading();
        if (len < 2 || node->isOverridden() || reading.empty() || reading[0] == '_') {
            continue;
        }
        const std::string value = node->value();
        bool temporary = false;
        if (!_languageModel->isUserPhrase(reading, value, &temporary)) {
            continue;
        }
        // the language model's temporary set is the store's of this key (synced right before the insert, which also
        // drops an expired phrase: Sol r61/r62); `value` is what the walk shows, so a replaced or converted phrase
        // counts too (Sol r62)
        if (!(temporary ? temporaries : mine)) {
            continue;
        }
        Formosa::Gramambular2::ReadingGrid::Candidate candidate(reading, value);
        if (!_grid->overrideCandidate(start, candidate, Formosa::Gramambular2::ReadingGrid::Node::OverrideType::kOverrideValueWithScoreFromTopUnigram)) {
            continue;
        }
        auto pinned = _grid->findInSpan(start, [&reading](const Formosa::Gramambular2::ReadingGrid::NodePtr &n) {
            return n->isOverridden() && n->reading() == reading;
        });
        if (pinned.has_value()) {
            _phraseApplied.push_back(McBopomofoSlothE::LearnedSpan {start, len, reading, value, *pinned, true, temporary});
        }
        changed = YES;
    }
    return changed;
}

// A window pick (not Tab, not the typo window) that left a one-char node: a char she fixed.
- (void)_phrasesNotePickAt:(size_t)actualCursor
{
    if (_learnedSkipPick || _inputMode == InputModePlainBopomofo) {
        return;
    }
    size_t end = 0;
    auto it = _latestWalk.findNodeAt(actualCursor, &end);
    if (it != _latestWalk.nodes.cend() && (*it)->spanningLength() == 1) {
        _phrasePicked.push_back(*it);
    }
}

// Backspace is about to remove the reading at `position`: if the same reading is typed again with another char, she
// retyped a homophone (an in-buffer fix).
- (void)_phrasesNoteBackspaceAt:(size_t)position
{
    const std::vector<std::string> &readings = _grid->readings();
    std::string text = LearnedWalkText(_latestWalk, position, 1);
    if (position < readings.size() && !text.empty()) {
        _phraseDeleted.push_back({position, {readings[position], text}});
    }
}

// What the buffer on screen reports to the learned phrases if it is committed now:
//  - a word she fixed: the run of one-char CJK nodes holding a char she fixed, closed-class chars trimmed from its ends,
//    2-4 chars with none inside, that no lexicon, user or temporary phrase has;
//  - each temporary phrase applied in this buffer, kept (a use) or changed away, one note per place (the commit
//    counts each phrase once: Sol r61).
- (std::vector<McBopomofoSlothE::PhraseNote>)_phraseNotesForBuffer
{
    std::vector<McBopomofoSlothE::PhraseNote> notes;
    SlothELearnedPhrases *phrases = _slothERuntime.learnedPhrases;
    if (phrases == nil || !phrases.enabled || _languageModel == nullptr || _inputMode == InputModePlainBopomofo) {
        return notes;
    }
    const std::vector<std::string> &readings = _grid->readings();
    size_t n = readings.size();
    std::map<const Formosa::Gramambular2::ReadingGrid::Node *, size_t> startOf;
    std::vector<std::string> one(n);  // the char of a one-char CJK node at that position, else ""
    size_t pos = 0;
    for (const auto &node : _latestWalk.nodes) {
        startOf[node.get()] = pos;
        if (node->spanningLength() == 1 && pos < n && !node->reading().empty() && node->reading()[0] != '_' && PhraseCJKChar(node->value())) {
            one[pos] = node->value();
        }
        pos += node->spanningLength();
    }
    std::vector<size_t> charStarts = LearnedCharStarts(_latestWalk);
    std::set<size_t> fixed;
    for (const auto &w : _phrasePicked) {
        auto node = w.lock();
        auto at = node != nullptr ? startOf.find(node.get()) : startOf.end();
        if (at != startOf.end() && node->isOverridden()) {
            fixed.insert(at->second);
        }
    }
    for (const auto &d : _phraseDeleted) {
        if (d.first < n && readings[d.first] == d.second.first && !one[d.first].empty() && one[d.first] != d.second.second) {
            fixed.insert(d.first);
        }
    }
    std::set<std::pair<std::string, std::string>> seen;
    for (size_t p : fixed) {
        if (p >= n || one[p].empty()) {
            continue;
        }
        size_t s = p;
        size_t e = p + 1;
        while (s > 0 && !one[s - 1].empty()) --s;
        while (e < n && !one[e].empty()) ++e;
        while (s < p && PhraseEdgeChar(one[s])) ++s;
        while (e - 1 > p && PhraseEdgeChar(one[e - 1])) --e;
        if (e - s < 2 || e - s > 4 || s >= charStarts.size() || charStarts[s] == std::string::npos) {
            continue;
        }
        std::string word;
        std::string reading;
        bool edge = false;
        for (size_t i = s; i < e; ++i) {
            edge = edge || PhraseEdgeChar(one[i]);
            word += one[i];
            reading += (i > s ? _grid->readingSeparator() : std::string()) + readings[i];
        }
        if (edge || !seen.insert({reading, word}).second) {
            continue;
        }
        bool known = false;
        for (const auto &u : _languageModel->getUnigrams(reading)) {
            known = known || u.value() == word;
        }
        if (!known) {
            notes.push_back(McBopomofoSlothE::PhraseNote {0, reading, word, charStarts[s], e - s});
        }
    }
    for (const auto &a : _phraseApplied) {
        if (!a.temporary) {
            continue;
        }
        size_t start = [self _learnedCurrentStartOf:a walkStarts:startOf];
        std::string text = start != std::string::npos ? LearnedWalkText(_latestWalk, start, a.len) : std::string();
        if (text.empty() || start >= charStarts.size() || charStarts[start] == std::string::npos) {
            continue;
        }
        notes.push_back(McBopomofoSlothE::PhraseNote {text == a.value ? 1 : 2, a.reading, a.value, charStarts[start], a.len});
    }
    return notes;
}

- (NSArray<NSString *> *)phrasePinnedForTesting
{
    NSMutableArray *out = [NSMutableArray array];
    for (const auto &a : _phraseApplied) {
        auto node = a.node.lock();
        if (node != nullptr && node->isOverridden() && node->value() == a.value) {
            [out addObject:@(a.value.c_str())];
        }
    }
    return out;
}

- (NSArray<NSString *> *)walkOverriddenForTesting
{
    NSMutableArray *out = [NSMutableArray array];
    for (const auto &node : _latestWalk.nodes) {
        if (node->isOverridden()) {
            [out addObject:@(node->value().c_str())];
        }
    }
    return out;
}

// Sol r61: a switch went off or the temporary phrases were forgotten: the nodes fixed for that kind (temporary phrases,
// or her own user phrases) that the store still owns go back to the model's choice (no longer kept from the decoder
// gate), and the walk and the pipeline run again; nodes she picked stay (the learned-picks pattern, Sol r53/r54).
- (void)_phrasesReleaseOverrides:(NSNotification *)note
{
    if (note.object != _slothERuntime.learnedPhrases || _phraseApplied.empty()) {
        return;
    }
    BOOL temporaries = [note.userInfo[SlothELearnedPhrasesReleaseTemporaryKey] boolValue];
    BOOL mine = [note.userInfo[SlothELearnedPhrasesReleaseUserPhrasesKey] boolValue];
    std::string before = McBopomofoSlothE::WalkText(_latestWalk);
    BOOL changed = NO;
    std::vector<McBopomofoSlothE::LearnedSpan> kept;
    for (const auto &a : _phraseApplied) {
        if (!(a.temporary ? temporaries : mine)) {
            kept.push_back(a);
            continue;
        }
        auto node = a.node.lock();
        if (a.owned && node != nullptr && node->isOverridden() && node->value() == a.value) {
            node->reset();
            changed = YES;
        }
    }
    _phraseApplied.swap(kept);
    if (temporaries) {
        [self _phrasesSyncLanguageModel];  // new nodes no longer get them
    }
    if (!changed || _grid->length() == 0) {
        return;
    }
    [self _walk];  // a new generation: the pipeline runs for the released grid
    id<KeyHandlerDelegate> delegate = _delegate;
    if (McBopomofoSlothE::WalkText(_latestWalk) != before && [delegate respondsToSelector:@selector(keyHandlerCanRefreshComposingBuffer:)] && [delegate keyHandlerCanRefreshComposingBuffer:self] && [delegate respondsToSelector:@selector(keyHandler:didRefreshComposingBufferWithState:)]) {
        [delegate keyHandler:self didRefreshComposingBufferWithState:[self buildInputtingState]];
    }
}

// A phrase went into the auto-added words file: reload the user phrases, as the editor's save does.
- (void)_phrasesDidPromote:(NSNotification *)note
{
    if (note.object != _slothERuntime.learnedPhrases) {
        return;
    }
    id<KeyHandlerDelegate> delegate = _delegate;
    if ([delegate respondsToSelector:@selector(keyHandlerDidRequestReloadLanguageModel:)]) {
        [delegate keyHandlerDidRequestReloadLanguageModel:self];
    }
}

@end

@implementation BuildAssociatedPhraseParams
@synthesize previousState;
@synthesize prefixCursorIndex;
@synthesize reading;
@synthesize value;
@synthesize candidateIndex;
@synthesize useVerticalMode;
@synthesize autoTriggered;
@end
