// McBopomofoLM v3.4q correction log, the part that knows about the walk: who chose each character
// ("src"), the numbers of a pick, and the events as dictionaries for SlothECorrectionLog (the writer).
//
// Everything here is reporting. Nothing in it is read to decide what the input method shows; with the
// log off (the default) none of it runs. The key handler collects plain values on the main thread and hands
// a block to the writer's queue, which builds the dictionary and writes the line (CorrEventDictionary).
//
// src of a node of the walk on screen, in the order the rules are tried:
//   override  the user-override model ("remembered picks") fixed it when the reading was typed
//   user      the user fixed it in this buffer (candidate pick, Tab, correction window, associated phrase)
//   literal   not Zhuyin: keypad, English-mode letters, punctuation, other pseudo-readings (_lit_x, _punctuation_...)
//   pause     a decoder pin from the typing-pause gate (sticky) that the walk on screen applied
//   pin       a decoder pin from the per-key gate that the walk on screen applied
//   inwalk    the rescored walk (encoder) chose a node that the plain McBopomofo walk does not have
//   stock     the plain McBopomofo walk has the same node (same span, same value)
// A user pick on a buffer whose walk is the plain walk (SlothE off or not loaded) is "user"; everything else
// there is "stock".

#ifndef SOURCE_SLOTHE_SLOTHECORRECTION_H_
#define SOURCE_SLOTHE_SLOTHECORRECTION_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "SlothEEngine.h"
#include "SlothEPipeline.h"
#include "SlothEWalk.h"
#include "reading_grid.h"

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#endif

namespace McBopomofoSlothE {

// How long after a commit a Backspace on the empty buffer counts as "delete the committed text" and how long
// after that Backspace a commit counts as "the retyping".
constexpr double kRetypeWindowSeconds = 60.0;
// The last committed chars the log remembers (the carried context holds at most 64 too).
constexpr size_t kCorrTailMax = 64;

struct CorrNode {
  size_t start = 0;
  size_t len = 0;
  std::string text;
  std::string reading;  // joined with the grid's separator
  std::string src;
};

// The walk on screen with the src of each node.
//   shown: the walk on screen; stock: the plain walk of the same grid (ReadingGrid::walk())
//   appliedPins: the decoder / pause pins that walk applied (sticky = pause)
//   isOverrideSuggestion: true for a node the user-override model fixed
//   separator: the grid's reading separator ("-")
//   isLearned (v3.4r, may be empty): true for a node the remembered picks fixed ("learned")
std::vector<CorrNode> CorrAttributeNodes(
    const Formosa::Gramambular2::ReadingGrid::WalkResult& shown,
    const Formosa::Gramambular2::ReadingGrid::WalkResult& stock,
    const std::vector<WalkPin>& appliedPins,
    const std::function<bool(const Formosa::Gramambular2::ReadingGrid::NodePtr&)>& isOverrideSuggestion,
    const std::string& separator,
    const std::function<bool(const Formosa::Gramambular2::ReadingGrid::NodePtr&)>& isLearned = {});

// The chars of the nodes' text, each with the src of its node (a node whose text is not one char per
// reading position gives each of its chars the node's src).
std::vector<std::pair<std::string, std::string>> CorrCharSources(const std::vector<CorrNode>& nodes);

// What every event carries: the buffer as it stood when the event was made.
struct CorrSnapshot {
  uint64_t buf = 0;              // buffer id (0 = none assigned)
  std::string app;               // client bundle id
  std::string ai;                // on / off / loading / none / plain (the key handler's state name)
  std::vector<std::string> readings;
  std::string shown;             // the composing text
  std::string ctx;               // carried left context
  std::vector<CorrNode> nodes;
};

// The encoder's top chars at one reading position (legal chars only, log-probs of the full pass), and the
// log-probs of the shown and the picked char there when each is one char per position.
struct CorrEncoderPosition {
  size_t pos = 0;
  std::vector<std::pair<std::string, double>> top;
  bool hasFrom = false;
  double fromLogProb = 0;
  std::string fromChar;
  bool hasTo = false;
  double toLogProb = 0;
  std::string toChar;
};
std::vector<CorrEncoderPosition> CorrEncoderTop(const ForwardResult& r, const Vocabulary& vocab,
                                                size_t start, size_t len, const std::string& from,
                                                const std::string& to, size_t k = 3);

// One chosen char still in front of the cursor in the client (the committed text the user can Backspace into).
struct CorrTailChar {
  std::string text;
  std::string src;
  uint64_t buf = 0;
};

// Backspaces on the empty buffer after a commit, waiting for the commit that retypes them.
struct CorrRetypeState {
  bool active = false;
  size_t deleted = 0;
  std::vector<CorrTailChar> tail;  // the deleted chars in document order
  double afterCommitMs = 0;        // commit to the first Backspace
  double lastAt = 0;               // clock of the last Backspace
  uint64_t prevBuf = 0;
  std::string prevText;
};

struct CorrEvent {
  std::string kind;  // pick, pick_result, delete, commit, retype_after_commit
  uint64_t id = 0;   // this event (process-wide, in creation order)
  uint64_t of = 0;   // pick_result: the id of its pick
  CorrSnapshot snap;

  // pick
  std::string window;  // candidate, tab, typo, associated, legal_typo
  size_t start = 0;
  size_t len = 0;
  size_t fromStart = 0;
  size_t fromLen = 0;
  std::string from;
  std::string fromSrc;
  std::string to;
  int rank = -1;       // 0-based place in the window as shown; -1 = not in it
  std::vector<std::string> top5;
  std::vector<CorrEncoderPosition> enc;
  std::vector<DecoderTraceEntry> dec;
  std::string decPass;
  std::string fromReading;  // legal_typo: the reading typed / the reading it became
  std::string toReading;

  // pick_result
  std::string outcome;  // applied, unchanged, stale, consumed, deferred, skipped, settled, none, cleared

  // delete
  std::string key;      // backspace, delete
  size_t cursor = 0;
  std::vector<std::string> removedReadings;
  std::string removedText;
  std::string removedSrc;

  // commit / retype_after_commit
  std::string text;
  size_t picks = 0;
  size_t deletes = 0;
  size_t deleted = 0;   // chars the user deleted after the last commit
  std::string tail;
  std::vector<std::string> tailSrc;
  uint64_t prevBuf = 0;
  std::string prevText;
  double afterCommitMs = 0;  // commit to the first Backspace
  double retypeMs = 0;       // last Backspace to this commit
};

#ifdef __OBJC__
// The line's dictionary (without v and ts, which the writer adds). Runs on the writer's queue.
NSDictionary<NSString *, id> *CorrEventDictionary(const CorrEvent& event);
#endif

}  // namespace McBopomofoSlothE

#endif  // SOURCE_SLOTHE_SLOTHECORRECTION_H_
