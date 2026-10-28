// Background pipeline for the McBopomofoLM in-walk rescoring (phase 3).
// See SlothEPipeline.h.

#include "SlothEPipeline.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

namespace McBopomofoSlothE {

namespace {

double MsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// ---------------------------------------------------------- DecoderScoreCache

std::string DecoderScoreCache::Key(const std::string& context,
                                   const std::vector<std::string>& values) {
  std::string key = context;
  for (const std::string& v : values) {
    key += '\x1f';
    key += v;
  }
  return key;
}

bool DecoderScoreCache::lookup(const std::string& context,
                               const std::vector<std::string>& values,
                               std::vector<double>* scores) {
  std::string key = Key(context, values);
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    if (it->first == key) {
      entries_.splice(entries_.begin(), entries_, it);
      *scores = entries_.front().second;
      return true;
    }
  }
  return false;
}

void DecoderScoreCache::store(const std::string& context,
                              const std::vector<std::string>& values,
                              const std::vector<double>& scores) {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.emplace_front(Key(context, values), scores);
  while (entries_.size() > kCapacity) {
    entries_.pop_back();
  }
}

// --------------------------------------------------------------- PipelineSlot

void PipelineSlot::publish(const PipelineResult& result) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    current_ = result;
  }
  changed_.notify_all();
}

bool PipelineSlot::waitFor(uint64_t generation, double timeoutMs,
                           bool needDecoder, PipelineResult* out) {
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::microseconds(static_cast<int64_t>(std::max(0.0, timeoutMs) * 1000.0));
  std::unique_lock<std::mutex> lock(mutex_);
  auto ready = [this, generation, needDecoder] {
    if (current_.generation != generation || current_.encoder == nullptr) {
      return false;
    }
    return !needDecoder || current_.decoderDone;
  };
  changed_.wait_until(lock, deadline, ready);
  if (current_.generation != generation || current_.encoder == nullptr) {
    return false;
  }
  *out = current_;
  return true;
}

// ---------------------------------------------------------------- RunPipeline

namespace {
// v3.4q: the numbers of one decoder request for the correction log (never read by the pipeline).
DecoderTraceEntry MakeTraceEntry(const DecoderRequest& request, const std::vector<double>* scores,
                                 const DecisionTrace* decision, const std::string& pin, bool cached,
                                 bool fallback) {
  DecoderTraceEntry e;
  e.start = request.start;
  e.len = request.len;
  e.values = request.values;
  e.enc = request.enc;
  e.shown = request.shown;
  e.raw = request.raw;
  e.pin = pin;
  e.cached = cached;
  e.fallback = fallback;
  if (scores != nullptr) {
    e.dec = *scores;
  }
  if (decision != nullptr && decision->scored) {
    e.blend = decision->blend;
    e.prob = decision->prob;
    if (decision->best < request.values.size()) {
      e.best = request.values[decision->best];
    }
  }
  return e;
}
}  // namespace

PipelineResult RunPipeline(Engine* engine, Decoder* decoder,
                           DecoderScoreCache* scoreCache, PipelineSlot* slot,
                           const PipelineConfig& config, uint64_t generation,
                           const std::vector<std::string>& readings,
                           SlothEGrid* snapshot, double queueMs) {
  PipelineResult result;
  result.generation = generation;
  result.queueMs = queueMs;
  auto isStale = [slot, generation] {
    return slot->latestRequested.load() != generation;
  };
  if (isStale()) {
    result.skipped = true;
    return result;
  }
  if (config.debugDelayMs > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(config.debugDelayMs * 1000.0)));
  }

  // 1. encoder
  double forwardMs = 0;
  bool cacheHit = false;
  result.encoder = engine->forward(readings, &forwardMs, &cacheHit, &config.encoderContext);
  result.forwardMs = forwardMs;
  if (result.encoder == nullptr) {
    result.decoderDone = true;
    result.decoderStage = DecoderStage::kFailed;
    return result;
  }
  bool useDecoder = config.useDecoder && decoder != nullptr && decoder->isLoaded();
  result.decoderStage = useDecoder ? DecoderStage::kNone : DecoderStage::kOff;
  result.decoderDone = !useDecoder;
  slot->publish(result);
  if (!useDecoder) {
    return result;
  }

  // 2. decoder over the in-walk walk's nodes (walk2 dec_combo, first walk only)
  auto t0 = std::chrono::steady_clock::now();
  std::vector<InWalkNode> detail;
  snapshot->rescoredWalk(*result.encoder, engine->vocabulary(), engine->variants(),
                         config.inWalk, nullptr, nullptr, &detail);
  std::vector<DecoderRequest> requests = BuildDecoderRequests(detail, config.decoder.topK);
  if (!config.decoder.fullBuffer) {
    for (DecoderRequest& request : requests) {
      request.context = config.decoderContext + request.context;  // v3.1a
    }
  }
  SequenceFits fits = [decoder](const std::string& context, const std::vector<std::string>& texts) {
    size_t limit = decoder->largestLength();
    for (const std::vector<int32_t>& seq : decoder->sequences(context, texts)) {
      if (seq.size() > limit) {
        return false;
      }
    }
    return true;
  };
  std::vector<std::string> pinned(detail.size());  // v3.4: "" = no pin decided in this pass
  std::shared_ptr<DecoderTrace> trace;
  if (config.recordTrace) {
    trace = std::make_shared<DecoderTrace>();
    trace->pass = "key";
  }
  // A newer key makes this job stale: it is dropped (not published, the slot keeps the encoder stage).
  auto dropIfStale = [&](bool cancelled = false) {
    if (!cancelled && !isStale()) {
      return false;
    }
    result.stale = true;
    result.decoderStage = DecoderStage::kStale;
    result.decoderMs = MsSince(t0);
    return true;
  };
  for (const DecoderRequest& request : requests) {
    if (dropIfStale()) {
      return result;
    }
    // v3.4: left text with this pass's pins, candidate + right text; v3.0-v3.3: the
    // candidate with the pre-pin text on its left
    DecoderScoreInput input;
    if (config.decoder.fullBuffer) {
      // the trimming tokenizes again at every step: it polls the generation too (v3.4e)
      input = BuildFullBufferInput(config.decoderContext, detail, pinned, request, config.decoder, fits, isStale);
      result.decoderFallbacks += input.fallback ? 1 : 0;
    } else {
      input.context = request.context;
      input.texts = request.values;
    }
    if (dropIfStale(input.cancelled)) {
      return result;  // right before the model call
    }
    std::vector<double> scores;
    bool fromCache = false;
    if (scoreCache->lookup(input.context, input.texts, &scores)) {
      ++result.decoderCached;
      fromCache = true;
    } else {
      DecoderCallStats stats;
      if (!decoder->score(input.context, input.texts, &scores, &stats)) {
        ++result.decoderNoDecision;
        if (trace != nullptr) {
          trace->entries.push_back(MakeTraceEntry(request, nullptr, nullptr, "", false, input.fallback));
        }
        continue;  // did not fit the context or failed: no decision for this node
      }
      if (dropIfStale()) {
        return result;  // a newer key arrived during the call: nothing of this job is stored or used
      }
      ++result.decoderCalls;
      scoreCache->store(input.context, input.texts, scores);
    }
    WalkPin pin;
    DecisionTrace decision;
    bool decided = DecideDecoderPin(request, scores, config.decoder, engine->variants(), &pin, trace != nullptr ? &decision : nullptr);
    if (decided) {
      pinned[request.node] = pin.value;
      result.pins.push_back(pin);
    }
    if (trace != nullptr) {
      trace->entries.push_back(MakeTraceEntry(request, &scores, &decision, decided ? pin.value : "", fromCache, input.fallback));
    }
  }
  if (dropIfStale()) {
    return result;  // right before publishing
  }
  result.trace = trace;
  result.decoderMs = MsSince(t0);
  result.decoderStage = requests.empty() ? DecoderStage::kNone : DecoderStage::kScored;
  result.decoderDone = true;
  slot->publish(result);
  return result;
}

DecoderScoreInput BuildFullBufferInput(const std::string& decoderContext,
                                       const std::vector<InWalkNode>& nodes,
                                       const std::vector<std::string>& pinned,
                                       const DecoderRequest& request,
                                       const DecoderParams& params,
                                       const SequenceFits& fits,
                                       const std::function<bool()>& cancelled) {
  auto textOf = [&](size_t j) -> const std::string& {
    return j < pinned.size() && !pinned[j].empty() ? pinned[j] : nodes[j].shown;
  };
  std::string left = decoderContext;
  for (size_t j = 0; j < request.node && j < nodes.size(); ++j) {
    left += textOf(j);
  }
  std::string right;
  // stop collecting once the cap is certainly reached (a char is at most 4 bytes)
  size_t capBytes = params.suffixCapChars > SIZE_MAX / 4 ? SIZE_MAX : params.suffixCapChars * 4;
  for (size_t j = request.node + 1; j < nodes.size() && right.size() < capBytes; ++j) {
    right += textOf(j);
  }
  right = HeadChars(right, params.suffixCapChars);

  auto fitsOk = [&fits](const std::string& context, const std::vector<std::string>& texts) {
    return !fits || fits(context, texts);
  };
  DecoderScoreInput input;
  auto trimToFit = [&fitsOk, &cancelled, &input](std::string context, const std::vector<std::string>& texts) {
    while (!context.empty() && !fitsOk(context, texts)) {
      if (cancelled && cancelled()) {
        input.cancelled = true;  // a newer key: stop tokenizing
        return context;
      }
      size_t first = 0;
      NextCodePoint(context, &first);  // drop the oldest char
      context.erase(0, first);
    }
    return context;
  };

  std::string context = TailChars(left, Decoder::kMaxContextChars);
  for (const std::string& v : request.values) {
    input.texts.push_back(v + right);
  }
  input.context = trimToFit(context, input.texts);
  if (input.cancelled) {
    return input;
  }
  if (!right.empty() && !fitsOk(input.context, input.texts)) {
    // candidate + right text alone is over the limit: score the candidate only
    input.fallback = true;
    input.texts = request.values;
    input.context = trimToFit(context, input.texts);
  }
  return input;
}

PauseGateResult RunPauseGate(Engine* engine, Decoder* decoder,
                             DecoderScoreCache* scoreCache,
                             const PipelineConfig& config, uint64_t generation,
                             const std::vector<std::string>& readings,
                             SlothEGrid* snapshot,
                             const std::function<bool()>& isStale) {
  PauseGateResult result;
  result.generation = generation;
  if (isStale()) {
    result.skipped = true;
    return result;
  }
  bool cacheHit = false;
  result.encoder = engine->forward(readings, &result.forwardMs, &cacheHit, &config.encoderContext);
  if (result.encoder == nullptr) {
    result.encoderFailed = true;
    return result;
  }
  auto t0 = std::chrono::steady_clock::now();
  std::vector<InWalkNode> detail;
  snapshot->rescoredWalk(*result.encoder, engine->vocabulary(), engine->variants(),
                         config.inWalk, nullptr, nullptr, &detail);
  std::vector<DecoderRequest> requests = BuildDecoderRequests(detail, config.decoder.topK);
  result.requests = static_cast<int>(requests.size());
  std::vector<std::string> pinnedValue(detail.size());  // "" = not pinned in this pass
  std::shared_ptr<DecoderTrace> trace;
  if (config.recordTrace) {
    trace = std::make_shared<DecoderTrace>();
    trace->pass = "pause";
  }
  for (const DecoderRequest& request : requests) {
    if (isStale()) {
      result.stale = true;
      result.decoderMs = MsSince(t0);
      return result;
    }
    // walk2/w9.py gate() mode "F": left text with this pass's pins, candidate, right text as shown
    std::string left = config.decoderContext;
    for (size_t j = 0; j < request.node; ++j) {
      left += pinnedValue[j].empty() ? detail[j].shown : pinnedValue[j];
    }
    std::string right;
    for (size_t j = request.node + 1; j < detail.size(); ++j) {
      right += detail[j].shown;
    }
    std::vector<std::string> texts;
    for (const std::string& v : request.values) {
      texts.push_back(v + right);
    }
    std::vector<double> scores;
    bool fromCache = false;
    if (scoreCache->lookup(left, texts, &scores)) {
      ++result.decoderCached;
      fromCache = true;
    } else {
      DecoderCallStats stats;
      if (decoder == nullptr || !decoder->score(left, texts, &scores, &stats)) {
        ++result.noDecision;
        if (trace != nullptr) {
          trace->entries.push_back(MakeTraceEntry(request, nullptr, nullptr, "", false, false));
        }
        continue;
      }
      ++result.decoderCalls;
      scoreCache->store(left, texts, scores);
    }
    WalkPin pin;
    DecisionTrace decision;
    bool decided = DecideDecoderPin(request, scores, config.decoder, engine->variants(), &pin, trace != nullptr ? &decision : nullptr);
    if (decided) {
      pinnedValue[request.node] = pin.value;
      result.pins.push_back(pin);
    }
    if (trace != nullptr) {
      trace->entries.push_back(MakeTraceEntry(request, &scores, &decision, decided ? pin.value : "", fromCache, false));
    }
  }
  result.trace = trace;
  result.decoderMs = MsSince(t0);
  return result;
}

std::shared_ptr<const ForwardResult> ProvisionalResult(
    const std::shared_ptr<const ForwardResult>& base,
    const std::vector<std::string>& baseReadings,
    const std::vector<std::string>& readings, size_t* knownPrefix) {
  size_t prefix = 0;
  while (prefix < baseReadings.size() && prefix < readings.size() &&
         baseReadings[prefix] == readings[prefix]) {
    ++prefix;
  }
  *knownPrefix = prefix;
  if (base == nullptr || prefix == 0) {
    return nullptr;
  }
  auto view = std::make_shared<ForwardResult>();
  view->charCount = base->charCount;
  view->base = base->base != nullptr ? base->base : base;
  view->knownPrefix = std::min(prefix, base->base != nullptr ? base->knownPrefix : prefix);
  view->viewLength = readings.size();
  view->contextLength = view->base->contextLength;
  *knownPrefix = view->knownPrefix;
  return view;
}

void CarriedContext::commit(const std::vector<CarriedChar>& chars, double now) {
  chars_.insert(chars_.end(), chars.begin(), chars.end());
  if (chars_.size() > kMaxChars) {
    chars_.erase(chars_.begin(), chars_.end() - static_cast<std::ptrdiff_t>(kMaxChars));
  }
  lastCommit_ = now;
}

std::string CarriedContext::popLast() {
  if (chars_.empty()) {
    return {};
  }
  std::string text = chars_.back().text;
  chars_.pop_back();
  return text;
}

std::vector<std::string> CarriedContext::encoderReadings() const {
  std::vector<std::string> out;
  for (auto it = chars_.rbegin(); it != chars_.rend() && !it->reading.empty() && out.size() < kMaxSyllables; ++it) {
    out.push_back(it->reading);
  }
  std::reverse(out.begin(), out.end());
  return out;
}

std::string CarriedContext::decoderText() const {
  std::string text;
  for (const CarriedChar& c : chars_) {
    text += c.text;
  }
  return text;
}

std::string NewBufferResetReason(const CarriedContext& context, double now,
                                 SelectionCheck selection) {
  if (context.empty()) {
    return {};
  }
  double since = now - context.lastCommit();
  if (since > CarriedContext::kIdleSeconds) {
    return "idle";
  }
  if (selection == SelectionCheck::kMismatch) {
    return "moved";
  }
  if (selection == SelectionCheck::kUnavailable && since > CarriedContext::kNoSelectionSeconds) {
    return "no_selection";
  }
  return {};
}

bool IsZhuyinReading(const std::string& reading) {
  if (reading.empty()) {
    return false;
  }
  size_t i = 0;
  while (i < reading.size()) {
    uint32_t cp = NextCodePoint(reading, &i);
    bool letter = cp >= 0x3105 && cp <= 0x3129;                              // ㄅ..ㄩ
    bool tone = cp == 0x02CA || cp == 0x02C7 || cp == 0x02CB || cp == 0x02D9 || cp == 0x02C9;  // ˊ ˇ ˋ ˙ ˉ
    if (!letter && !tone) {
      return false;
    }
  }
  return true;
}

std::vector<CarriedChar> TextChars(const std::string& text) {
  std::vector<CarriedChar> out;
  for (std::string& c : Utf8Chars(text)) {
    out.push_back({std::string(), std::move(c)});
  }
  return out;
}

std::vector<CarriedChar> CommittedChars(
    const Formosa::Gramambular2::ReadingGrid::WalkResult& walk,
    const std::string& separator) {
  std::vector<CarriedChar> out;
  for (const auto& node : walk.nodes) {
    std::vector<std::string> chars = Utf8Chars(node->value());
    std::vector<std::string> syllables;
    const std::string& reading = node->reading();
    for (size_t a = 0;;) {
      size_t b = separator.empty() ? std::string::npos : reading.find(separator, a);
      syllables.push_back(reading.substr(a, b == std::string::npos ? std::string::npos : b - a));
      if (b == std::string::npos) {
        break;
      }
      a = b + separator.size();
    }
    bool paired = chars.size() == node->spanningLength() && syllables.size() == chars.size() &&
                  std::all_of(syllables.begin(), syllables.end(), IsZhuyinReading);
    for (size_t k = 0; k < chars.size(); ++k) {
      out.push_back({paired ? syllables[k] : std::string(), chars[k]});
    }
  }
  return out;
}
}  // namespace McBopomofoSlothE
