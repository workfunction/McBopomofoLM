// McBopomofoLM v3.4q correction log: attribution of the walk on screen and the event dictionaries.
// See SlothECorrection.h. Reporting only.

#import "SlothECorrection.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace McBopomofoSlothE {

using Formosa::Gramambular2::ReadingGrid;

namespace {

bool IsZhuyinPart(const std::string& part) {
  return !part.empty() && IsZhuyinReading(part);
}

// A node whose readings are all pseudo-readings or symbols (_lit_x, _punctuation_..., a space).
bool IsLiteralReading(const std::string& reading, const std::string& separator) {
  if (reading.empty()) {
    return true;
  }
  size_t from = 0;
  while (true) {
    size_t at = separator.empty() ? std::string::npos : reading.find(separator, from);
    std::string part = reading.substr(from, at == std::string::npos ? std::string::npos : at - from);
    if (IsZhuyinPart(part)) {
      return false;
    }
    if (at == std::string::npos) {
      return true;
    }
    from = at + separator.size();
  }
}

}  // namespace

std::vector<CorrNode> CorrAttributeNodes(
    const ReadingGrid::WalkResult& shown, const ReadingGrid::WalkResult& stock,
    const std::vector<WalkPin>& appliedPins,
    const std::function<bool(const ReadingGrid::NodePtr&)>& isOverrideSuggestion,
    const std::string& separator,
    const std::function<bool(const ReadingGrid::NodePtr&)>& isLearned) {
  std::set<std::tuple<size_t, size_t, std::string>> stockNodes;
  size_t pos = 0;
  for (const auto& node : stock.nodes) {
    size_t len = node->spanningLength();
    stockNodes.insert(std::make_tuple(pos, len, node->value()));
    pos += len;
  }
  std::vector<CorrNode> out;
  pos = 0;
  for (const auto& node : shown.nodes) {
    CorrNode cn;
    cn.start = pos;
    cn.len = node->spanningLength();
    cn.text = node->value();
    cn.reading = node->reading();
    pos += cn.len;
    if (node->isOverridden()) {
      if (isOverrideSuggestion && isOverrideSuggestion(node)) {
        cn.src = "override";
      } else if (isLearned && isLearned(node)) {
        cn.src = "learned";  // v3.4r
      } else {
        cn.src = "user";
      }
    } else if (IsLiteralReading(cn.reading, separator)) {
      cn.src = "literal";
    } else {
      const WalkPin* pause = nullptr;
      const WalkPin* key = nullptr;
      for (const WalkPin& pin : appliedPins) {
        if (pin.start == cn.start && pin.len == cn.len && pin.value == cn.text) {
          (pin.sticky ? pause : key) = &pin;
        }
      }
      if (pause != nullptr) {
        cn.src = "pause";
      } else if (key != nullptr) {
        cn.src = "pin";
      } else if (stockNodes.count(std::make_tuple(cn.start, cn.len, cn.text)) != 0) {
        cn.src = "stock";
      } else {
        cn.src = "inwalk";
      }
    }
    out.push_back(std::move(cn));
  }
  return out;
}

std::vector<std::pair<std::string, std::string>> CorrCharSources(const std::vector<CorrNode>& nodes) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const CorrNode& n : nodes) {
    for (const std::string& ch : Utf8Chars(n.text)) {
      out.emplace_back(ch, n.src);
    }
  }
  return out;
}

std::vector<CorrEncoderPosition> CorrEncoderTop(const ForwardResult& r, const Vocabulary& vocab,
                                                size_t start, size_t len, const std::string& from,
                                                const std::string& to, size_t k) {
  std::vector<CorrEncoderPosition> out;
  const ForwardResult* root = &r;
  while (root->base != nullptr) {
    root = root->base.get();
  }
  std::vector<std::string> fromChars = Utf8Chars(from);
  std::vector<std::string> toChars = Utf8Chars(to);
  std::vector<int32_t> legal;
  for (size_t p = start; p < start + len; ++p) {
    if (!r.known(p) || p >= root->ids.size() || p >= r.length()) {
      continue;
    }
    CorrEncoderPosition e;
    e.pos = p;
    vocab.legalChars(root->ids[p], &legal);
    std::vector<std::pair<double, int32_t>> scored;
    for (int32_t c : legal) {
      if (c == kUnkCharId) {
        continue;  // many chars share it: no char to name
      }
      double lp = LogProb(*root, vocab, p, c);
      if (std::isfinite(lp)) {
        scored.emplace_back(lp, c);
      }
    }
    size_t take = std::min(k, scored.size());
    std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(take), scored.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    for (size_t i = 0; i < take; ++i) {
      std::string ch = vocab.charForId(scored[i].second);
      if (!ch.empty()) {
        e.top.emplace_back(ch, scored[i].first);
      }
    }
    auto lpOf = [&](const std::string& ch, double* out) {
      int32_t id = vocab.charId(ch);
      if (id < 0) {
        return false;
      }
      double v = CharLogProb(*root, vocab, p, id);
      if (!std::isfinite(v)) {
        return false;
      }
      *out = v;
      return true;
    };
    if (fromChars.size() == len) {
      e.fromChar = fromChars[p - start];
      e.hasFrom = lpOf(e.fromChar, &e.fromLogProb);
    }
    if (toChars.size() == len) {
      e.toChar = toChars[p - start];
      e.hasTo = lpOf(e.toChar, &e.toLogProb);
    }
    out.push_back(std::move(e));
  }
  return out;
}

namespace {

NSString* S(const std::string& s) {
  NSString* r = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
  return r != nil ? r : @"";
}

id Num(double v) {
  if (!std::isfinite(v)) {
    return [NSNull null];
  }
  return @(std::round(v * 1e4) / 1e4);
}

NSArray* Strings(const std::vector<std::string>& v) {
  NSMutableArray* a = [NSMutableArray arrayWithCapacity:v.size()];
  for (const std::string& s : v) {
    [a addObject:S(s)];
  }
  return a;
}

NSArray* Numbers(const std::vector<double>& v) {
  NSMutableArray* a = [NSMutableArray arrayWithCapacity:v.size()];
  for (double x : v) {
    [a addObject:Num(x)];
  }
  return a;
}

NSArray* NodesJSON(const std::vector<CorrNode>& nodes) {
  NSMutableArray* a = [NSMutableArray arrayWithCapacity:nodes.size()];
  for (const CorrNode& n : nodes) {
    [a addObject:@{@"s" : @(n.start), @"n" : @(n.len), @"t" : S(n.text), @"src" : S(n.src)}];
  }
  return a;
}

NSArray* EncoderJSON(const std::vector<CorrEncoderPosition>& enc) {
  NSMutableArray* a = [NSMutableArray array];
  for (const CorrEncoderPosition& e : enc) {
    NSMutableArray* top = [NSMutableArray array];
    for (const auto& t : e.top) {
      [top addObject:@[ S(t.first), Num(t.second) ]];
    }
    NSMutableDictionary* d = [@{@"pos" : @(e.pos), @"top" : top} mutableCopy];
    if (e.hasFrom) {
      d[@"from"] = S(e.fromChar);
      d[@"from_lp"] = Num(e.fromLogProb);
    }
    if (e.hasTo) {
      d[@"to"] = S(e.toChar);
      d[@"to_lp"] = Num(e.toLogProb);
    }
    [a addObject:d];
  }
  return a;
}

NSArray* DecoderJSON(const std::vector<DecoderTraceEntry>& dec, const std::string& pass) {
  NSMutableArray* a = [NSMutableArray array];
  for (const DecoderTraceEntry& t : dec) {
    NSMutableDictionary* d = [NSMutableDictionary dictionary];
    d[@"s"] = @(t.start);
    d[@"n"] = @(t.len);
    d[@"pass"] = S(pass);
    d[@"values"] = Strings(t.values);
    d[@"enc"] = Numbers(t.enc);
    if (!t.dec.empty()) {
      d[@"dec"] = Numbers(t.dec);
    }
    if (!t.blend.empty()) {
      d[@"blend"] = Numbers(t.blend);
      d[@"p"] = Num(t.prob);
      d[@"best"] = S(t.best);
    }
    d[@"shown"] = S(t.shown);
    d[@"raw"] = S(t.raw);
    d[@"pin"] = S(t.pin);
    d[@"cached"] = @(t.cached);
    if (t.fallback) {
      d[@"fallback"] = @YES;
    }
    [a addObject:d];
  }
  return a;
}

}  // namespace

NSDictionary<NSString*, id>* CorrEventDictionary(const CorrEvent& e) {
  NSMutableDictionary* d = [NSMutableDictionary dictionary];
  d[@"ev"] = S(e.kind);
  d[@"id"] = @(e.id);
  if (e.snap.buf != 0) {
    d[@"buf"] = @(e.snap.buf);
  }
  if (!e.snap.app.empty()) {
    d[@"app"] = S(e.snap.app);
  }
  d[@"ai"] = S(e.snap.ai);
  d[@"readings"] = Strings(e.snap.readings);
  d[@"shown"] = S(e.snap.shown);
  if (!e.snap.ctx.empty()) {
    d[@"ctx"] = S(e.snap.ctx);
  }
  d[@"nodes"] = NodesJSON(e.snap.nodes);

  if (e.kind == "pick") {
    d[@"window"] = S(e.window);
    d[@"start"] = @(e.start);
    d[@"len"] = @(e.len);
    d[@"from_start"] = @(e.fromStart);
    d[@"from_len"] = @(e.fromLen);
    d[@"from"] = S(e.from);
    d[@"from_src"] = S(e.fromSrc);
    d[@"to"] = S(e.to);
    d[@"rank"] = @(e.rank);
    d[@"top5"] = Strings(e.top5);
    if (!e.fromReading.empty() || !e.toReading.empty()) {
      d[@"from_reading"] = S(e.fromReading);
      d[@"to_reading"] = S(e.toReading);
    }
    if (!e.enc.empty()) {
      d[@"enc"] = EncoderJSON(e.enc);
    }
    if (!e.dec.empty()) {
      d[@"dec"] = DecoderJSON(e.dec, e.decPass);
    }
  } else if (e.kind == "pick_result") {
    d[@"of"] = @(e.of);
    d[@"outcome"] = S(e.outcome);
  } else if (e.kind == "delete") {
    d[@"key"] = S(e.key);
    d[@"cursor"] = @(e.cursor);
    d[@"removed_readings"] = Strings(e.removedReadings);
    d[@"removed_text"] = S(e.removedText);
    d[@"removed_src"] = S(e.removedSrc);
  } else if (e.kind == "commit") {
    d[@"text"] = S(e.text);
    d[@"picks"] = @(e.picks);
    d[@"deletes"] = @(e.deletes);
  } else if (e.kind == "retype_after_commit") {
    d[@"text"] = S(e.text);
    d[@"deleted"] = @(e.deleted);
    d[@"approx"] = @YES;
    d[@"tail"] = S(e.tail);
    d[@"tail_src"] = Strings(e.tailSrc);
    if (e.prevBuf != 0) {
      d[@"prev_buf"] = @(e.prevBuf);
    }
    d[@"prev_text"] = S(e.prevText);
    d[@"after_commit_ms"] = @(std::llround(e.afterCommitMs));
    d[@"retype_ms"] = @(std::llround(e.retypeMs));
  }
  return d;
}

}  // namespace McBopomofoSlothE
