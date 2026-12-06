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

#include "McBopomofoLM.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gramambular2/reading_grid.h"

namespace McBopomofo {

static constexpr std::string_view kMacroPrefix = "MACRO@";
static constexpr double kMacroScore = -8.0;

// McBopomofoLM v3.2c (English mode): "_lit_" + one printable ASCII char (not
// space; a space is the reading " ") is a reading whose only unigram is that
// char, score 0. The grid holds English letters, digits and half-width
// punctuation as literal nodes of the composing buffer; to the encoder they are
// like punctuation (not a Zhuyin syllable: <unk>).
static constexpr std::string_view kLiteralPrefix = "_lit_";

static bool LiteralValue(const std::string& key, std::string* value) {
  if (key.size() != kLiteralPrefix.size() + 1 ||
      key.compare(0, kLiteralPrefix.size(), kLiteralPrefix) != 0) {
    return false;
  }
  unsigned char c = static_cast<unsigned char>(key.back());
  if (c < 0x21 || c > 0x7e) {
    return false;
  }
  if (value != nullptr) {
    *value = std::string(1, key.back());
  }
  return true;
}

void McBopomofoLM::loadLanguageModel(const char* languageModelDataPath) {
  if (languageModelDataPath) {
    languageModel_.close();
    languageModel_.open(languageModelDataPath);
  }
}

bool McBopomofoLM::isDataModelLoaded() const {
  return languageModel_.isLoaded();
}

void McBopomofoLM::loadAssociatedPhrasesV2(const char* associatedPhrasesPath) {
  if (associatedPhrasesPath) {
    associatedPhrasesV2_.close();
    associatedPhrasesV2_.open(associatedPhrasesPath);
  }
}

void McBopomofoLM::loadUserPhrases(const char* userPhrasesDataPath,
                                   const char* excludedPhrasesDataPath) {
  userPhrases_.close();
  excludedPhrases_.close();

  if (userPhrasesDataPath) {
    userPhrasesDataPath_ = userPhrasesDataPath;
    userPhrases_.open(userPhrasesDataPath);
  } else {
    userPhrasesDataPath_.reset();
  }

  if (excludedPhrasesDataPath) {
    excludedPhrasesDataPath_ = excludedPhrasesDataPath;
    excludedPhrases_.open(excludedPhrasesDataPath);
  } else {
    excludedPhrasesDataPath_.reset();
  }
}

void McBopomofoLM::loadLearnedPhrases(const char* learnedPhrasesDataPath) {
  learnedPhrases_.close();
  if (learnedPhrasesDataPath) {
    learnedPhrasesDataPath_ = learnedPhrasesDataPath;
    learnedPhrases_.open(learnedPhrasesDataPath);
  } else {
    learnedPhrasesDataPath_.reset();
  }
}

bool McBopomofoLM::isAssociatedPhrasesV2Loaded() const {
  return associatedPhrasesV2_.isLoaded();
}

void McBopomofoLM::loadPhraseReplacementMap(const char* phraseReplacementPath) {
  phraseReplacement_.close();

  if (phraseReplacementPath) {
    phraseReplacementPath_ = phraseReplacementPath;
    phraseReplacement_.open(phraseReplacementPath);
  } else {
    phraseReplacementPath_.reset();
  }
}

static McBopomofoLM::IssueType TranslateIssue(
    ByteBlockBackedDictionary::Issue::Type t) {
  switch (t) {
    case ByteBlockBackedDictionary::Issue::Type::MISSING_SECOND_COLUMN:
      return McBopomofoLM::IssueType::MISSING_SECOND_COLUMN;
    case ByteBlockBackedDictionary::Issue::Type::NULL_CHARACTER_IN_TEXT:
      return McBopomofoLM::IssueType::NULL_CHARACTER_IN_TEXT;
    default:
      // should not happen
      return McBopomofoLM::IssueType::NO_ISSUE;
  }
}

std::vector<McBopomofoLM::UserFileIssue> McBopomofoLM::getUserFileIssues()
    const {
  std::vector<McBopomofoLM::UserFileIssue> issues;

  if (userPhrasesDataPath_.has_value()) {
    for (const auto& issue : userPhrases_.getParsingIssues()) {
      issues.emplace_back(McBopomofoLM::UserFileType::USER_PHRASES,
                          userPhrasesDataPath_.value(),
                          TranslateIssue(issue.type), issue.lineNumber);
    }
  }

  if (learnedPhrasesDataPath_.has_value()) {
    for (const auto& issue : learnedPhrases_.getParsingIssues()) {
      issues.emplace_back(McBopomofoLM::UserFileType::USER_PHRASES,
                          learnedPhrasesDataPath_.value(),
                          TranslateIssue(issue.type), issue.lineNumber);
    }
  }

  if (excludedPhrasesDataPath_.has_value()) {
    for (const auto& issue : excludedPhrases_.getParsingIssues()) {
      issues.emplace_back(McBopomofoLM::UserFileType::EXCLUDED_PHRASES,
                          excludedPhrasesDataPath_.value(),
                          TranslateIssue(issue.type), issue.lineNumber);
    }
  }

  if (phraseReplacementPath_.has_value()) {
    for (const auto& issue : phraseReplacement_.getParsingIssues()) {
      issues.emplace_back(McBopomofoLM::UserFileType::PHRASE_REPLACEMENT_MAP,
                          phraseReplacementPath_.value(),
                          TranslateIssue(issue.type), issue.lineNumber);
    }
  }

  return issues;
}

std::vector<Formosa::Gramambular2::LanguageModel::Unigram>
McBopomofoLM::getUnigrams(const std::string& key) {
  if (key == " ") {
    std::vector<Formosa::Gramambular2::LanguageModel::Unigram> spaceUnigrams;
    spaceUnigrams.emplace_back(" ", 0);
    return spaceUnigrams;
  }

  std::string literal;
  if (LiteralValue(key, &literal)) {
    std::vector<Formosa::Gramambular2::LanguageModel::Unigram> literalUnigrams;
    literalUnigrams.emplace_back(literal, 0);
    return literalUnigrams;
  }

  std::vector<Formosa::Gramambular2::LanguageModel::Unigram> allUnigrams;
  std::vector<Formosa::Gramambular2::LanguageModel::Unigram> userUnigrams;

  std::unordered_set<std::string> excludedValues;
  std::unordered_set<std::string> insertedValues;

  if (excludedPhrases_.hasUnigrams(key)) {
    std::vector<Formosa::Gramambular2::LanguageModel::Unigram>
        excludedUnigrams = excludedPhrases_.getUnigrams(key);
    std::transform(excludedUnigrams.begin(), excludedUnigrams.end(),
                   std::inserter(excludedValues, excludedValues.end()),
                   [](const Formosa::Gramambular2::LanguageModel::Unigram& u) {
                     return u.value();
                   });
  }

  if (userPhrases_.hasUnigrams(key)) {
    std::vector<Formosa::Gramambular2::LanguageModel::Unigram> rawUserUnigrams =
        userPhrases_.getUnigrams(key);
    userUnigrams = filterAndTransformUnigrams(rawUserUnigrams, excludedValues,
                                              insertedValues);
  }

  // v3.4s (Sol r61): the auto-added words, a second user phrase file with the same score
  if (learnedPhrases_.hasUnigrams(key)) {
    std::vector<Formosa::Gramambular2::LanguageModel::Unigram> more =
        filterAndTransformUnigrams(learnedPhrases_.getUnigrams(key),
                                   excludedValues, insertedValues);
    userUnigrams.insert(userUnigrams.end(), more.begin(), more.end());
  }

  // v3.4s: temporary learned phrases, after her own (multi-syllable keys only: they are 2-4 syllables)
  if (std::shared_ptr<const TemporaryPhrases> temp = temporaryPhrases();
      temp != nullptr &&
      key.find(Formosa::Gramambular2::ReadingGrid::kDefaultSeparator) != std::string::npos) {
    auto it = temp->find(key);
    if (it != temp->end()) {
      std::vector<Formosa::Gramambular2::LanguageModel::Unigram> raw;
      for (const std::string& v : it->second) {
        raw.emplace_back(v, UserPhrasesLM::kUserUnigramScore);
      }
      std::vector<Formosa::Gramambular2::LanguageModel::Unigram> more =
          filterAndTransformUnigrams(raw, excludedValues, insertedValues);
      userUnigrams.insert(userUnigrams.end(), more.begin(), more.end());
    }
  }

  if (languageModel_.hasUnigrams(key)) {
    std::vector<Formosa::Gramambular2::LanguageModel::Unigram>
        rawGlobalUnigrams = languageModel_.getUnigrams(key);
    allUnigrams = filterAndTransformUnigrams(rawGlobalUnigrams, excludedValues,
                                             insertedValues);
  }

  // This relies on the fact that we always use the default separator.
  bool isKeyMultiSyllable =
      key.find(Formosa::Gramambular2::ReadingGrid::kDefaultSeparator) !=
      std::string::npos;

  // If key is multi-syllabic (for example, ㄉㄨㄥˋ-ㄈㄢˋ), we just
  // insert all collected userUnigrams on top of the unigrams fetched from
  // the database. If key is mono-syllabic (for example, ㄉㄨㄥˋ), then
  // we'll have to rewrite the collected userUnigrams.
  //
  // This is because, by default, user unigrams have a score of 0, which
  // guarantees that grid walks will choose them. This is problematic,
  // however, when a single-syllabic user phrase is competing with other
  // multisyllabic phrases that start with the same syllable. For example,
  // if a user has 丼 for ㄉㄨㄥˋ, and because that unigram has a score
  // of 0, no other phrases in the database that start with ㄉㄨㄥˋ would
  // be able to compete with it. Without the rewrite, ㄉㄨㄥˋ-ㄗㄨㄛˋ
  // would always result in "丼" + "作" instead of "動作" because the
  // node for "丼" would dominate the walk.
  if (isKeyMultiSyllable || allUnigrams.empty()) {
    allUnigrams.insert(allUnigrams.begin(), userUnigrams.begin(),
                       userUnigrams.end());
  } else if (!userUnigrams.empty()) {
    // Find the highest score from the existing allUnigrams.
    double topScore = std::numeric_limits<double>::lowest();
    for (const auto& unigram : allUnigrams) {
      topScore = std::max(topScore, unigram.score());
    }

    // Boost by a very small number. This is the score for user phrases.
    constexpr double epsilon = 0.000000001;
    double boostedScore = topScore + epsilon;

    std::vector<Formosa::Gramambular2::LanguageModel::Unigram>
        rewrittenUserUnigrams;
    for (const auto& unigram : userUnigrams) {
      rewrittenUserUnigrams.emplace_back(unigram.value(), boostedScore);
    }
    allUnigrams.insert(allUnigrams.begin(), rewrittenUserUnigrams.begin(),
                       rewrittenUserUnigrams.end());
  }

  return allUnigrams;
}

bool McBopomofoLM::hasUnigrams(const std::string& key) {
  if (key == " " || LiteralValue(key, nullptr)) {
    return true;
  }

  if (!excludedPhrases_.hasUnigrams(key)) {
    if (std::shared_ptr<const TemporaryPhrases> temp = temporaryPhrases();
        temp != nullptr && temp->count(key) > 0) {
      return true;
    }
    return userPhrases_.hasUnigrams(key) || learnedPhrases_.hasUnigrams(key) ||
           languageModel_.hasUnigrams(key);
  }

  return !getUnigrams(key).empty();
}

std::string McBopomofoLM::getReading(const std::string& value) const {
  std::vector<ParselessLM::FoundReading> foundReadings =
      languageModel_.getReadings(value);
  double topScore = std::numeric_limits<double>::lowest();
  std::string topValue;
  for (const auto& foundReading : foundReadings) {
    if (foundReading.score > topScore) {
      topValue = foundReading.reading;
      topScore = foundReading.score;
    }
  }
  return topValue;
}

std::vector<AssociatedPhrasesV2::Phrase> McBopomofoLM::findAssociatedPhrasesV2(
    const std::string& prefixValue,
    const std::vector<std::string>& prefixReadings) const {
  return associatedPhrasesV2_.findPhrases(prefixValue, prefixReadings);
}

void McBopomofoLM::setPhraseReplacementEnabled(bool enabled) {
  phraseReplacementEnabled_ = enabled;
}

bool McBopomofoLM::phraseReplacementEnabled() const {
  return phraseReplacementEnabled_;
}

void McBopomofoLM::setExternalConverterEnabled(bool enabled) {
  externalConverterEnabled_ = enabled;
}

bool McBopomofoLM::externalConverterEnabled() const {
  return externalConverterEnabled_;
}

void McBopomofoLM::setExternalConverter(
    std::function<std::string(const std::string&)> externalConverter) {
  externalConverter_ = std::move(externalConverter);
}

void McBopomofoLM::setMacroConverter(
    std::function<std::string(const std::string&)> macroConverter) {
  macroConverter_ = std::move(macroConverter);
}

std::string McBopomofoLM::convertMacro(const std::string& input) const {
  if (macroConverter_ != nullptr) {
    return macroConverter_(input);
  }
  return input;
}

std::vector<Formosa::Gramambular2::LanguageModel::Unigram>
McBopomofoLM::filterAndTransformUnigrams(
    const std::vector<Formosa::Gramambular2::LanguageModel::Unigram>& unigrams,
    const std::unordered_set<std::string>& excludedValues,
    std::unordered_set<std::string>& insertedValues) const {
  std::vector<Formosa::Gramambular2::LanguageModel::Unigram> results;

  for (auto&& unigram : unigrams) {
    // excludedValues filters out the unigrams with the original value.
    // insertedValues filters out the ones with the converted value
    const std::string& rawValue = unigram.value();
    if (excludedValues.find(rawValue) != excludedValues.end()) {
      continue;
    }

    std::string value = rawValue;
    if (phraseReplacementEnabled_) {
      std::string replacement = phraseReplacement_.valueForKey(value);
      if (!replacement.empty()) {
        if (value != replacement) {
          value = replacement;
        }
      }
    }
    if (macroConverter_ != nullptr) {
      std::string replacement = macroConverter_(value);
      if (value != replacement) {
        value = replacement;
      }
    }

    // Check if the string is an unsupported macro
    if (unigram.score() == kMacroScore && value.size() > kMacroPrefix.size() &&
        value.compare(0, kMacroPrefix.size(), kMacroPrefix) == 0) {
      continue;
    }

    if (externalConverterEnabled_ && externalConverter_ != nullptr) {
      std::string replacement = externalConverter_(value);
      if (value != replacement) {
        value = replacement;
      }
    }
    if (insertedValues.find(value) == insertedValues.end()) {
      results.emplace_back(value, unigram.score(), rawValue);
      insertedValues.insert(value);
    }
  }
  return results;
}

void McBopomofoLM::loadLanguageModel(std::unique_ptr<ParselessPhraseDB> db) {
  languageModel_.close();
  languageModel_.open(std::move(db));
}

void McBopomofoLM::loadAssociatedPhrasesV2(
    std::unique_ptr<ParselessPhraseDB> db) {
  associatedPhrasesV2_.close();
  associatedPhrasesV2_.open(std::move(db));
}

void McBopomofoLM::loadUserPhrases(const char* data, size_t length) {
  userPhrases_.close();
  userPhrases_.load(data, length);
}

void McBopomofoLM::loadExcludedPhrases(const char* data, size_t length) {
  excludedPhrases_.close();
  excludedPhrases_.load(data, length);
}

void McBopomofoLM::loadPhraseReplacementMap(const char* data, size_t length) {
  phraseReplacement_.close();
  phraseReplacement_.load(data, length);
}

}  // namespace McBopomofo

namespace McBopomofo {

void McBopomofoLM::setTemporaryPhrases(std::shared_ptr<const TemporaryPhrases> phrases) {
  std::lock_guard<std::mutex> lock(temporaryMutex_);
  temporaryPhrases_ = std::move(phrases);
}

std::shared_ptr<const McBopomofoLM::TemporaryPhrases> McBopomofoLM::temporaryPhrases() const {
  std::lock_guard<std::mutex> lock(temporaryMutex_);
  return temporaryPhrases_;
}

// Sol r62: compared with the values the walk sees: each source's entries go through the same exclusion and
// transformation (phrase replacement, macros, Chinese conversion) as in getUnigrams, so a replaced or converted user
// phrase is still hers, and an excluded entry never makes the same text from another entry hers.
bool McBopomofoLM::isUserPhrase(const std::string& key, const std::string& value, bool* temporary) {
  if (temporary != nullptr) {
    *temporary = false;
  }
  std::unordered_set<std::string> excludedValues;
  if (excludedPhrases_.hasUnigrams(key)) {
    for (const auto& u : excludedPhrases_.getUnigrams(key)) {
      excludedValues.insert(u.value());
    }
  }
  auto shows = [&](const std::vector<Formosa::Gramambular2::LanguageModel::Unigram>& raw) {
    std::unordered_set<std::string> insertedValues;
    for (const auto& u : filterAndTransformUnigrams(raw, excludedValues, insertedValues)) {
      if (u.value() == value) {
        return true;
      }
    }
    return false;
  };
  for (UserPhrasesLM* own : {&userPhrases_, &learnedPhrases_}) {
    if (own->hasUnigrams(key) && shows(own->getUnigrams(key))) {
      return true;
    }
  }
  std::shared_ptr<const TemporaryPhrases> temp = temporaryPhrases();
  if (temp != nullptr) {
    auto it = temp->find(key);
    if (it != temp->end()) {
      std::vector<Formosa::Gramambular2::LanguageModel::Unigram> raw;
      for (const std::string& v : it->second) {
        raw.emplace_back(v, UserPhrasesLM::kUserUnigramScore);
      }
      if (shows(raw)) {
        if (temporary != nullptr) {
          *temporary = true;
        }
        return true;
      }
    }
  }
  return false;
}

}  // namespace McBopomofo
