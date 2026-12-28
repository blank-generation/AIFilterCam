#include "Tokenizer.h"

#import <Foundation/Foundation.h>

#include <fstream>
#include <limits>

namespace {
const std::string kStartToken = "<|startoftext|>";
const std::string kEndToken = "<|endoftext|>";
const std::string kWordEnd = "</w>";
}

bool Tokenizer::load(const std::string & folder) {
    vocabulary.clear();
    merges.clear();
    @autoreleasepool {
        NSData * data = [NSData dataWithContentsOfFile:@((folder + "/vocab.json").c_str())];
        NSDictionary * entries = data == nil ? nil :
            [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![entries isKindOfClass:[NSDictionary class]]) {
            return false;
        }
        vocabulary.reserve(entries.count);
        for (NSString * token in entries) {
            vocabulary[token.UTF8String] = [entries[token] intValue];
        }
    }

    std::ifstream file(folder + "/merges.txt");
    std::string line;
    int priority = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line[0] != '#') {
            merges.emplace(line, priority);
        }
        ++priority;
    }
    return vocabulary.count(kStartToken) && vocabulary.count(kEndToken) && !merges.empty();
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, size_t length) const {
    std::vector<int32_t> ids = {idFor(kStartToken)};
    @autoreleasepool {
        NSString * prompt = [[@(text.c_str()) stringByTrimmingCharactersInSet:
            NSCharacterSet.whitespaceAndNewlineCharacterSet] lowercaseString];
        for (NSString * word in [prompt componentsSeparatedByString:@" "]) {
            __block std::vector<std::string> parts;
            [word enumerateSubstringsInRange:NSMakeRange(0, word.length)
                                     options:NSStringEnumerationByComposedCharacterSequences
                                  usingBlock:^(NSString * character, NSRange, NSRange, BOOL *) {
                parts.push_back(character.UTF8String);
            }];
            if (parts.empty()) {
                continue;
            }
            parts.back() += kWordEnd;
            for (const std::string & token : splitWord(std::move(parts))) {
                ids.push_back(idFor(token));
            }
        }
    }
    ids.push_back(idFor(kEndToken));
    ids.resize(length, idFor(kEndToken));
    return ids;
}

std::vector<std::string> Tokenizer::splitWord(std::vector<std::string> parts) const {
    while (parts.size() > 1) {
        int best = std::numeric_limits<int>::max();
        std::string first, second;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const auto merge = merges.find(parts[i] + " " + parts[i + 1]);
            if (merge != merges.end() && merge->second < best) {
                best = merge->second;
                first = parts[i];
                second = parts[i + 1];
            }
        }
        if (first.empty()) {
            break;
        }
        std::vector<std::string> joined;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i + 1 < parts.size() && parts[i] == first && parts[i + 1] == second) {
                joined.push_back(first + second);
                ++i;
            } else {
                joined.push_back(parts[i]);
            }
        }
        parts = std::move(joined);
    }
    return parts;
}

int32_t Tokenizer::idFor(const std::string & token) const {
    const auto entry = vocabulary.find(token);
    return entry != vocabulary.end() ? entry->second : vocabulary.at(kEndToken);
}
