// GPT-2 byte-level BPE tokenizer, loaded from vocab.json + merges.txt.
//
// Pre-tokenization reimplements the GPT-2 regex
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// by hand. Limitation: Unicode categories are approximated (ASCII letters/digits are exact,
// every non-ASCII code point is treated as a letter). run_all.py checks the prompt ids
// against the HuggingFace tokenizer, so any divergence on the bench prompts is caught.
#pragma once
#include <climits>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.hpp"

class Gpt2Tokenizer {
public:
    void load(const std::string& dir) {
        std::ifstream vf(dir + "/vocab.json", std::ios::binary);
        if (!vf) throw std::runtime_error("cannot open vocab.json");
        std::stringstream ss; ss << vf.rdbuf();
        json::Value v = json::parse(ss.str());
        for (auto& kv : v.obj) {
            int id = (int)kv.second.as_int();
            encoder_[kv.first] = id;
            if ((int)decoder_.size() <= id) decoder_.resize(id + 1);
            decoder_[id] = kv.first;
        }
        std::ifstream mf(dir + "/merges.txt");
        if (!mf) throw std::runtime_error("cannot open merges.txt");
        std::string line;
        int rank = 0;
        while (std::getline(mf, line)) {
            if (line.empty() || line.rfind("#version", 0) == 0) continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            ranks_[line.substr(0, sp) + '\x01' + line.substr(sp + 1)] = rank++;
        }
        // GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to 256+n.
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            uint32_t cp = printable ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_enc_[b] = utf8(cp);
            byte_dec_[byte_enc_[b]] = (unsigned char)b;
        }
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        for (const std::string& piece : pretokenize(text)) {
            std::string mapped;
            for (unsigned char c : piece) mapped += byte_enc_[c];
            for (const std::string& tok : bpe(mapped)) {
                auto it = encoder_.find(tok);
                if (it == encoder_.end()) throw std::runtime_error("token not in vocab: " + tok);
                ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::string decode(int id) const {
        std::string out;
        const std::string& t = decoder_.at(id);
        for (size_t i = 0; i < t.size();) {
            size_t len = utf8_len((unsigned char)t[i]);
            auto it = byte_dec_.find(t.substr(i, len));
            if (it != byte_dec_.end()) out += (char)it->second;
            i += len;
        }
        return out;
    }

private:
    std::unordered_map<std::string, int> encoder_;
    std::vector<std::string> decoder_;
    std::unordered_map<std::string, int> ranks_;
    std::string byte_enc_[256];
    std::unordered_map<std::string, unsigned char> byte_dec_;

    static std::string utf8(uint32_t cp) {
        std::string o;
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
        return o;
    }
    static size_t utf8_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c >> 5) == 6) return 2;
        if ((c >> 4) == 14) return 3;
        return 4;
    }

    enum Cat { SPACE, LETTER, NUMBER, OTHER };
    static Cat cat(unsigned char c) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return SPACE;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80) return LETTER;
        if (c >= '0' && c <= '9') return NUMBER;
        return OTHER;
    }

    static std::vector<std::string> pretokenize(const std::string& s) {
        std::vector<std::string> out;
        size_t n = s.size(), i = 0;
        auto run = [&](size_t j, Cat c) { while (j < n && cat((unsigned char)s[j]) == c) j += (c == LETTER ? utf8_len((unsigned char)s[j]) : 1); return j; };
        while (i < n) {
            // contractions
            if (s[i] == '\'' && i + 1 < n) {
                static const char* cons[] = {"re", "ve", "ll", "s", "t", "m", "d"};
                bool hit = false;
                for (const char* c : cons) {
                    size_t L = std::char_traits<char>::length(c);
                    if (s.compare(i + 1, L, c) == 0) { out.push_back(s.substr(i, L + 1)); i += L + 1; hit = true; break; }
                }
                if (hit) continue;
            }
            size_t j = i;
            if (s[j] == ' ' && j + 1 < n && cat((unsigned char)s[j + 1]) != SPACE) ++j;  // optional leading space
            Cat c = cat((unsigned char)s[j]);
            if (c != SPACE) {
                size_t e = run(j, c);
                out.push_back(s.substr(i, e - i));
                i = e;
                continue;
            }
            // whitespace: \s+(?!\S) then \s+
            size_t e = run(i, SPACE);
            if (e < n && e - i > 1) e -= 1;  // leave the last space to prefix the next token
            out.push_back(s.substr(i, e - i));
            i = e;
        }
        return out;
    }

    std::vector<std::string> bpe(const std::string& word) const {
        std::vector<std::string> sym;
        for (size_t i = 0; i < word.size();) { size_t L = utf8_len((unsigned char)word[i]); sym.push_back(word.substr(i, L)); i += L; }
        while (sym.size() > 1) {
            int best = INT_MAX; size_t bi = 0;
            for (size_t i = 0; i + 1 < sym.size(); ++i) {
                auto it = ranks_.find(sym[i] + '\x01' + sym[i + 1]);
                if (it != ranks_.end() && it->second < best) { best = it->second; bi = i; }
            }
            if (best == INT_MAX) break;
            const std::string a = sym[bi], b = sym[bi + 1];
            std::vector<std::string> nxt;
            for (size_t i = 0; i < sym.size();) {
                if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) { nxt.push_back(a + b); i += 2; }
                else nxt.push_back(sym[i++]);
            }
            sym.swap(nxt);
        }
        return sym;
    }
};
