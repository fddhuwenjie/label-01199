#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>

class Tfidf {
public:
    Tfidf() = default;

    void fit(const std::vector<std::vector<std::string>>& corpus) {
        size_t N = corpus.size();
        df_.clear();

        for (const auto& doc : corpus) {
            std::unordered_map<std::string, bool> seen;
            for (const auto& word : doc) {
                if (!seen[word]) {
                    df_[word]++;
                    seen[word] = true;
                }
            }
        }

        idf_.clear();
        for (const auto& [word, df] : df_) {
            idf_[word] = std::log((double)N / df + 1.0);
        }
    }

    double idf(const std::string& word) const {
        auto it = idf_.find(word);
        if (it != idf_.end()) {
            return it->second;
        }
        return defaultIdf();
    }

    double tf(const std::vector<std::string>& doc, const std::string& word) const {
        if (doc.empty()) return 0.0;
        int count = 0;
        for (const auto& w : doc) {
            if (w == word) count++;
        }
        return (double)count / doc.size();
    }

    double tfidf(const std::vector<std::string>& doc, const std::string& word) const {
        return tf(doc, word) * idf(word);
    }

    std::unordered_map<std::string, double> getTfidfVector(const std::vector<std::string>& doc) const {
        std::unordered_map<std::string, double> tfCounts;
        for (const auto& w : doc) {
            tfCounts[w]++;
        }
        std::unordered_map<std::string, double> vec;
        for (const auto& [word, count] : tfCounts) {
            double tf = count / doc.size();
            vec[word] = tf * idf(word);
        }
        return vec;
    }

    double defaultIdf() const {
        if (idf_.empty()) return 0.0;
        double sum = 0.0;
        for (const auto& [_, val] : idf_) {
            sum += val;
        }
        return sum / idf_.size();
    }

private:
    std::unordered_map<std::string, int> df_;
    std::unordered_map<std::string, double> idf_;
};
