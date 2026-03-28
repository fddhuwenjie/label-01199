#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <algorithm>
#include <fstream>

class TfIdf {
public:
    TfIdf() = default;

    // 训练：基于语料库计算每个词的 IDF 值
    void train(const std::vector<std::vector<std::string>>& corpus) {
        documentCount_ = corpus.size();
        wordDocFreq_.clear();

        // 计算每个词在多少篇文档中出现
        for (const auto& doc : corpus) {
            std::unordered_map<std::string, bool> seen;
            for (const auto& word : doc) {
                if (!seen[word]) {
                    wordDocFreq_[word]++;
                    seen[word] = true;
                }
            }
        }

        // 计算 IDF 值
        for (auto& [word, df] : wordDocFreq_) {
            idfMap_[word] = std::log(static_cast<double>(documentCount_) / df + 1.0);
        }
    }

    // 计算单个文档的 TF-IDF 权重
    std::unordered_map<std::string, double> computeWeights(const std::vector<std::string>& document) const {
        std::unordered_map<std::string, double> tf;
        std::unordered_map<std::string, double> weights;

        // 计算词频
        for (const auto& word : document) {
            tf[word]++;
        }

        // 计算 TF-IDF
        for (const auto& [word, freq] : tf) {
            double idf = 0.0;
            auto it = idfMap_.find(word);
            if (it != idfMap_.end()) {
                idf = it->second;
            } else {
                // 对于不在训练语料库中的词，使用默认 IDF
                idf = std::log(static_cast<double>(documentCount_) / 1.0 + 1.0);
            }
            weights[word] = freq * idf;
        }

        return weights;
    }

    // 获取 IDF 映射表
    const std::unordered_map<std::string, double>& getIdfMap() const {
        return idfMap_;
    }

    // 清空模型数据
    void clear() {
        wordDocFreq_.clear();
        idfMap_.clear();
        documentCount_ = 0;
    }

    // 模型持久化
    void saveModel(const std::string& path) const {
        std::ofstream f(path);
        if (!f.is_open()) return;
        f << documentCount_ << " " << idfMap_.size() << "\n";
        for (const auto& [word, idf] : idfMap_) {
            f << word << " " << idf << "\n";
        }
    }

    // 加载模型
    bool loadModel(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        int numWords;
        f >> documentCount_ >> numWords;
        idfMap_.clear();
        wordDocFreq_.clear();
        for (int i = 0; i < numWords; i++) {
            std::string word;
            double idf;
            f >> word >> idf;
            idfMap_[word] = idf;
        }
        return true;
    }

private:
    int documentCount_ = 0;
    std::unordered_map<std::string, int> wordDocFreq_;  // 词频-文档频率
    std::unordered_map<std::string, double> idfMap_;     // IDF 值
};
