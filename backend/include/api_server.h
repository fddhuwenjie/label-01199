#pragma once
#include "naive_bayes.h"
#include "tokenizer.h"
#include "tfidf.h"

void startServer(NaiveBayes& model, TfIdf& tfidf, Tokenizer& tokenizer, int port);
