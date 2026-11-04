# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from generative_curation.metrics.rouge import RougeCounts, RougeScore, mean_score, rouge_score


def test_scores_follow_the_harness_arithmetic():
    score = rouge_score(RougeCounts(overlap=7, gold=13, prediction=7, both_blank=False))
    # The harness's own output for these texts: prec 1.0, rec 7/13, f1 0.7000000000000001.
    assert score == RougeScore(precision=1.0, recall=0.5384615384615384, f1=0.7000000000000001)


def test_blank_gold_and_prediction_score_one_but_blank_prediction_alone_scores_zero():
    assert rouge_score(RougeCounts(0, 0, 0, both_blank=True)) == RougeScore(1.0, 1.0, 1.0)
    assert rouge_score(RougeCounts(0, 12, 0, both_blank=False)) == RougeScore(0.0, 0.0, 0.0)


def test_mean_is_exact_over_pages():
    scores = [RougeScore(0.1, 0.1, 0.1)] * 10
    assert mean_score(scores) == RougeScore(0.1, 0.1, 0.1)  # sum()/len() gives 0.09999999999999999
