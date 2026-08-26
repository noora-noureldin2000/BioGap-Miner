"""Unit tests for topic trend analysis and classification in topics.py."""

from __future__ import annotations

import pytest

from src.models import TopicCluster, TopicTrend, TrendStatus
from src.analytics.topics import TrendAnalyzer


def test_trend_velocity_computation():
    """Test velocity calculation across consecutive time windows."""
    analyzer = TrendAnalyzer()
    
    # Raw topics over time simulation
    topics_over_time_raw = [
        {"Topic": 0, "Words": "semaglutide, glp-1", "Frequency": 10, "Timestamp": "2021"},
        {"Topic": 0, "Words": "semaglutide, glp-1", "Frequency": 25, "Timestamp": "2022"},
        {"Topic": 0, "Words": "semaglutide, glp-1", "Frequency": 60, "Timestamp": "2023"},
        {"Topic": 1, "Words": "insulin, diabetes", "Frequency": 50, "Timestamp": "2021"},
        {"Topic": 1, "Words": "insulin, diabetes", "Frequency": 48, "Timestamp": "2022"},
        {"Topic": 1, "Words": "insulin, diabetes", "Frequency": 45, "Timestamp": "2023"},
    ]
    
    trends = analyzer.compute_velocity(topics_over_time_raw)
    assert 0 in trends
    assert 1 in trends
    assert len(trends[0]) == 3


def test_trend_classification():
    """Test trend status classification (accelerating, growing, stable, declining)."""
    analyzer = TrendAnalyzer()
    
    trends_dict = {
        0: [
            TopicTrend(topic_id=0, time_window="2021", volume=10, velocity=0.0),
            TopicTrend(topic_id=0, time_window="2022", volume=25, velocity=15.0),
            TopicTrend(topic_id=0, time_window="2023", volume=60, velocity=35.0),
        ],
        1: [
            TopicTrend(topic_id=1, time_window="2021", volume=50, velocity=0.0),
            TopicTrend(topic_id=1, time_window="2022", volume=48, velocity=-2.0),
            TopicTrend(topic_id=1, time_window="2023", volume=45, velocity=-3.0),
        ],
    }
    
    classified = analyzer.classify_trends(trends_dict, threshold=5.0)
    
    # Topic 0 latest window velocity is 35.0 > 5.0 -> ACCELERATING
    assert classified[0][-1].trend_status == TrendStatus.ACCELERATING
    # Topic 1 latest window velocity is -3.0 < 0 -> DECLINING
    assert classified[1][-1].trend_status == TrendStatus.DECLINING
