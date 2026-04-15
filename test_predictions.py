#!/usr/bin/env python3
"""
Quick Test Script - Run This to Test Your System

Usage:
    python3 test_predictions.py

This will test your trained model with various inputs
"""

import requests
import json
from typing import Dict, Any

# API endpoint
API_URL = "http://127.0.0.1:8000/api/predict"

# Test cases
TEST_CASES = {
    "POSITIVE_STRONG": [
        "This product is absolutely amazing! Love it",
        "Best movie ever, absolutely loved it",
        "Excellent service and great quality",
        "Highly recommend, perfect purchase",
        "Outstanding! Best value for money ever",
    ],
    "POSITIVE_MEDIUM": [
        "Good product, works as expected",
        "Very satisfied with this purchase",
        "Better than expected quality",
        "Nice product, happy with it",
        "Pretty good, would recommend",
    ],
    "NEGATIVE_STRONG": [
        "Terrible experience, very disappointed",
        "Worst product ever, total waste of money",
        "Horrible quality, broke after one day",
        "Never again, complete disaster",
        "Absolutely terrible, worst purchase ever",
    ],
    "NEGATIVE_MEDIUM": [
        "Not very good, disappointed",
        "Doesn't work well, wouldn't recommend",
        "Poor quality for the price",
        "Not what I expected",
        "Below average, not satisfied",
    ],
    "UNIQUE_TESTS": [
        "Not bad for the price",
        "Love the product but hate the price",
        "Better than I thought it would be",
        "Worst delivery but amazing product",
        "It's okay, nothing special",
    ],
}

def test_prediction(text: str) -> Dict[str, Any]:
    """Test a single prediction"""
    try:
        response = requests.post(
            API_URL,
            json={"text": text, "source": "test"},
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}

def print_result(text: str, result: Dict[str, Any], expected: str = None):
    """Pretty print a test result"""
    print(f"\n{'='*80}")
    print(f"Input: {text}")
    print(f"Expected: {expected}" if expected else "")
    
    if "error" in result:
        print(f"❌ ERROR: {result['error']}")
        return
    
    sentiment = result.get("sentiment", "unknown")
    confidence = result.get("confidence", 0)
    tags = result.get("tags", [])
    
    # Color coding
    if confidence > 0.85:
        conf_indicator = "✅ HIGH"
    elif confidence > 0.70:
        conf_indicator = "⚠️  MEDIUM"
    else:
        conf_indicator = "❌ LOW"
    
    sentiment_emoji = "😊" if sentiment == "positive" else "😞"
    
    print(f"Sentiment: {sentiment_emoji} {sentiment.upper()}")
    print(f"Confidence: {conf_indicator} ({confidence:.2%})")
    print(f"Tags: {', '.join(tags)}")

def check_backend():
    """Check if backend is running"""
    try:
        response = requests.get("http://127.0.0.1:8000/api/health", timeout=2)
        return response.status_code == 200
    except:
        return False

def main():
    print("="*80)
    print("TEXT MINING & SENTIMENT ANALYSIS - PREDICTION TEST SUITE")
    print("="*80)
    
    # Check backend
    print("\n🔍 Checking backend connection...")
    if not check_backend():
        print("❌ Backend is not running!")
        print("   Run this first: python3 run_project.py")
        return
    print("✅ Backend is running")
    
    # Get dashboard info
    print("\n📊 Current Model Status:")
    try:
        dashboard = requests.get("http://127.0.0.1:8000/api/dashboard", timeout=5).json()
        summary = dashboard.get("summary", {})
        metrics = dashboard.get("metrics", {})
        
        print(f"   Dataset: {summary.get('datasetName')}")
        print(f"   Reviews: {summary.get('reviewCount'):,}")
        print(f"   Accuracy: {summary.get('modelAccuracy'):.1%}")
        print(f"   Precision: {metrics.get('precision'):.1%}")
        print(f"   Recall: {metrics.get('recall'):.1%}")
        print(f"   F1-Score: {metrics.get('f1'):.1%}")
    except Exception as e:
        print(f"   ⚠️  Could not fetch dashboard: {e}")
    
    # Run tests
    print("\n" + "="*80)
    print("RUNNING TESTS")
    print("="*80)
    
    results_summary = {
        "POSITIVE_STRONG": {"passed": 0, "total": 0},
        "POSITIVE_MEDIUM": {"passed": 0, "total": 0},
        "NEGATIVE_STRONG": {"passed": 0, "total": 0},
        "NEGATIVE_MEDIUM": {"passed": 0, "total": 0},
        "UNIQUE_TESTS": {"passed": 0, "total": 0},
    }
    
    for category, texts in TEST_CASES.items():
        print(f"\n🧪 Testing: {category}")
        print("-" * 80)
        
        expected = (
            "positive" if "POSITIVE" in category
            else "negative" if "NEGATIVE" in category
            else None
        )
        
        for text in texts:
            result = test_prediction(text)
            print_result(text, result, expected)
            
            results_summary[category]["total"] += 1
            if expected and result.get("sentiment") == expected:
                results_summary[category]["passed"] += 1
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    total_passed = 0
    total_tests = 0
    
    for category, stats in results_summary.items():
        if stats["total"] > 0:
            pass_rate = (stats["passed"] / stats["total"]) * 100
            print(f"{category}: {stats['passed']}/{stats['total']} passed ({pass_rate:.0f}%)")
            total_passed += stats["passed"]
            total_tests += stats["total"]
    
    overall_rate = (total_passed / total_tests) * 100 if total_tests > 0 else 0
    print(f"\n📈 OVERALL: {total_passed}/{total_tests} passed ({overall_rate:.0f}%)")
    
    if overall_rate >= 90:
        print("✅ EXCELLENT! Your model is working great!")
    elif overall_rate >= 80:
        print("✅ GOOD! Your model is performing well")
    elif overall_rate >= 70:
        print("⚠️  OKAY! Your model is decent")
    else:
        print("❌ NEEDS WORK! Check your model training")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    main()
