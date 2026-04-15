#!/bin/bash

# Text Mining - QuickTest Script
# Tests your sentiment model with various inputs

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

echo "================================================================================"
echo "TEXT MINING & SENTIMENT INTELLIGENCE - QUICK TEST"
echo "================================================================================"
echo ""

# Check if backend is running
echo "🔍 Checking backend connection..."
if ! curl -s http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "❌ Backend is not running!"
    echo "   Run this first: python3 run_project.py"
    exit 1
fi
echo "✅ Backend is running"

# Get current model status
echo ""
echo "📊 Current Model Status:"
DASHBOARD=$(curl -s http://127.0.0.1:8000/api/dashboard)
echo "$DASHBOARD" | python3 -c "
import sys, json
d = json.load(sys.stdin)
s = d.get('summary', {})
m = d.get('metrics', {})
print(f'   Dataset: {s.get(\"datasetName\")}')
print(f'   Reviews: {s.get(\"reviewCount\"):,}')
print(f'   Accuracy: {s.get(\"modelAccuracy\"):.1%}')
print(f'   Precision: {m.get(\"precision\"):.1%}')
print(f'   Recall: {m.get(\"recall\"):.1%}')
print(f'   F1-Score: {m.get(\"f1\"):.1%}')
"

echo ""
echo "================================================================================"
echo "RUNNING TESTS - Press Ctrl+C to stop"
echo "================================================================================"
echo ""

# Test function
test_input() {
    local text=$1
    local expected=$2
    
    echo "📝 Input: $text"
    echo "   Expected: $expected"
    
    RESULT=$(curl -s -X POST http://127.0.0.1:8000/api/predict \
        -H "Content-Type: application/json" \
        -d "{\"text\":\"$text\",\"source\":\"test\"}" 2>/dev/null)
    
    # Extract values
    SENTIMENT=$(echo "$RESULT" | python3 -c "import sys, json; d=json.load(sys.stdin); print(d.get('sentiment','unknown'))" 2>/dev/null)
    CONFIDENCE=$(echo "$RESULT" | python3 -c "import sys, json; d=json.load(sys.stdin); print(float(d.get('confidence',0)))" 2>/dev/null)
    TAGS=$(echo "$RESULT" | python3 -c "import sys, json; d=json.load(sys.stdin); print(', '.join(d.get('tags',[])))" 2>/dev/null)
    
    # Emoji for sentiment
    if [ "$SENTIMENT" = "positive" ]; then
        EMOJI="😊"
    else
        EMOJI="😞"
    fi
    
    # Confidence indicator
    if (( $(echo "$CONFIDENCE > 0.85" | bc -l) )); then
        CONF_IND="✅ HIGH"
    elif (( $(echo "$CONFIDENCE > 0.70" | bc -l) )); then
        CONF_IND="⚠️  MEDIUM"
    else
        CONF_IND="❌ LOW"
    fi
    
    echo "   Result: $EMOJI $SENTIMENT"
    echo "   Confidence: $CONF_IND ($CONFIDENCE)"
    echo "   Tags: $TAGS"
    
    # Check if correct
    if [ "$SENTIMENT" = "$expected" ]; then
        echo "   ✅ PASSED"
    else
        echo "   ❌ FAILED"
    fi
    echo ""
}

# Positive strong tests
echo "🧪 POSITIVE STRONG TESTS"
echo "─────────────────────────────────────────────────────────────────────────────"
test_input "This product is absolutely amazing! Love it" "positive"
test_input "Best movie ever, absolutely loved it" "positive"
test_input "Excellent service and great quality" "positive"
test_input "Highly recommend, perfect purchase" "positive"
test_input "Outstanding! Best value for money ever" "positive"

# Negative strong tests
echo "🧪 NEGATIVE STRONG TESTS"
echo "─────────────────────────────────────────────────────────────────────────────"
test_input "Terrible experience, very disappointed" "negative"
test_input "Worst product ever, total waste of money" "negative"
test_input "Horrible quality, broke after one day" "negative"
test_input "Never again, complete disaster" "negative"
test_input "Absolutely terrible, worst purchase ever" "negative"

# Mixed tests
echo "🧪 INTERESTING EDGE CASES"
echo "─────────────────────────────────────────────────────────────────────────────"
test_input "Not bad for the price" "positive"
test_input "Love the product but hate the price" "negative"
test_input "Better than I thought it would be" "positive"
test_input "It's okay, nothing special" "neutral"

echo "================================================================================"
echo "✅ TESTING COMPLETE"
echo "================================================================================"
echo ""
echo "📌 NOTE:"
echo "   - Model is trained on IMDB + Amazon + Twitter (all 3 datasets)"
echo "   - Accuracy: 91.7% on unseen test data"
echo "   - Train/test split: 75/25 stratified"
echo "   - Feature extraction: TF-IDF with uni-grams + bi-grams"
echo ""
