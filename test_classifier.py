"""
test_classifier.py — Integration test for the SpamClassifier

Verifies:
1. Dataset downloads and loads correctly.
2. Model trains with high accuracy (> 90%).
3. A known spam message is classified as Spam.
4. A known ham message is classified as Ham.
"""

import sys
import io

# Force UTF-8 output on Windows to handle any unicode characters
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from spam_classifier import SpamClassifier


def run_tests():
    """Run all integration tests and print results."""
    print("=" * 60)
    print("  SpamShield AI -- Integration Tests")
    print("=" * 60)
    passed = 0
    failed = 0

    clf = SpamClassifier(test_size=0.2, random_state=42)

    # ---- Test 1: Data Loading ----
    print("\n[TEST 1] Loading dataset...")
    try:
        df = clf.load_data()
        assert df is not None, "DataFrame is None"
        assert len(df) > 5000, f"Expected > 5000 rows, got {len(df)}"
        assert "label" in df.columns, "Missing 'label' column"
        assert "message" in df.columns, "Missing 'message' column"
        print(f"  [PASS] Loaded {len(df)} messages")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")
        failed += 1

    # ---- Test 2: Model Training ----
    print("\n[TEST 2] Training model...")
    try:
        train_info = clf.train()
        assert clf.is_trained, "Model not marked as trained"
        assert train_info["vocabulary_size"] > 0, "Empty vocabulary"
        print(f"  [PASS] Vocabulary size: {train_info['vocabulary_size']}, "
              f"Train: {train_info['train_samples']}, Test: {train_info['test_samples']}")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")
        failed += 1

    # ---- Test 3: Model Evaluation ----
    print("\n[TEST 3] Evaluating model...")
    try:
        metrics = clf.evaluate()
        accuracy = metrics["accuracy"]
        assert accuracy > 0.90, f"Accuracy too low: {accuracy:.2%}"
        print(f"  [PASS] Accuracy: {accuracy:.2%}, "
              f"F1: {metrics['f1']:.2%}, "
              f"Precision: {metrics['precision']:.2%}, "
              f"Recall: {metrics['recall']:.2%}")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")
        failed += 1

    # ---- Test 4: Spam Detection ----
    print("\n[TEST 4] Classifying known spam message...")
    try:
        spam_text = (
            "WINNER!! As a valued network customer you have been selected "
            "to receive a 900 pound prize reward! To claim call 09061701461. "
            "Claim code KL341. Valid 12 hours only."
        )
        result = clf.predict(spam_text)
        assert result["is_spam"], f"Expected Spam, got {result['label']}"
        print(f"  [PASS] Detected as SPAM (confidence: {result['spam_probability']:.1%})")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")
        failed += 1

    # ---- Test 5: Ham Detection ----
    print("\n[TEST 5] Classifying known ham message...")
    try:
        ham_text = "Hey, are you coming to the meeting tomorrow? Let me know if you need a ride."
        result = clf.predict(ham_text)
        assert not result["is_spam"], f"Expected Ham, got {result['label']}"
        print(f"  [PASS] Detected as HAM (confidence: {result['ham_probability']:.1%})")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")
        failed += 1

    # ---- Summary ----
    print("\n" + "=" * 60)
    total = passed + failed
    print(f"  Results: {passed}/{total} tests passed")
    if failed == 0:
        print("  All tests passed!")
    else:
        print(f"  {failed} test(s) failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
