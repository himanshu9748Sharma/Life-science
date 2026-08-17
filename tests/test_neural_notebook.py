import numpy as np
from testbook import testbook
import pytest

@testbook('neural.ibpy.ipynb', execute=True)
def test_predict(tb):
    """
    Test the predict function from the neural.ibpy.ipynb notebook.
    Testing this function requires setting up mock weights and biases for the network layers.
    """

    tb.inject("""
# Save original weights safely
w1_orig = w1.copy() if 'w1' in globals() else None
b1_orig = b1.copy() if 'b1' in globals() else None
w2_orig = w2.copy() if 'w2' in globals() else None
b2_orig = b2.copy() if 'b2' in globals() else None

# Setup mock weights
w1 = np.zeros((30, 10))
b1 = np.zeros((1, 10))
w2 = np.zeros((10, 3))
b2 = np.zeros((1, 3))

# We want class 1 to be the argmax
b2[0, 1] = 100

test_input = np.zeros((1, 30))
result_single = predict(test_input).tolist()

# Now we want class 2 to be the argmax for another input
b2[0, 1] = 0
b2[0, 2] = 100

test_input_multiple = np.zeros((3, 30))
result_multiple = predict(test_input_multiple).tolist()

# Test empty array (edge case) or wrong dimension (should raise error)
# But standard predict doesn't handle empty well since it needs dim=2
test_input_edge = np.zeros((0, 30))
result_edge = predict(test_input_edge).tolist()

# Restore original weights
if w1_orig is not None:
    w1 = w1_orig
    b1 = b1_orig
    w2 = w2_orig
    b2 = b2_orig
""")

    result_single = tb.ref("result_single")
    assert len(result_single) == 1
    assert result_single[0] == 1, "Predict should output class 1 based on mock weights"

    result_multiple = tb.ref("result_multiple")
    assert len(result_multiple) == 3
    for r in result_multiple:
        assert r == 2, "Predict should output class 2 for all inputs based on mock weights"

    result_edge = tb.ref("result_edge")
    assert len(result_edge) == 0, "Predict on empty input should return empty output"
