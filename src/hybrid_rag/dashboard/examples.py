"""The example questions in the sidebar.

They are kept in their own small file because the public sample's embedding cache is built from them
(`sample_data/cache`): on free hosting the disk is wiped on every wake, so an example whose embedding is
not committed would spend a free request each time. A test checks that they are cached.
"""

DEFAULT_EXAMPLES = (
    "What are the three building blocks of a learning algorithm?",
    "Why does overfitting happen?",
    "How does gradient descent update the weights?",
    "Explain intersection and union with examples.",
    "What is the attention mechanism in a transformer?",
)
