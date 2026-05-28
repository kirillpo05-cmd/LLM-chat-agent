from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class BaselineClassifier:
    """TF-IDF + LinearSVC classifier for has_question and has_complex_content labels.

    Trains two independent pipelines, one per binary label. Each pipeline
    vectorizes text with character n-grams then fits a LinearSVC.
    """

    def __init__(self):
        self._pipeline_question = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("svm", LinearSVC(C=1.0)),
        ])
        self._pipeline_complex = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("svm", LinearSVC(C=1.0)),
        ])

    def train(
        self,
        messages: list,
        has_question_labels: list,
        has_complex_labels: list,
    ) -> None:
        """Fit both SVM pipelines on the provided messages and labels.

        Args:
            messages: Raw text messages used as training input.
            has_question_labels: Boolean labels for the has_question classifier.
            has_complex_labels: Boolean labels for the has_complex_content classifier.
        """
        self._pipeline_question.fit(messages, has_question_labels)
        self._pipeline_complex.fit(messages, has_complex_labels)

    def predict(self, message: str) -> dict:
        """Return predictions for a single message.

        Args:
            message: A single raw text message.

        Returns:
            Dict with keys ``has_question`` (bool) and ``has_complex_content`` (bool).
        """
        has_question = bool(self._pipeline_question.predict([message])[0])
        has_complex = bool(self._pipeline_complex.predict([message])[0])
        return {"has_question": has_question, "has_complex_content": has_complex}

    def predict_batch(self, messages: list) -> list:
        """Return predictions for a list of messages.

        Args:
            messages: List of raw text messages.

        Returns:
            List of dicts, each with keys ``has_question`` and ``has_complex_content``.
        """
        question_preds = self._pipeline_question.predict(messages)
        complex_preds = self._pipeline_complex.predict(messages)
        return [
            {"has_question": bool(q), "has_complex_content": bool(c)}
            for q, c in zip(question_preds, complex_preds)
        ]
