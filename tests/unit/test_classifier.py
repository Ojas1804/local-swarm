"""Unit tests for the deterministic classifier."""

from swarm.core.classifier import ClassificationResult, Classifier


def test_classifier_coding_category():
    """A coding-related request should be classified as coding."""
    classifier = Classifier()
    result = classifier.classify("Write a Python function to sort a list")

    assert result.category == "coding"
    assert result.confidence > 0.0
    assert "coding" in result.required_capabilities
    assert "code_generation" in result.required_capabilities


def test_classifier_research_category():
    """A research-related request should be classified as research."""
    classifier = Classifier()
    result = classifier.classify("Find information about climate change")

    assert result.category == "research"
    assert result.confidence > 0.0
    assert "research" in result.required_capabilities


def test_classifier_analysis_category_is_multi_step():
    """Analysis requests should be flagged as multi-step."""
    classifier = Classifier()
    result = classifier.classify("Compare the trade-offs between options A and B")

    assert result.category == "analysis"
    assert result.is_multi_step is True


def test_classifier_planning_category_is_multi_step():
    """Planning requests should be flagged as multi-step."""
    classifier = Classifier()
    result = classifier.classify("Create a plan to deploy a web application")

    assert result.category == "planning"
    assert result.is_multi_step is True


def test_classifier_validation_category():
    """Validation-related requests should be classified as validation."""
    classifier = Classifier()
    result = classifier.classify("Validate the correctness of this code")

    assert result.category == "validation"
    assert "validation" in result.required_capabilities


def test_classifier_general_fallback():
    """Requests that match no category should fall back to general."""
    classifier = Classifier()
    result = classifier.classify("Can you help me understand this?")

    assert result.category == "general"
    assert result.confidence >= 0.0


def test_classifier_multi_step_indicators():
    """Requests with multi-step indicators in non-general categories are flagged."""
    classifier = Classifier()
    result = classifier.classify("First analyze this, then compare it with that, finally conclude")

    # Non-general category with multi-step indicators -> is_multi_step True
    assert result.is_multi_step is True
    assert result.category != "general"


def test_classifier_general_not_multi_step():
    """General category requests are not flagged as multi-step by keyword patterns."""
    classifier = Classifier()
    result = classifier.classify("First do this, then do that, finally finish")

    # General category -> never multi-step from patterns alone
    assert result.is_multi_step is False
    assert result.category == "general"


def test_classifier_confidence_range():
    """Confidence should always be between 0.0 and 1.0."""
    classifier = Classifier()
    result = classifier.classify("Write code to implement a sort function")

    assert 0.0 <= result.confidence <= 1.0


def test_classification_result_dataclass():
    """ClassificationResult should be a proper dataclass."""
    result = ClassificationResult(
        category="coding",
        confidence=0.85,
        required_capabilities={"coding", "code_generation"},
        is_multi_step=False,
        reasoning="test reasoning",
    )

    assert result.category == "coding"
    assert result.confidence == 0.85
    assert result.required_capabilities == {"coding", "code_generation"}
    assert result.is_multi_step is False
    assert result.reasoning == "test reasoning"