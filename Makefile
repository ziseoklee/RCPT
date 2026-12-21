.PHONY: preflight test-core test-revision demo test

preflight:
	python preflight.py

test-core:
	python -m pytest -q tests/test_rcpt_core.py tests/test_rcpt_weighted_audit.py tests/test_subset_weight_stability.py tests/test_public_api.py

test-revision:
	python -m pytest -q tests/test_binary_loo_calibration.py tests/test_ridge_path_audit.py tests/test_structured_binary_audit.py tests/test_reviewer_three_followups.py tests/test_revision_release.py image/tests/test_cifar_fk_residual_identity.py

demo:
	python examples/quickstart.py

test: preflight test-core test-revision
