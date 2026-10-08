import pytest

pytest.importorskip("torch")


def test_deepsets_invariances_and_gradient_step():
    from casmi.models.deepsets import run_model_smoke
    assert run_model_smoke({"require_gpu": False})["status"] == "passed"


def test_candidate_ranking_loss_contract():
    pytest.importorskip("rdkit")
    from casmi.training.ranking_loss import run_ranking_smoke
    assert run_ranking_smoke()["status"] == "passed"


def test_source_groups_cover_existing_files():
    from casmi.pipelines.fivefold import SOURCE_GROUPS, module_hashes
    assert set(module_hashes()) == set(SOURCE_GROUPS)
