from w4d1_evaluation import run_pipeline


def test_top_model_roc_auc() -> None:
    """Verify the best classifier achieves > 0.95 test ROC-AUC."""
    results = run_pipeline(save_outputs=False)
    top_auc = results["summary"].iloc[0]["test_roc_auc"]
    assert top_auc > 0.95
