from src.data import taxonomy as tx


def test_seven_primary_categories_in_decision_order():
    assert len(tx.PRIMARY_CATEGORIES) == 7
    steps = [tx.DECISION_STEP[c] for c in tx.PRIMARY_CATEGORIES]
    assert steps == sorted(steps)


def test_no_verbal_gap_is_a_flag_not_a_category():
    assert tx.NO_VERBAL_GAP not in tx.PRIMARY_CATEGORIES
    # Reliability statistics use 7 + No Verbal Gap (pilot protocol), nothing else.
    assert tx.RELIABILITY_LABELS == tx.PRIMARY_CATEGORIES + (tx.NO_VERBAL_GAP,)


def test_every_category_is_documented():
    for c in tx.PRIMARY_CATEGORIES:
        assert tx.CATEGORY_DESCRIPTIONS[c]
        assert tx.CODEBOOK_SECTION[c]
    assert len(tx.SECONDARY_TAGS) == 8
