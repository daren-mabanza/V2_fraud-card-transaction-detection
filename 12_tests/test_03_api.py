import pandas as pd

from FastAPITools.FrontendData import demo_data


def test_demo_data_assert_check_dix_paiements():
    """Vérifie que la démonstration renvoie exactement dix paiements."""

    dict = demo_data()["observations"]

    assert len(dict) == 10
