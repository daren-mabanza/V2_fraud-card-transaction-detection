import pytest
import pandas as pd

from Tools.DataManipulation import convert_columns_type


@pytest.mark.parametrize("colonnes", [[], ()])
def test_convert_columns_type_assert_value_error_aucune_colonne(colonnes):
    """Vérifie le rejet d’une séquence de colonnes vide."""

    with pytest.raises(ValueError):

        dict = {"col_1":[1,2,3],"col_2":["a","b","c"]}
        df_test = pd.DataFrame(dict)

        convert_columns_type(
            df=df_test,
            columns=colonnes,
            dtype="int"
            )


def test_convert_columns_type_assert_erreur_colonne_inconnue():
    """Vérifie le rejet d’une colonne absente du DataFrame."""

    with pytest.raises(KeyError):

        dict = {"col_1":[1,2,3],"col_2":["a","b","c"]}
        df_test = pd.DataFrame(dict)
        dframe = df_test

        convert_columns_type(
            df=dframe,
            columns=["col_3"],
            dtype="string"
            )
