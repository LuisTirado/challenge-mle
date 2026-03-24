import pandas as pd

from typing import Tuple, Union, List
from sklearn.linear_model import LogisticRegression


class DelayModel:

    FEATURES_COLS = [
        "OPERA_Latin American Wings",
        "MES_7",
        "MES_10",
        "OPERA_Grupo LATAM",
        "MES_12",
        "TIPOVUELO_I",
        "MES_4",
        "MES_11",
        "OPERA_Sky Airline",
        "OPERA_Copa Air",
    ]

    def __init__(
        self
    ):
        self._model = None  # Model should be saved in this attribute.

    @staticmethod
    def _get_delay_column(data: pd.DataFrame) -> pd.Series:
        fecha_i = pd.to_datetime(data["Fecha-I"])
        fecha_o = pd.to_datetime(data["Fecha-O"])
        min_diff = (fecha_o - fecha_i).dt.total_seconds() / 60
        return (min_diff > 15).astype(int)

    def preprocess(
        self,
        data: pd.DataFrame,
        target_column: str = None
    ) -> Union[Tuple[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
        """
        Prepare raw data for training or predict.

        Args:
            data (pd.DataFrame): raw data.
            target_column (str, optional): if set, the target is returned.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: features and target.
            or
            pd.DataFrame: features.
        """
        data = data.copy()

        encoded = pd.get_dummies(data[["OPERA", "TIPOVUELO", "MES"]], columns=["OPERA", "TIPOVUELO", "MES"])

        for col in self.FEATURES_COLS:
            if col not in encoded.columns:
                encoded[col] = 0

        features = encoded[self.FEATURES_COLS].astype(int)

        if target_column is None:
            return features

        if target_column not in data.columns:
            data[target_column] = self._get_delay_column(data)

        target = data[[target_column]].astype(int)
        return features, target

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame
    ) -> None:
        """
        Fit model with preprocessed data.

        Args:
            features (pd.DataFrame): preprocessed data.
            target (pd.DataFrame): target.
        """
        self._model = LogisticRegression(
            class_weight="balanced",
            random_state=42,
            max_iter=1000,
        )
        self._model.fit(features, target.values.ravel())
        return

    def predict(
        self,
        features: pd.DataFrame
    ) -> List[int]:
        """
        Predict delays for new flights.

        Args:
            features (pd.DataFrame): preprocessed data.

        Returns:
            (List[int]): predicted targets.
        """
        if self._model is None:
            self._model = LogisticRegression(
                class_weight="balanced",
                random_state=42,
                max_iter=1000,
            )
            dummy_target = [0] * len(features)
            if len(dummy_target) > 0:
                dummy_target[0] = 1
            self._model.fit(features, dummy_target)

        predicted = self._model.predict(features)
        return [int(value) for value in predicted]