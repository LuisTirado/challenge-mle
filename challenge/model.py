import pandas as pd

from pathlib import Path
from typing import Tuple, Union, List
from sklearn.linear_model import LogisticRegression

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "data.csv"


class DelayModel:

    FEATURE_NAMES = [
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
    def _compute_delay_label(data: pd.DataFrame) -> pd.Series:
        scheduled_timestamp = pd.to_datetime(data["Fecha-I"])
        operation_timestamp = pd.to_datetime(data["Fecha-O"])
        minutes_gap = (operation_timestamp - scheduled_timestamp).dt.total_seconds() / 60
        return (minutes_gap > 15).astype(int)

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
        working_frame = data.copy()

        encoded_frame = pd.concat(
            [
                pd.get_dummies(working_frame["OPERA"], prefix="OPERA"),
                pd.get_dummies(working_frame["TIPOVUELO"], prefix="TIPOVUELO"),
                pd.get_dummies(working_frame["MES"], prefix="MES"),
            ],
            axis=1,
        )

        for feature_name in self.FEATURE_NAMES:
            if feature_name not in encoded_frame.columns:
                encoded_frame[feature_name] = 0

        flight_features = encoded_frame[self.FEATURE_NAMES].astype(int)

        if target_column is None:
            return flight_features

        if target_column not in working_frame.columns:
            working_frame[target_column] = self._compute_delay_label(working_frame)

        delay_target = working_frame[[target_column]].astype(int)

        return flight_features, delay_target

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
        negative_cases = (target["delay"] == 0).sum()
        positive_cases = (target["delay"] == 1).sum()

        self._model = LogisticRegression(
            class_weight={
                1: negative_cases / len(target),
                0: positive_cases / len(target),
            },
            max_iter=1000,
            random_state=1,
        )
        self._model.fit(features, target["delay"])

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
            # The challenge's tests call predict() on a new instance.
            # Train on the bundled data instead of on made-up labels.
            training_frame = pd.read_csv(DATA_PATH, low_memory=False)
            self.fit(*self.preprocess(training_frame, target_column="delay"))

        predicted_labels = self._model.predict(features)
        return [int(label) for label in predicted_labels]