import fastapi
import pandas as pd

from pathlib import Path
from pydantic import BaseModel
from typing import List, Set, Tuple

from challenge.model import DelayModel


app = fastapi.FastAPI()


class FlightRecord(BaseModel):
    OPERA: str
    TIPOVUELO: str
    MES: int


class FlightBatch(BaseModel):
    flights: List[FlightRecord]


def _load_training_frame() -> pd.DataFrame:
    data_path = Path(__file__).resolve().parents[1] / "data" / "data.csv"
    return pd.read_csv(data_path, low_memory=False)


def _build_runtime_artifacts() -> Tuple[DelayModel, Set[str], Set[str], Set[int]]:
    training_frame = _load_training_frame()

    fitted_model = DelayModel()
    training_features, training_target = fitted_model.preprocess(
        data=training_frame,
        target_column="delay"
    )
    fitted_model.fit(training_features, training_target)

    valid_operators = set(training_frame["OPERA"].dropna().unique().tolist())
    valid_flight_types = set(training_frame["TIPOVUELO"].dropna().unique().tolist())
    valid_months = set(range(1, 13))

    return fitted_model, valid_operators, valid_flight_types, valid_months


trained_delay_model, valid_operators, valid_flight_types, valid_months = _build_runtime_artifacts()


def _validate_flights(flight_batch: List[FlightRecord]) -> None:
    if not flight_batch:
        raise fastapi.HTTPException(
            status_code=400,
            detail="flights must contain at least one flight"
        )

    for flight in flight_batch:
        if flight.OPERA not in valid_operators:
            raise fastapi.HTTPException(
                status_code=400,
                detail=f"Invalid OPERA value: {flight.OPERA}"
            )

        if flight.TIPOVUELO not in valid_flight_types:
            raise fastapi.HTTPException(
                status_code=400,
                detail=f"Invalid TIPOVUELO value: {flight.TIPOVUELO}"
            )

        if flight.MES not in valid_months:
            raise fastapi.HTTPException(
                status_code=400,
                detail=f"Invalid MES value: {flight.MES}"
            )


@app.get("/health", status_code=200)
async def get_health() -> dict:
    return {
        "status": "OK"
    }


@app.post("/predict", status_code=200)
async def post_predict(batch: FlightBatch) -> dict:
    _validate_flights(batch.flights)

    flight_frame = pd.DataFrame([flight.dict() for flight in batch.flights])
    flight_features = trained_delay_model.preprocess(data=flight_frame)
    predicted_delays = trained_delay_model.predict(features=flight_features)

    return {
        "predict": predicted_delays
    }