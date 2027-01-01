import pandas as pd
import numpy as np


def feature_engineering(data):

    data = data.copy()

    data["timestamp"] = pd.to_datetime(data["timestamp"])

    data["log_amount_paid"] = np.log1p(
        data["amount_paid"]
    )

    data["log_amount_received"] = np.log1p(
        data["amount_received"]
    )

    data["cross_currency"] = (
        data["payment_currency"] !=
        data["receiving_currency"]
    ).astype("int8")

    data["self_transaction"] = (
        (data["from_account"] == data["to_account"]) &
        (data["from_bank"] == data["to_bank"])
    ).astype("int8")

    data["is_interbank"] = (
        data["from_bank"] != data["to_bank"]
    ).astype("int8")

    data["transaction_hour"] = data["timestamp"].dt.hour

    data["day_of_week"] = data["timestamp"].dt.dayofweek

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype("int8")

    data["is_night"] = (
        data["transaction_hour"].between(0, 5)
    ).astype("int8")

    return data