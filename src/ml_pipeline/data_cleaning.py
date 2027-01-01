import pandas as pd


def clean_data(data):

    data = data.copy()

    data = data.rename(columns={
        "Timestamp": "timestamp",
        "From Bank": "from_bank",
        "Account": "from_account",
        "To Bank": "to_bank",
        "Account.1": "to_account",
        "Amount Received": "amount_received",
        "Receiving Currency": "receiving_currency",
        "Amount Paid": "amount_paid",
        "Payment Currency": "payment_currency",
        "Payment Format": "payment_format",
        "Is Laundering": "is_laundering"
    })

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        format="%Y/%m/%d %H:%M",
        errors="coerce"
    )

    if "is_laundering" in data.columns:
        data["is_laundering"] = data["is_laundering"].astype(bool)

    return data