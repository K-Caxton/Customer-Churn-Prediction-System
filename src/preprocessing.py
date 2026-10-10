import pandas as pd


def preprocess_customer(customer, model_columns):
    """
    Convert one customer's details into the feature format
    expected by the trained model.
    """
    customer_encoded = pd.get_dummies(customer)

    customer_encoded = customer_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    return customer_encoded
