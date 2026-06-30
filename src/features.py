def prepare_features(df):
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y