"""The two candidate models, each as one scikit-learn pipeline that takes the raw model table."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from frl.config import SEED


def make_model(name, cat, num, **params):
    if name == "logreg":
        # Linear models need complete, scaled inputs: impute with the median, flag what was missing,
        # and one-hot the text columns (rare levels grouped so DeviceInfo does not explode).
        prep = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), cat)])
        return make_pipeline(prep, LogisticRegression(max_iter=2000, **params))
    if name == "hgb":
        # Trees handle missing values natively. Text columns become integer codes (rare levels grouped,
        # max 250 so they fit the 255 histogram bins). Built-in early stopping is off because its
        # random holdout would mix time periods.
        prep = ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                    encoded_missing_value=-1, min_frequency=100, max_categories=250), cat)],
            remainder="passthrough")
        hgb = HistGradientBoostingClassifier(categorical_features=list(range(len(cat))),
                                             early_stopping=False, random_state=SEED, **params)
        return make_pipeline(prep, hgb)
    raise ValueError(f"unknown model {name!r}")
