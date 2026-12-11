import pandas as pd
from sklearn.decomposition import PCA

def calculate_pca_features(prices , components=5):
    returns = prices.pct_change(fill_method=None).dropna()
    std=returns.std()

    valid = std.gt(0) & np.isfinite(std)
    return = returns.loc[:,valid]
    standardized = (returns - returns.mean()) / returns.std()

    count = min(components , *standardized.shape)
    if count <1:
        raise ValueError("PCA does not depend on any of these")

    values = PCA(n_components=count).fit_transform(standardized.T)
    return pd.DataFrame(
    values,
        index=standardized.columns,
        columns=[f"pc{i+1} for i in range(count)],
)

