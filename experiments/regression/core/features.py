from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def normalize_categories(frame, columns):
    normalized = frame.copy()
    for column in columns:
        normalized[column] = (
            normalized[column].astype("string").fillna("__missing__").astype(str)
        )
    return normalized


def column_types(frame):
    numeric_columns = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in frame.columns if column not in numeric_columns]
    return numeric_columns, categorical_columns


class EVoCClusterFeaturizer:
    def __init__(
        self,
        *,
        random_state: int,
        output_dir: Path,
        n_neighbors: int = 15,
        base_min_cluster_size: int = 12,
    ):
        self.random_state = random_state
        self.output_dir = output_dir
        self.n_neighbors = n_neighbors
        self.base_min_cluster_size = base_min_cluster_size

    def fit(self, X):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        mpl_config_dir = self.output_dir / "assets" / "mplconfig"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir.resolve()))

        from evoc import EVoC

        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        filled = self.imputer_.fit_transform(np.asarray(X, dtype=float))
        scaled = self.scaler_.fit_transform(filled)
        self.clusterer_ = EVoC(
            random_state=self.random_state,
            n_neighbors=self.n_neighbors,
            base_min_cluster_size=self.base_min_cluster_size,
        )
        labels = np.asarray(self.clusterer_.fit_predict(scaled))
        self.cluster_values_ = np.unique(labels)
        self.cluster_names_ = {
            label: f"cluster_{int(label)}" for label in self.cluster_values_
        }
        self.centroids_ = np.vstack(
            [scaled[labels == label].mean(axis=0) for label in self.cluster_values_]
        )
        return self

    def _assign(self, scaled):
        distances = ((scaled[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        nearest = distances.argmin(axis=1)
        assigned = [self.cluster_names_[self.cluster_values_[idx]] for idx in nearest]
        return np.asarray(assigned, dtype=object).reshape(-1, 1)

    def fit_transform(self, X):
        self.fit(X)
        filled = self.imputer_.transform(np.asarray(X, dtype=float))
        scaled = self.scaler_.transform(filled)
        return self._assign(scaled)

    def transform(self, X):
        filled = self.imputer_.transform(np.asarray(X, dtype=float))
        scaled = self.scaler_.transform(filled)
        return self._assign(scaled)


def dense_tabular_features(train_frame, valid_frame, columns):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    raw_train = train_frame[columns].copy()
    raw_valid = valid_frame[columns].copy()
    numeric_columns, categorical_columns = column_types(raw_train)
    raw_train = normalize_categories(raw_train, categorical_columns)
    raw_valid = normalize_categories(raw_valid, categorical_columns)
    transformer = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    return transformer.fit_transform(raw_train), transformer.transform(raw_valid)


def tabpfn_numeric_features(train_frame, valid_frame, columns):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    numeric_columns = (
        train_frame[columns].select_dtypes(include=["number", "bool"]).columns.tolist()
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_values = imputer.fit_transform(train_frame[numeric_columns])
    valid_values = imputer.transform(valid_frame[numeric_columns])
    return scaler.fit_transform(train_values), scaler.transform(valid_values)


def tabpfn_full_features(train_frame, valid_frame, columns):
    raw_train = train_frame[columns].copy()
    raw_valid = valid_frame[columns].copy()
    _, categorical_columns = column_types(raw_train)
    categorical_features = [
        raw_train.columns.get_loc(column) for column in categorical_columns
    ]
    return (raw_train, raw_valid), {"categorical_features": categorical_features}


def embedding_pca_features(train_frame, valid_frame, columns, components: int, default_seed: int):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_values = scaler.fit_transform(imputer.fit_transform(train_frame[columns]))
    valid_values = scaler.transform(imputer.transform(valid_frame[columns]))
    max_components = min(
        components,
        train_values.shape[0] - 1,
        train_values.shape[1],
    )
    if max_components < 2:
        max_components = min(train_values.shape[0], train_values.shape[1])
    pca = PCA(n_components=max_components, random_state=default_seed)
    return pca.fit_transform(train_values), pca.transform(valid_values)


def cluster_augmented_frames(
    train_frame,
    valid_frame,
    *,
    tabular_columns,
    embedding_columns,
    seed: int,
    output_dir: Path,
):
    clusterer = EVoCClusterFeaturizer(random_state=seed, output_dir=output_dir)
    train_clusters = clusterer.fit_transform(train_frame[embedding_columns]).ravel()
    valid_clusters = clusterer.transform(valid_frame[embedding_columns]).ravel()
    train_augmented = train_frame[tabular_columns].copy()
    valid_augmented = valid_frame[tabular_columns].copy()
    train_augmented["evoc_cluster"] = train_clusters
    valid_augmented["evoc_cluster"] = valid_clusters
    return train_augmented, valid_augmented, clusterer


def prepare_inputs(
    train_frame,
    valid_frame,
    *,
    view_meta,
    prepare_mode: str,
    seed: int,
    default_seed: int,
    output_dir: Path,
    pca_components: int | None = None,
):
    if prepare_mode == "tabpfn_numeric":
        if view_meta["kind"] == "cluster":
            augmented_train, augmented_valid, clusterer = cluster_augmented_frames(
                train_frame,
                valid_frame,
                tabular_columns=view_meta["tabular_columns"],
                embedding_columns=view_meta["embedding_columns"],
                seed=seed,
                output_dir=output_dir,
            )
            return (
                tabpfn_numeric_features(
                    augmented_train,
                    augmented_valid,
                    augmented_train.columns.tolist(),
                ),
                {"clusterer": clusterer},
            )
        return (
            tabpfn_numeric_features(train_frame, valid_frame, view_meta["columns"]),
            {},
        )

    if prepare_mode == "tabpfn_full":
        if view_meta["kind"] == "cluster":
            augmented_train, augmented_valid, clusterer = cluster_augmented_frames(
                train_frame,
                valid_frame,
                tabular_columns=view_meta["tabular_columns"],
                embedding_columns=view_meta["embedding_columns"],
                seed=seed,
                output_dir=output_dir,
            )
            (prepared_train, prepared_valid), fit_context = tabpfn_full_features(
                augmented_train,
                augmented_valid,
                augmented_train.columns.tolist(),
            )
            fit_context["clusterer"] = clusterer
            return (prepared_train, prepared_valid), fit_context
        return tabpfn_full_features(train_frame, valid_frame, view_meta["columns"])

    if view_meta["kind"] == "embedding":
        components = pca_components or 64
        return (
            embedding_pca_features(
                train_frame,
                valid_frame,
                view_meta["columns"],
                components,
                default_seed,
            ),
            {},
        )

    if view_meta["kind"] == "cluster":
        augmented_train, augmented_valid, clusterer = cluster_augmented_frames(
            train_frame,
            valid_frame,
            tabular_columns=view_meta["tabular_columns"],
            embedding_columns=view_meta["embedding_columns"],
            seed=seed,
            output_dir=output_dir,
        )
        if prepare_mode == "catboost_native":
            cat_columns = [
                column
                for column in augmented_train.columns
                if column
                not in augmented_train.select_dtypes(include=["number", "bool"]).columns
            ]
            augmented_train = normalize_categories(augmented_train, cat_columns)
            augmented_valid = normalize_categories(augmented_valid, cat_columns)
            cat_features = [augmented_train.columns.get_loc(column) for column in cat_columns]
            return (
                (augmented_train, augmented_valid),
                {"cat_features": cat_features, "clusterer": clusterer},
            )
        return (
            dense_tabular_features(
                augmented_train,
                augmented_valid,
                augmented_train.columns.tolist(),
            ),
            {"clusterer": clusterer},
        )

    if prepare_mode == "catboost_native":
        raw_train = train_frame[view_meta["columns"]].copy()
        raw_valid = valid_frame[view_meta["columns"]].copy()
        cat_columns = [
            column
            for column in raw_train.columns
            if column not in raw_train.select_dtypes(include=["number", "bool"]).columns
        ]
        raw_train = normalize_categories(raw_train, cat_columns)
        raw_valid = normalize_categories(raw_valid, cat_columns)
        cat_features = [raw_train.columns.get_loc(column) for column in cat_columns]
        return (raw_train, raw_valid), {"cat_features": cat_features}

    return (
        dense_tabular_features(train_frame, valid_frame, view_meta["columns"]),
        {},
    )
